// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Aligning Lemonade's llama.cpp backend with the active ROCm SDK.

use anyhow::{Context, Result, anyhow, bail};
use rocm_core::{
    AppPaths, RocmCliConfig, active_managed_therock_environment, active_managed_therock_version,
    active_runtime_environment, runtime_is_linux, runtime_is_windows,
};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::REINSTALL_LEMONADE_COMMAND;
use crate::ROCM_BACKEND_NAME;
use crate::alignment_record::{
    AlignmentFailure, StoredAlignmentFailure, clear_alignment_failure, read_alignment_failure,
    unix_secs, write_alignment_failure,
};
use crate::backend_libraries::rocm_backend_resolves;
use crate::install::{LemonadeInstallManifest, PinFileBackup};
use crate::llamacpp_backend::{
    ROCM_LLAMACPP_BACKEND_DIRS, best_llamacpp_backend_for_host,
    find_llama_server_binary_for_backend, install_best_llamacpp_backend,
};
use crate::process::lemonade_process_environment;

/// Resource file inside the extracted Lemonade embeddable pinning which
/// llama.cpp build (and paired ROCm version) `llamacpp:rocm` downloads. Its own
/// header comment invites hand-editing: "You can modify these values to pin
/// specific versions without rebuilding the application."
const BACKEND_VERSIONS_RESOURCE: &str = "resources/backend_versions.json";

/// The variable that opts a machine out of rocm-cli aligning Lemonade's
/// `llamacpp:rocm` backend to the active ROCm SDK.
///
/// `resources/backend_versions.json` is a documented, first-party
/// customization point — its own header comment invites users to hand-edit it
/// to pin specific versions without rebuilding — so alignment running
/// unconditionally on every plain install would silently overwrite a user's
/// manual pin. Mirrors vLLM's `ROCM_CLI_DISABLE_TORCH_ALIGNMENT`
/// (`rocm_core::TORCH_ALIGNMENT_DISABLED_ENV`): presence is the signal, so any
/// value — including the empty string — disables the alignment.
pub const LEMONADE_BACKEND_ALIGNMENT_DISABLED_ENV: &str =
    "ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT";

/// Whether the user has opted out of rocm-cli aligning Lemonade's backend.
fn lemonade_backend_alignment_disabled() -> bool {
    std::env::var_os(LEMONADE_BACKEND_ALIGNMENT_DISABLED_ENV).is_some()
}

/// Point Lemonade's `llamacpp:rocm` backend at the ROCm version rocm-cli already has
/// installed and active, instead of Lemonade's hardcoded pin (which does not track
/// whatever the user separately installed via `rocm install sdk`).
///
/// While a release of the managed SDK is active and Lemonade would run its ROCm
/// backend, the install either ends with a backend for that ROCm version or fails,
/// naming the runtime ([`no_backend_for_runtime`]). It never installs the backend
/// pinned for another ROCm version instead: that install also downloads a second
/// ROCm runtime of that version. An aligned backend is only kept once
/// [`rocm_backend_resolves`] confirms it, so there is no silent CPU fallback either
/// (AGENTS.md §6).
///
/// The pinned backend is installed as it is where there is nothing to align to or
/// nothing to protect: the opt-out ([`LEMONADE_BACKEND_ALIGNMENT_DISABLED_ENV`]), a
/// platform the result cannot be verified on, no active managed SDK, one whose
/// version is not a release ([`active_rocm_sdk_version_for_alignment`]) or cannot be
/// looked up, and a host whose backend is not the ROCm one (Vulkan).
///
/// When the pinned version already matches there is nothing to align, but the pin may be
/// one an earlier alignment kept and that can no longer be installed. If installing it
/// fails and the pins Lemonade ships are for the same ROCm version,
/// [`install_pinned_backend_or_restore_packaged_pins`] restores those and installs
/// once more (a forced reinstall), so that branch can rewrite
/// `backend_versions.json` and replace the selected backend.
///
/// An alignment that fails is recorded in the runtime tree
/// ([`crate::alignment_record`]), and for the next
/// [`ALIGNMENT_RETRY_AFTER`](crate::alignment_record::ALIGNMENT_RETRY_AFTER) the same
/// alignment is not tried again: the install fails without downloading anything, and
/// the error says so and that `--reinstall`, which re-extracts the runtime tree
/// without the record, tries the alignment again.
///
/// Returns the aligned version string when one was applied and verified, so the caller
/// can surface it in the install response.
pub(crate) fn prepare_llamacpp_backend_for_active_rocm(
    paths: &AppPaths,
    manifest: &mut LemonadeInstallManifest,
) -> Result<Option<String>> {
    let active_runtime_key = || {
        RocmCliConfig::load(paths)
            .ok()
            .and_then(|config| config.active_runtime_key)
    };
    #[cfg(feature = "e2e-test-hooks")]
    if std::env::var_os(ALIGNMENT_FAILURE_TEST_ENV).is_some() {
        return fail_alignment_for_e2e(paths, manifest, active_runtime_key());
    }
    prepare_llamacpp_backend_for_active_rocm_impl(
        manifest,
        lemonade_backend_alignment_disabled(),
        !runtime_is_linux() && !runtime_is_windows(),
        SystemTime::now,
        |message| eprintln!("{message}"),
        || active_rocm_sdk_version_for_alignment(paths),
        active_runtime_key,
        read_backend_versions_therock_version,
        best_llamacpp_backend_for_host,
        install_best_llamacpp_backend,
        |manifest| {
            crate::install::restore_packaged_backend_versions(manifest, BACKEND_VERSIONS_RESOURCE)
        },
        |manifest, backend_versions_path, target_version, pinned_version, disabled| {
            align_llamacpp_backend_to_version(
                manifest,
                backend_versions_path,
                target_version,
                pinned_version,
                disabled,
                |manifest, target_version, force_reinstall, attempt_label| {
                    try_llamacpp_backend_alignment(
                        manifest,
                        target_version,
                        force_reinstall,
                        attempt_label,
                        install_best_llamacpp_backend,
                        &mut |message| eprintln!("Warning: {message}"),
                    )
                },
                install_best_llamacpp_backend,
                llamacpp_builds_for,
                SystemTime::now,
                &mut |message| eprintln!("Warning: {message}"),
            )
        },
    )
}

/// What the user is told when no backend for the active managed runtime could be
/// installed, whatever the cause beneath it: which runtime, and its ROCm version.
/// `runtime_key` is the configured one; with none configured the newest managed
/// runtime is the active one, and its version stands in for the key.
fn no_backend_for_runtime(runtime_key: Option<&str>, rocm_version: &str) -> String {
    format!(
        "No verified Lemonade llama.cpp ROCm backend is available for active runtime {} \
         (ROCm {rocm_version})",
        runtime_key.unwrap_or(rocm_version)
    )
}

/// Test-only: makes the alignment to the active managed runtime fail, so a
/// black-box scenario can check what the user is told and what is left on disk.
#[cfg(feature = "e2e-test-hooks")]
const ALIGNMENT_FAILURE_TEST_ENV: &str = "ROCM_E2E_LEMONADE_ALIGNMENT_FAILURE";

/// Runs the real tier and revert steps with every attempt failing and nothing
/// downloaded. It goes straight to them because the checks before them depend on the
/// host: a runtime whose version Lemonade already pins, or a host that selects
/// Vulkan, has nothing to align. The record the failure leaves is removed, because
/// the runtime tree is shared with the scenarios that follow, whose installs it
/// would refuse.
#[cfg(any(test, feature = "e2e-test-hooks"))]
fn fail_alignment_for_e2e(
    paths: &AppPaths,
    manifest: &mut LemonadeInstallManifest,
    runtime_key: Option<String>,
) -> Result<Option<String>> {
    let target_version = active_rocm_sdk_version_for_alignment(paths)?
        .context("the forced alignment failure needs an active managed ROCm release")?;
    let backend_versions_path = manifest.runtime_dir.join(BACKEND_VERSIONS_RESOURCE);
    let pinned_version = read_backend_versions_therock_version(&backend_versions_path)
        .context("the forced alignment failure needs a pinned ROCm version")?;
    let result = align_llamacpp_backend_to_version(
        manifest,
        &backend_versions_path,
        &target_version,
        &pinned_version,
        false,
        |_manifest, _target, _force, _label| false,
        |_manifest, _force| bail!("a failed alignment must not install the pinned backend"),
        |_target, _pinned| {
            Ok(LlamacppBuilds {
                newest_with_asset: Ok("e2e-newer-build".to_owned()),
                pinned_build_ships_asset: None,
            })
        },
        SystemTime::now,
        &mut |message| eprintln!("Warning: {message}"),
    );
    clear_alignment_failure(&manifest.runtime_dir)?;
    result.with_context(|| no_backend_for_runtime(runtime_key.as_deref(), &target_version))
}

/// The gate and lookup chain behind [`prepare_llamacpp_backend_for_active_rocm`],
/// isolated from its real dependencies (the active-SDK/config lookup, the packaged
/// pin file, and the `lemond`-spawning backend probe) so this crate's own unit tests
/// can drive the disabled early return and the probe-error failure -- two of the
/// branches that decide whether any alignment is even attempted, which previously had
/// no coverage outside a `@nightly @requires-gpu` e2e lane. `disabled` is
/// [`lemonade_backend_alignment_disabled`]'s resolved value, passed in for the same
/// reason `align` (below) takes it as a parameter: a test can drive both branches
/// without touching process environment. `unsupported_platform` is likewise resolved
/// by the caller (`!runtime_is_linux() && !runtime_is_windows()`) rather than read
/// here, so a test can drive the OS-gate branch without depending on the real
/// platform the suite happens to run on -- previously this gate called the
/// `const fn` platform checks directly and had no coverage outside a
/// `@nightly @requires-gpu` e2e lane.
///
/// This function, not `align`, is the real production enforcement point for the
/// opt-out: the single production call site passes `disabled` straight through to
/// `align`, but every one of *this* function's own skip branches returns before
/// `align` is ever reached, so `align`'s production call always sees `disabled ==
/// false` here as well as there. `align`'s own `if disabled` branch exists only so
/// its unit tests can pin the state machine's half of the contract (the pin and
/// llama.cpp tag staying untouched) without duplicating this whole call chain.
///
/// `now` is the clock the recorded-failure check reads, and `notice` receives the
/// lines that check prints, so a test can drive the 24-hour window and assert each
/// line together with the state it describes. `active_runtime_key` is asked only for
/// the runtime a failure names.
#[allow(clippy::too_many_arguments)]
fn prepare_llamacpp_backend_for_active_rocm_impl(
    manifest: &mut LemonadeInstallManifest,
    disabled: bool,
    unsupported_platform: bool,
    now: impl Fn() -> SystemTime,
    mut notice: impl FnMut(String),
    mut active_rocm_sdk_version: impl FnMut() -> Result<Option<String>>,
    active_runtime_key: impl Fn() -> Option<String>,
    mut pinned_version_lookup: impl FnMut(&Path) -> Option<String>,
    mut selected_backend_lookup: impl FnMut(&LemonadeInstallManifest) -> Result<Option<String>>,
    mut fallback_install: impl FnMut(&mut LemonadeInstallManifest, bool) -> Result<()>,
    restore_packaged_pins: impl FnMut(&LemonadeInstallManifest) -> Result<Option<PinFileBackup>>,
    mut align: impl FnMut(
        &mut LemonadeInstallManifest,
        &Path,
        &str,
        &str,
        bool,
    ) -> Result<Option<String>>,
) -> Result<Option<String>> {
    // Announced here, unconditionally, rather than only where `align` happens to be
    // reached: every one of the skip branches below -- not Linux, no active SDK
    // version, unreadable pin, pin already matches, the vulkan-fallback probe --
    // would otherwise leave a user who set the variable unable to tell it took
    // effect, exactly the silence this message exists to avoid.
    if disabled {
        eprintln!(
            "Lemonade backend alignment is disabled by {LEMONADE_BACKEND_ALIGNMENT_DISABLED_ENV}; \
             using whatever backend_versions.json already pins."
        );
        // Checked earliest, before even the cheap version/pin lookups below, let alone
        // the vulkan-gate probe (a real `lemond` spawn) -- none of that work is worth
        // doing when the opt-out means its result can't change what happens next.
        fallback_install(manifest, false)?;
        return Ok(None);
    }
    // Alignment is only ever verifiable on Linux (`ldd`-based) and Windows
    // (DLL-presence-based); [`rocm_backend_resolves`] always reports unresolved
    // everywhere else, so attempting it there can only burn up to three multi-GB
    // backend installs and a network round-trip for a guaranteed-futile outcome.
    // Skip straight to the ordinary pinned-version install.
    if unsupported_platform {
        fallback_install(manifest, false)?;
        return Ok(None);
    }

    let target_version = active_rocm_sdk_version().unwrap_or_else(|error| {
        eprintln!(
            "Warning: could not determine the active ROCm SDK version to align Lemonade's \
             backend with: {error:#}"
        );
        None
    });
    let Some(target_version) = target_version else {
        fallback_install(manifest, false)?;
        return Ok(None);
    };

    // From here on a managed release is active, so any failure to get a ROCm backend
    // for it is reported as that, and no other ROCm version is installed in its place.
    let no_backend = || no_backend_for_runtime(active_runtime_key().as_deref(), &target_version);

    let backend_versions_path = manifest.runtime_dir.join(BACKEND_VERSIONS_RESOURCE);
    let Some(pinned_version) = pinned_version_lookup(&backend_versions_path) else {
        // Nothing says which ROCm version an install of the ROCm backend would fetch.
        let selected_backend = selected_backend_lookup(manifest).with_context(no_backend)?;
        if should_attempt_llamacpp_backend_alignment(selected_backend.as_deref()) {
            return Err(anyhow!(
                "no ROCm version could be read from {}",
                backend_versions_path.display()
            )
            .context(no_backend()));
        }
        fallback_install(manifest, false)?;
        return Ok(None);
    };
    if pinned_version == target_version {
        // Either Lemonade's own pin already is the active ROCm version, or an
        // earlier run aligned the pin and it was kept. The second case can go
        // stale: the build the pin names may since have been withdrawn, and
        // this branch never revisits the pin, so the install fails on every
        // run until something restores it.
        return install_pinned_backend_or_restore_packaged_pins(
            manifest,
            &mut fallback_install,
            restore_packaged_pins,
            || {
                let packaged = pinned_version_lookup(&backend_versions_path);
                (packaged.as_deref() != Some(target_version.as_str())).then(no_backend)
            },
            &mut |message| eprintln!("Warning: {message}"),
        );
    }

    // An earlier install already tried this same alignment and it failed. Its
    // revert put the pin back to `pinned_version`, which still differs from the
    // target, so without this check every install would download both tiers'
    // builds again to fail the same way. Checked before the backend probe below,
    // which starts `lemond`: an alignment is only recorded as failed after that probe
    // chose the ROCm backend.
    match read_alignment_failure(&manifest.runtime_dir) {
        StoredAlignmentFailure::Recorded(failure) => {
            let now = now();
            if failure.skips_alignment(&target_version, &pinned_version, &manifest.version, now) {
                // The pinned backend is for another ROCm version, so remembering
                // the failure means failing again, not installing that one.
                return Err(anyhow!(failure.skip_notice(now)).context(no_backend()));
            }
        }
        // Removed rather than only skipped: left in place it would print this
        // warning on every install, and whether the alignment then runs is decided
        // below (the probe can still skip it), so the warning claims neither.
        // Accepted risk: a transient read failure (e.g. a sharing violation during a
        // concurrent install's rename) deletes a valid record, costing one extra
        // alignment attempt.
        StoredAlignmentFailure::Unreadable(reason) => {
            notice(match clear_alignment_failure(&manifest.runtime_dir) {
                Ok(()) => format!(
                    "Warning: removed an unreadable record of an earlier failed Lemonade \
                     backend alignment ({reason})."
                ),
                // `reason` and `error` both name the record's path; `error`'s
                // root cause is the part `reason` does not already say.
                Err(error) => format!(
                    "Warning: the record of an earlier failed Lemonade backend alignment is \
                     unreadable ({reason}) and could not be removed ({}); \
                     `{REINSTALL_LEMONADE_COMMAND}` removes it.",
                    error.root_cause()
                ),
            });
        }
        StoredAlignmentFailure::Absent => {}
    }

    // Verification below requires the backend Lemonade selects to be `rocm`
    // specifically ([`try_llamacpp_backend_alignment`]'s `has_usable_binary` gate) --
    // it falls back to `vulkan` on hosts where Lemonade's ROCm build is unsupported
    // (WSL2 being the documented case), and no tier can ever pass there. Check which
    // backend this host actually gets *before* patching `backend_versions.json`, the
    // same guaranteed-futile case already short-circuited for Windows above: otherwise
    // every install on such a host burns two forced reinstalls plus a GitHub round-trip
    // discovering what this cheap query already knows.
    //
    // A probe that fails is a failure of the install: an install that went ahead could
    // select the ROCm backend and fetch the pinned ROCm version for it.
    let selected_backend = selected_backend_lookup(manifest)
        .context("could not determine which llama.cpp backend this host would select")
        .with_context(no_backend)?;
    if !should_attempt_llamacpp_backend_alignment(selected_backend.as_deref()) {
        fallback_install(manifest, false)?;
        return Ok(None);
    }

    align(
        manifest,
        &backend_versions_path,
        &target_version,
        &pinned_version,
        disabled,
    )
    .with_context(no_backend)
}

/// Install the backend `backend_versions.json` already pins. When that fails,
/// put the pin file back to what the embeddable ships and install once more
/// against it, unless the install client reports that it failed after Lemonade said
/// it was complete: a second request for the same backend can then be answered as
/// done from the runtime already in place, so the failure is returned as it is.
///
/// This is the recovery for a pin an earlier alignment kept and that can no
/// longer be installed. It is deliberately a no-op when the file already holds
/// the packaged values (the pin is genuinely Lemonade's own, so a second
/// attempt would fail the same way and only hide the first error behind a
/// retry).
///
/// It recovers a stale llama.cpp build only, not a ROCm version.
/// `restored_pins_refusal` is asked once the packaged pins are in the file, and says
/// why they must not be installed when they name a ROCm version other than the active
/// runtime's: installing them would download a second ROCm runtime. The previous pin
/// file is then put back, what the first attempt left in the backend directories is
/// removed, and the original error is returned under that reason.
///
/// The retry is a forced reinstall into the shared tree, so it is wrapped the way
/// alignment's own revert is: the existing ROCm backend directories are set aside
/// first and put back if the retry fails, so a failed retry does not leave the host
/// without a ROCm backend, and a retry that succeeds does not leave two builds side
/// by side for `find_binary_in` to choose between.
///
/// The ROCm backend entries are listed before the first attempt, not set aside
/// before it (that would move a working backend on every plain install). The
/// first attempt can itself leave a partial build directory, and the set-aside
/// that follows it would carry that partial along and put it "back" if the retry
/// fails too. So after a failed retry, once the directories are put back, every
/// ROCm entry that was not in the listing is removed.
///
/// Known limitation, shared with alignment's own revert: between the set-aside
/// and the put-back the working backend lives only under a `.pre-alignment`
/// name, and a process killed in that window leaves it there. Nothing recovers it
/// automatically, because the runtime tree is shared between processes and a
/// leftover aside cannot be told from another process's install in progress.
///
/// The previous pin file is held in memory only, so a process killed during the
/// forced retry leaves the restored (packaged) pins on disk and the previous bytes
/// are lost. That is accepted: the two pins are Lemonade's own defaults, the next
/// install re-runs alignment against them, and persisting the backup to a file in
/// the shared tree would reintroduce the orphan problem above.
///
/// Scope: only the branch where the kept pin equals the active ROCm version calls
/// this. Every other `fallback_install` call in
/// [`prepare_llamacpp_backend_for_active_rocm_impl`] installs what the file pins
/// and does not restore: the alignment opt-out, an unsupported platform, no active
/// SDK version, and a probe that selects a backend other than ROCm (Vulkan, or
/// none). [`align_llamacpp_backend_to_version`] does not call
/// `restore_packaged_pins` either: its revert puts back the pin the alignment
/// started from rather than the packaged one.
///
/// What is reported when it does not recover:
/// - a failed restore reports the original install error, which is the one the
///   user can act on;
/// - a failed retry reports the retry's error (the first error was already
///   printed in the warning), puts the backend directories back, and puts the
///   previous pin file back. Any install failure but the after-`complete` one
///   starts a restore, including a transient network or disk error, so a pin
///   that was fine must not stay discarded by a retry that failed for another
///   reason.
///
/// `warn` receives each message printed to the user, so the message and the
/// resulting pin-file state are asserted together in the tests.
fn install_pinned_backend_or_restore_packaged_pins(
    manifest: &mut LemonadeInstallManifest,
    fallback_install: &mut impl FnMut(&mut LemonadeInstallManifest, bool) -> Result<()>,
    mut restore_packaged_pins: impl FnMut(&LemonadeInstallManifest) -> Result<Option<PinFileBackup>>,
    restored_pins_refusal: impl FnOnce() -> Option<String>,
    warn: &mut impl FnMut(String),
) -> Result<Option<String>> {
    let entries_before = list_rocm_llamacpp_backend_entries(manifest);
    let Err(install_error) = fallback_install(manifest, false) else {
        return Ok(None);
    };
    // The install client says a second request for the same backend can be answered
    // as done for an install that failed after `complete` (`NotRetried` in
    // `backend_install.rs`). Whether restored pins would make it do the runtime step
    // again is not established, so that failure is returned as it is. The other
    // `NotRetried` case, an
    // install that may still be running, cannot hold here: `fallback_install` runs
    // each install in its own `lemond`, which `install_best_llamacpp_backend`
    // (`llamacpp_backend.rs`) force-stops and waits for before it returns.
    if install_error
        .downcast_ref::<crate::backend_install::NotRetried>()
        .is_some_and(crate::backend_install::NotRetried::after_complete)
    {
        return Err(install_error);
    }
    match restore_packaged_pins(manifest) {
        Ok(Some(backup)) => {
            if let Some(refusal) = restored_pins_refusal() {
                prune_rocm_llamacpp_backend_entries_not_in(manifest, &entries_before);
                if let Err(put_back_error) = backup.put_back() {
                    warn(format!(
                        "the previous {BACKEND_VERSIONS_RESOURCE} could not be put back: \
                         {put_back_error:#}"
                    ));
                }
                return Err(install_error.context(refusal));
            }
            // The root cause, not the whole chain: the chain carries the advice to
            // run `--reinstall` and retry, which this step is about to do itself.
            warn(format!(
                "the llama.cpp backend pinned in {BACKEND_VERSIONS_RESOURCE} could not be \
                 installed ({}); restored the pins Lemonade ships and trying again.",
                install_error.root_cause()
            ));
            // Forced: the failed attempt may have left a half-installed backend
            // for the withdrawn pin.
            let aside_dirs = set_aside_rocm_llamacpp_backend_dirs(manifest);
            match fallback_install(manifest, true) {
                Ok(()) => {
                    resolve_rocm_llamacpp_backend_dirs_aside(manifest, &aside_dirs, true);
                    Ok(None)
                }
                Err(retry_error) => {
                    resolve_rocm_llamacpp_backend_dirs_aside(manifest, &aside_dirs, false);
                    // What the put-back restored includes whatever the first
                    // attempt left behind; only what existed before it is kept.
                    prune_rocm_llamacpp_backend_entries_not_in(manifest, &entries_before);
                    match backup.put_back() {
                        Ok(()) => warn(format!(
                            "the pins Lemonade ships could not be installed either; put the \
                             previous {BACKEND_VERSIONS_RESOURCE} back."
                        )),
                        Err(put_back_error) => warn(format!(
                            "the pins Lemonade ships could not be installed either, and the \
                             previous {BACKEND_VERSIONS_RESOURCE} could not be put back: \
                             {put_back_error:#}"
                        )),
                    }
                    Err(retry_error)
                }
            }
        }
        Ok(None) => Err(install_error),
        Err(restore_error) => {
            warn(format!(
                "could not restore the pins Lemonade ships in {BACKEND_VERSIONS_RESOURCE}: \
                 {restore_error:#}"
            ));
            Err(install_error)
        }
    }
}

/// The Tier 1 / Tier 2 / revert state machine, isolated from the config and active-SDK
/// lookups above so it can be exercised in tests against a temp `backend_versions.json`
/// with the install/align/tag-lookup steps injected, instead of spawning a real
/// `lemond` and reaching GitHub.
///
/// `disabled` is the resolved value of [`lemonade_backend_alignment_disabled`], passed
/// in rather than read here so a test can drive both branches without touching process
/// environment (mirrors vLLM's `torch_alignment_disabled` parameter). The real
/// production enforcement of the opt-out lives one level up, in
/// [`prepare_llamacpp_backend_for_active_rocm_impl`]: its own early return skips
/// every lookup this function depends on, so its single production call site always
/// passes `disabled == false` here. This function's own `if disabled` branch exists
/// only so its unit tests can pin this half of the contract (the pin and llama.cpp
/// tag staying untouched when the flag is set) without spinning up the whole call
/// chain above it. The user-facing announcement lives in
/// [`prepare_llamacpp_backend_for_active_rocm_impl`] as well, so it fires on every
/// skip path the opt-out affects, not only the one this function's own gate reaches.
///
/// When no attempt produces a verified backend this puts both pins back and fails.
/// It never installs the backend pinned for `pinned_version`: that install also
/// downloads a separate ROCm runtime of that version. `fallback_install` is therefore
/// reached only through the opt-out. Each attempt has already put the backend
/// directories back as they were ([`try_llamacpp_backend_alignment`]).
///
/// The failure is recorded ([`crate::alignment_record`]), stamped with `now`, so the
/// next install does not repeat it; a verified alignment removes any such record.
/// Nothing is recorded when no attempt was made. `warn` receives the line saying the
/// alignment failed (made once the pin is back on the pinned version, which it
/// names), the warning printed when a record write fails, and the warning printed
/// when clearing the record of an earlier failed alignment fails
/// ([`forget_alignment_failure`]), so a test asserts them with the file state.
#[allow(clippy::too_many_arguments)]
fn align_llamacpp_backend_to_version(
    manifest: &mut LemonadeInstallManifest,
    backend_versions_path: &Path,
    target_version: &str,
    pinned_version: &str,
    disabled: bool,
    mut align: impl FnMut(&mut LemonadeInstallManifest, &str, bool, &str) -> bool,
    mut fallback_install: impl FnMut(&mut LemonadeInstallManifest, bool) -> Result<()>,
    mut lookup_builds: impl FnMut(&str, Option<&str>) -> Result<LlamacppBuilds>,
    now: impl Fn() -> SystemTime,
    warn: &mut impl FnMut(String),
) -> Result<Option<String>> {
    if disabled {
        fallback_install(manifest, false)?;
        return Ok(None);
    }
    // Ask the release listing what exists before downloading anything: a download
    // of an archive the listing shows is absent only 404s, and Lemonade's installer
    // retries it (and rocm-cli retries the whole install once more) before giving up.
    let pinned_tag = read_backend_versions_llamacpp_tag(backend_versions_path);
    let builds = match lookup_builds(target_version, pinned_tag.as_deref()) {
        Ok(builds) => Some(builds),
        Err(error) => {
            eprintln!(
                "Warning: could not look up a llama.cpp build that ships an archive for ROCm \
                 {target_version}: {error:#}"
            );
            None
        }
    };
    // Tier 1 is skipped only on the listing's word that the pinned build lacks the
    // archive. A build the listing does not show, or no listing at all, is still
    // attempted, as before.
    let tier1_known_missing = builds
        .as_ref()
        .is_some_and(|builds| builds.pinned_build_ships_asset == Some(false));
    let newest = builds.map(|builds| builds.newest_with_asset);
    let latest_tag = newest
        .as_ref()
        .and_then(|found| found.as_ref().ok().cloned());
    let tier2_tag = match newest {
        Some(Ok(tag)) if pinned_tag.as_deref() != Some(tag.as_str()) => Some(tag),
        // The pinned tag already is that build; Tier 1 is trying it.
        Some(Ok(_)) | None => None,
        Some(Err(error)) => {
            if tier1_known_missing {
                // Neither tier has a build to download, so nothing is attempted, the
                // pins stay as they are and no failure is recorded: the next install
                // asks the listing again, which costs no download.
                return Err(error.context(format!(
                    "no llama.cpp build ships a ROCm {target_version} backend yet"
                )));
            }
            eprintln!(
                "Warning: could not look up a llama.cpp build that ships an archive for ROCm \
                 {target_version}: {error:#}"
            );
            None
        }
    };

    write_backend_versions_therock_version(backend_versions_path, target_version)
        .with_context(|| format!("could not pin Lemonade's backend to ROCm {target_version}"))?;

    // Tier 1: keep Lemonade's own pinned llama.cpp build, just point it at the active
    // ROCm version. Works when that specific build's release actually shipped a
    // matching ROCm-version asset. Always forces a reinstall: this whole function
    // only runs when the pin actually changed (the `pinned_version == target_version`
    // check above), so a backend already on disk was installed against the OLD
    // pin and must not be trusted just because it happens to still resolve.
    if tier1_known_missing {
        eprintln!(
            "Lemonade's pinned llama.cpp build {} ships no archive for ROCm {target_version}; \
             trying the newest build that does.",
            pinned_tag.as_deref().unwrap_or("(none)")
        );
    } else if align(manifest, target_version, true, "its pinned llama.cpp build") {
        forget_alignment_failure(manifest, warn);
        return Ok(Some(target_version.to_owned()));
    }

    // Tier 2: the pinned build may simply be too old to ever have shipped a
    // matching ROCm-version asset — Lemonade only started publishing per-ROCm-
    // version builds partway through its release history, and the embeddable's
    // pin (frozen at whatever build was current when this Lemonade version was
    // cut) does not track that. Point at the newest build that actually ships an
    // archive for the active ROCm version instead, still paired with that version,
    // forcing a real reinstall attempt regardless of whatever Tier 1 left on disk.
    let found_tag_applied = match tier2_tag {
        Some(tag) => match write_backend_versions_llamacpp_tag(backend_versions_path, &tag) {
            Ok(()) => true,
            Err(error) => {
                eprintln!(
                    "Warning: could not pin Lemonade's backend to llama.cpp {tag}: {error:#}"
                );
                false
            }
        },
        None => false,
    };
    if found_tag_applied
        && align(
            manifest,
            target_version,
            true,
            "the newest llama.cpp build for this ROCm version",
        )
    {
        forget_alignment_failure(manifest, warn);
        return Ok(Some(target_version.to_owned()));
    }

    // Neither tier produced a verified GPU backend. Put both pins back as they were.
    // Best-effort, with a warning: the alignment failure is what gets reported, though
    // a pin that cannot be restored keeps holding the unverified target version.
    match write_backend_versions_therock_version(backend_versions_path, pinned_version) {
        // Said once the pin names that version again, since the line says so.
        Ok(()) => warn(alignment_reverted(target_version, pinned_version)),
        Err(error) => eprintln!(
            "Warning: could not restore Lemonade's default pinned backend version \
             ({pinned_version}): {error:#}"
        ),
    }
    if found_tag_applied {
        // Best-effort, matching the therock.version restore above. Restore the original
        // tag when there was one; otherwise Tier 2 pinned a key that did not exist
        // before, so removing it (not writing some placeholder) is what "reverted" means.
        let restore_result = match pinned_tag.as_deref() {
            Some(tag) => write_backend_versions_llamacpp_tag(backend_versions_path, tag),
            None => remove_backend_versions_llamacpp_tag(backend_versions_path),
        };
        if let Err(error) = restore_result {
            eprintln!(
                "Warning: could not restore Lemonade's default pinned llama.cpp build tag: \
                 {error:#}"
            );
        }
    }
    let failure = AlignmentFailure {
        target_rocm_version: target_version.to_owned(),
        pinned_rocm_version: pinned_version.to_owned(),
        pinned_llamacpp_tag: pinned_tag,
        latest_llamacpp_tag: latest_tag,
        lemonade_version: manifest.version.clone(),
        failed_at_unix_secs: unix_secs(now()),
    };
    if let Err(error) = write_alignment_failure(&manifest.runtime_dir, &failure) {
        warn(format!(
            "could not record that aligning Lemonade's ROCm backend to {target_version} \
             failed, so the next install tries it again: {error:#}"
        ));
    }
    // `--reinstall`, because it also clears the record just written.
    bail!(
        "aligning Lemonade's ROCm backend to {target_version} failed; run \
         `{REINSTALL_LEMONADE_COMMAND}` to try again"
    )
}

/// Remove the record of an earlier failed alignment once an alignment has been
/// verified, so it cannot skip a later one. Best-effort, with a warning: a record
/// left behind is not read while the pin equals the version it was aligned to,
/// which is what a verified alignment leaves. It is read by any later install
/// whose pin differs from the active ROCm version, and skips that install's
/// alignment when its target, pin and Lemonade version all match the attempt and
/// it is under [`ALIGNMENT_RETRY_AFTER`] old. A record outlives a verified
/// alignment only when this removal failed (records are written only on a failed
/// alignment, and every verified one removes them here).
///
/// [`ALIGNMENT_RETRY_AFTER`]: crate::alignment_record::ALIGNMENT_RETRY_AFTER
fn forget_alignment_failure(manifest: &LemonadeInstallManifest, warn: &mut impl FnMut(String)) {
    if let Err(error) = clear_alignment_failure(&manifest.runtime_dir) {
        warn(format!(
            "could not remove the record of an earlier failed Lemonade backend alignment: \
             {error:#}"
        ));
    }
}

/// Attempt one llama.cpp backend install aligned to `target_version`'s ROCm pairing
/// (already written into `resources/backend_versions.json`), then verify — never
/// simply trust Lemonade's own reported success — that the resulting GPU backend
/// actually resolves against rocm-cli's active ROCm SDK (AGENTS.md §6: no silent CPU
/// fallback). `force_reinstall` must be `true` for every caller here: alignment is
/// only ever attempted when the pin actually changed, and a skipped "already
/// installed" reinstall would leave a stale, pre-alignment binary that can still
/// pass the `ldd`-resolves check below, reporting success for a version that was
/// never actually installed. Returns whether a verified backend is now in place; on
/// success, `manifest.backend_name` is updated to match it. `install` is the backend
/// install and `warn` receives what the user is told when the attempt does not
/// produce a verified backend, so a test asserts that text where it is printed.
fn try_llamacpp_backend_alignment(
    manifest: &mut LemonadeInstallManifest,
    target_version: &str,
    force_reinstall: bool,
    attempt_label: &str,
    install: impl FnOnce(&mut LemonadeInstallManifest, bool) -> Result<()>,
    warn: &mut impl FnMut(String),
) -> bool {
    debug_assert!(
        force_reinstall,
        "every alignment attempt must force a reinstall; see the doc comment above"
    );
    let aside_dirs = set_aside_rocm_llamacpp_backend_dirs(manifest);
    // No `NotRetried` check here, unlike `install_pinned_backend_or_restore_packaged_pins`:
    // every install runs in its own `lemond`, which `install_best_llamacpp_backend`
    // (`llamacpp_backend.rs`, the `install` every caller outside the tests passes)
    // force-stops and waits for before it returns, so a later attempt cannot overlap this
    // one. A later request answered `complete` for an install that failed after it
    // (`NotRetried` in `backend_install.rs`) is not guarded against here either;
    // `llamacpp_backend_alignment_succeeded` only requires that the backend binary found
    // resolves against the active ROCm SDK, which says nothing about whether Lemonade's
    // own runtime step finished.
    let install_result = install(manifest, force_reinstall);
    // `ensure_best_llamacpp_backend` records the backend it attempted into
    // `manifest.backend_name` before the fallible install step runs, so this is accurate
    // even when `install_result` is `Err` below. Scoping to it — rather than scanning
    // every backend directory — means a stale `rocm-*` directory left by an earlier
    // attempt can never be mistaken for this round's verification, including when this
    // round actually picked `vulkan`.
    let backend_name = manifest.backend_name.clone();
    let has_usable_binary = backend_name == ROCM_BACKEND_NAME
        && lemonade_process_environment().is_ok_and(|process_env| {
            find_llama_server_binary_for_backend(manifest, &backend_name)
                .is_some_and(|binary| rocm_backend_resolves(&binary, &process_env))
        });
    let succeeded = llamacpp_backend_alignment_succeeded(&install_result, has_usable_binary);
    resolve_rocm_llamacpp_backend_dirs_aside(manifest, &aside_dirs, succeeded);
    if !succeeded {
        warn(alignment_attempt_failure(
            attempt_label,
            target_version,
            &install_result,
            has_usable_binary,
        ));
        return false;
    }
    eprintln!("Aligned Lemonade's ROCm backend to {target_version} using {attempt_label}.");
    true
}

/// What an alignment attempt that did not produce a verified backend tells the
/// user. The reason is the install's error without the advice to run `--reinstall`
/// and retry that its outermost layer carries (see `BACKEND_INSTALL_RETRY_FAILED`):
/// that advice is right when nothing follows but contradicts a CLI that moves on to
/// the next attempt by itself, and after the last one the install's own error gives
/// it. The rest of the chain stays, so a failure to reach Lemonade still says at which
/// address.
fn alignment_attempt_failure(
    attempt_label: &str,
    target_version: &str,
    install_result: &Result<()>,
    has_usable_binary: bool,
) -> String {
    match install_result {
        Ok(()) => format!(
            "{attempt_label} installed for ROCm {target_version}, but its GPU backend does not \
             resolve against rocm-cli's active ROCm SDK; not using it."
        ),
        // Deliberately not "may predate this attempt": since the install test-runs
        // the backend it just installed (ROCMAI-545), this branch is now reached just
        // as often by a binary this very round wrote and that then would not run. Only
        // `has_usable_binary` is known here — the libraries resolve — so that is all
        // this says.
        Err(error) if has_usable_binary => format!(
            "aligning {attempt_label} to ROCm {target_version} did not complete ({}); a backend \
             binary is present and its libraries resolve, but nothing in this attempt verified \
             that it serves, so it is not trusted.",
            crate::llamacpp_backend::without_retry_advice(error)
        ),
        Err(error) => format!(
            "could not install {attempt_label} for ROCm {target_version}: {}",
            crate::llamacpp_backend::without_retry_advice(error)
        ),
    }
}

/// What the user is told when no alignment attempt produced a verified backend and
/// the pin is back on the version it named before. It says that version's backend was
/// not installed, because a user may otherwise expect Lemonade's own choice in place.
fn alignment_reverted(target_version: &str, pinned_version: &str) -> String {
    format!(
        "could not align Lemonade's ROCm backend to {target_version}; the pin is back on ROCm \
         {pinned_version}, and the backend for that version was not installed."
    )
}

/// Whether an alignment attempt counts as a verified success: the install must
/// have actually completed, not merely have left behind some binary that
/// happens to resolve. `ldd`-based verification cannot tell a stale build
/// (paired with a different ROCm version, possibly left over from before this
/// attempt) from a version-matched one, so a failed install must never be
/// forgiven by a leftover binary passing that check.
const fn llamacpp_backend_alignment_succeeded(
    install_result: &Result<()>,
    has_usable_binary: bool,
) -> bool {
    install_result.is_ok() && has_usable_binary
}

/// GitHub repo backing Lemonade's `llamacpp:rocm-stable` builds. Bumping
/// `resources/backend_versions.json`'s `therock.version` alone doesn't get a
/// ROCm-version-matched build if the pinned tag predates that ROCm version's
/// support: Lemonade only started publishing per-ROCm-version assets partway
/// through this repo's release history, and an embeddable's own pin can be older
/// than that (Lemonade 11.5.1's b9752 was).
const LLAMACPP_ROCM_STABLE_REPO: &str = "lemonade-sdk/llama.cpp";

/// How many of [`LLAMACPP_ROCM_STABLE_REPO`]'s newest releases Tier 2 searches
/// for one that ships the archive it needs: one page of GitHub's release listing,
/// so a single request. How far back that reaches depends on how often the
/// repository publishes, which this repo does not control.
const LLAMACPP_RELEASES_SEARCHED: usize = 30;

/// The `llamacpp:rocm-stable` archive Lemonade downloads for build `tag` paired
/// with ROCm `rocm_version` — the name Lemonade's own installer builds, from the
/// ROCm version's `major.minor` (`10.1.0` -> `rocm-10.1`).
fn llamacpp_rocm_stable_asset_name(tag: &str, rocm_version: &str, windows: bool) -> String {
    let major_minor = rocm_version
        .splitn(3, '.')
        .take(2)
        .collect::<Vec<_>>()
        .join(".");
    if windows {
        format!("llama-{tag}-bin-win-rocm-{major_minor}-x64.zip")
    } else {
        format!("llama-{tag}-bin-ubuntu-rocm-{major_minor}-x64.tar.gz")
    }
}

/// From a GitHub release listing (`GET /repos/{repo}/releases`), the tag of the
/// most recently published release that actually ships the `llamacpp:rocm-stable`
/// archive for `rocm_version` on this platform.
///
/// The newest release is not good enough on its own: a release can be published
/// before, or without, its ROCm archives (`b12013` through `b12086` carry only
/// qualification reports), and a build can skip one ROCm version or one platform.
/// Drafts, prereleases, and assets not reported as `uploaded` are skipped.
fn newest_llamacpp_tag_with_asset(
    releases: &Value,
    rocm_version: &str,
    windows: bool,
) -> Option<String> {
    releases
        .as_array()?
        .iter()
        .filter(|release| {
            !release
                .get("draft")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                && !release
                    .get("prerelease")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
        })
        .filter_map(|release| {
            let tag = release.get("tag_name")?.as_str()?;
            let wanted = llamacpp_rocm_stable_asset_name(tag, rocm_version, windows);
            let ships_asset = release.get("assets")?.as_array()?.iter().any(|asset| {
                asset.get("name").and_then(Value::as_str) == Some(wanted.as_str())
                    && asset.get("state").and_then(Value::as_str) == Some("uploaded")
            });
            let published_at = release.get("published_at")?.as_str()?;
            ships_asset.then_some((published_at, tag))
        })
        .max_by(|left, right| left.0.cmp(right.0))
        .map(|(_, tag)| tag.to_owned())
}

/// What the [`LLAMACPP_ROCM_STABLE_REPO`] release listing says about the archives
/// alignment could download for one ROCm version on this platform.
struct LlamacppBuilds {
    /// The newest build that ships the archive (e.g. `b12003`); the error says
    /// that none of the listed releases does.
    newest_with_asset: Result<String>,
    /// Whether the build `backend_versions.json` pins ships the archive, from the
    /// listing or, for a build older than the listing reaches, from a lookup of
    /// that release by tag. `None` when nothing is pinned or that lookup failed:
    /// only `Some(false)` is GitHub's word that a download of it would 404.
    pinned_build_ships_asset: Option<bool>,
}

/// Whether one GitHub release object lists `asset` as uploaded.
fn release_has_asset(release: &Value, asset: &str) -> bool {
    release
        .get("assets")
        .and_then(Value::as_array)
        .is_some_and(|assets| {
            assets.iter().any(|candidate| {
                candidate.get("name").and_then(Value::as_str) == Some(asset)
                    && candidate.get("state").and_then(Value::as_str) == Some("uploaded")
            })
        })
}

/// Whether the release tagged `tag` in a GitHub release listing ships `asset`;
/// `None` when the listing has no such release.
///
/// Unlike [`newest_llamacpp_tag_with_asset`] this does not skip drafts and
/// prereleases: Lemonade downloads by tag, so a prerelease the pin names is
/// downloadable.
fn release_ships_asset(releases: &Value, tag: &str, asset: &str) -> Option<bool> {
    let release = releases
        .as_array()?
        .iter()
        .find(|release| release.get("tag_name").and_then(Value::as_str) == Some(tag))?;
    Some(release_has_asset(release, asset))
}

/// Query [`LLAMACPP_ROCM_STABLE_REPO`]'s releases for the archives alignment to
/// `rocm_version` could use: the newest build that ships one (queried directly
/// rather than assumed, since the embeddable's own pinned tag cannot be trusted to
/// have a matching-ROCm-version asset, which is the whole reason Tier 2 exists),
/// and whether `pinned_tag` itself does.
fn llamacpp_builds_for(rocm_version: &str, pinned_tag: Option<&str>) -> Result<LlamacppBuilds> {
    llamacpp_builds_unless_hooked(
        rocm_version,
        pinned_tag,
        alignment_target_is_hooked(),
        fetch_github_json,
    )
}

/// [`llamacpp_builds_for`] with the GitHub fetch injected and the e2e target hook
/// resolved by the caller, so a test reaches both without the network or the
/// process environment.
///
/// When `hooked`, the lookup reports that it cannot vouch, which is what it does for
/// a rate limit or an offline host: [`align_llamacpp_backend_to_version`] then
/// attempts its tiers as it did before the lookup existed. A black-box scenario that
/// names a ROCm version no build ships (`runtime-33`) needs that attempt to fail so
/// the failure is recorded; an honest lookup shows that no build ships the version,
/// so the install fails with no attempt, no revert and no record.
fn llamacpp_builds_unless_hooked(
    rocm_version: &str,
    pinned_tag: Option<&str>,
    hooked: bool,
    fetch: impl FnMut(&str) -> Result<Option<Value>>,
) -> Result<LlamacppBuilds> {
    if hooked {
        bail!("skipped, because the e2e test hook that names the alignment target is set");
    }
    llamacpp_builds_via(rocm_version, pinned_tag, fetch)
}

/// GET `url` from the GitHub API and parse the body as JSON; `None` for a 404.
fn fetch_github_json(url: &str) -> Result<Option<Value>> {
    // `timeout_connect` takes precedence over `timeout` and defaults to 30s, so without
    // it a host that blackholes rather than refuses would stall well past the intended
    // ceiling. The overall timeout also covers reading the listing.
    let agent = rocm_core::http_proxy::agent_builder(url)
        .timeout_connect(Duration::from_secs(15))
        .timeout(Duration::from_secs(30))
        .build();
    let response = match agent.get(url).set("User-Agent", "rocm-cli").call() {
        Ok(response) => response,
        Err(ureq::Error::Status(404, _)) => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("failed to query {url}")),
    };
    response
        .into_json()
        .map(Some)
        .with_context(|| format!("failed to parse response from {url}"))
}

/// [`llamacpp_builds_for`] with the GitHub fetch injected (`None` for a 404), so
/// a test reaches the host-platform choice without the network.
fn llamacpp_builds_via(
    rocm_version: &str,
    pinned_tag: Option<&str>,
    mut fetch: impl FnMut(&str) -> Result<Option<Value>>,
) -> Result<LlamacppBuilds> {
    let url = format!(
        "https://api.github.com/repos/{LLAMACPP_ROCM_STABLE_REPO}/releases?per_page={LLAMACPP_RELEASES_SEARCHED}"
    );
    let body = fetch(&url)?.with_context(|| format!("{url} not found"))?;
    let windows = runtime_is_windows();
    let newest_with_asset = newest_llamacpp_tag_with_asset(&body, rocm_version, windows)
        .with_context(|| {
            format!(
                "none of the {LLAMACPP_RELEASES_SEARCHED} newest {LLAMACPP_ROCM_STABLE_REPO} \
                 releases ships {}",
                llamacpp_rocm_stable_asset_name("<tag>", rocm_version, windows)
            )
        });
    let pinned_build_ships_asset = pinned_tag.and_then(|tag| {
        let asset = llamacpp_rocm_stable_asset_name(tag, rocm_version, windows);
        release_ships_asset(&body, tag, &asset).or_else(|| {
            // Releases are published about twice a day, so the build an embeddable
            // pins is usually older than the listing reaches; look that one up by tag.
            // A tag from a hand-edited pin file is only put in a URL when it is plain.
            if !tag
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
            {
                return None;
            }
            let url = format!(
                "https://api.github.com/repos/{LLAMACPP_ROCM_STABLE_REPO}/releases/tags/{tag}"
            );
            match fetch(&url) {
                Ok(Some(release)) => Some(release_has_asset(&release, &asset)),
                // No release by that tag, so no archive to download from it.
                Ok(None) => Some(false),
                Err(_) => None,
            }
        })
    });
    Ok(LlamacppBuilds {
        newest_with_asset,
        pinned_build_ships_asset,
    })
}

/// Read `resources/backend_versions.json`'s pinned `llamacpp.rocm-stable` build tag.
fn read_backend_versions_llamacpp_tag(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    value
        .get("llamacpp")?
        .get("rocm-stable")?
        .as_str()
        .map(str::to_owned)
}

/// Overwrite `resources/backend_versions.json`'s `llamacpp.rocm-stable` build tag in
/// place, preserving every other key.
fn write_backend_versions_llamacpp_tag(path: &Path, tag: &str) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut value: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    value
        .get_mut("llamacpp")
        .and_then(Value::as_object_mut)
        .with_context(|| format!("{} has no 'llamacpp' object to patch", path.display()))?
        .insert("rocm-stable".to_owned(), Value::String(tag.to_owned()));
    fs::write(path, serde_json::to_vec_pretty(&value)?)
        .with_context(|| format!("failed to write {}", path.display()))
}

/// Remove `resources/backend_versions.json`'s `llamacpp.rocm-stable` key entirely,
/// restoring the "never pinned" state — the counterpart to
/// [`write_backend_versions_llamacpp_tag`] for reverting Tier 2's pin when there was
/// no prior tag to restore it to.
fn remove_backend_versions_llamacpp_tag(path: &Path) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut value: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    value
        .get_mut("llamacpp")
        .and_then(Value::as_object_mut)
        .with_context(|| format!("{} has no 'llamacpp' object to patch", path.display()))?
        .remove("rocm-stable");
    fs::write(path, serde_json::to_vec_pretty(&value)?)
        .with_context(|| format!("failed to write {}", path.display()))
}

/// The active rocm-cli-managed ROCm SDK version to align Lemonade's backend to,
/// restricted to plain `X.Y.Z` release versions. Nightly builds carry a date suffix
/// (e.g. `7.14.0a20260601`) that does not correspond to any llama.cpp build tag
/// Lemonade publishes, so those are left alone rather than guessed at.
///
/// `None` as well when Lemonade does not run with that SDK's environment
/// ([`lemonade_process_environment`]): an adopted system SDK is active, or the active
/// key names no usable runtime. The version lookup would name the newest managed
/// install there, and the backend would be verified against another ROCm.
///
/// Errors (rather than defaulting) when the config can't be loaded: an empty default
/// config would discard the active runtime key and let version selection guess the
/// most-recently-installed runtime, then mutate Lemonade based on that guess.
fn active_rocm_sdk_version_for_alignment(paths: &AppPaths) -> Result<Option<String>> {
    // e2e-only: a black-box scenario names a ROCm version no Lemonade backend
    // build exists for, so the alignment fails the same way on every GPU lane
    // without planting a fake runtime in the runtime tree other scenarios share.
    #[cfg(feature = "e2e-test-hooks")]
    if let Some(version) = std::env::var_os(ALIGNMENT_TARGET_TEST_ENV) {
        return Ok(Some(version.to_string_lossy().into_owned()));
    }
    let config = RocmCliConfig::load(paths)?;
    let active = active_runtime_environment(paths, &config)?;
    let managed = active_managed_therock_environment(paths, &config)?;
    if active.map(|env| env.rocm_root) != managed.map(|env| env.rocm_root) {
        return Ok(None);
    }
    let Some(version) = active_managed_therock_version(paths, &config)? else {
        return Ok(None);
    };
    Ok(looks_like_plain_semver(&version).then_some(version))
}

/// Test-only override of the ROCm version [`active_rocm_sdk_version_for_alignment`]
/// reports. Setting it also stops the release lookup from answering; see
/// [`alignment_target_is_hooked`].
#[cfg(feature = "e2e-test-hooks")]
const ALIGNMENT_TARGET_TEST_ENV: &str = "ROCM_E2E_LEMONADE_ALIGNMENT_TARGET_VERSION";

/// Whether the e2e target override is set, which also stops the release lookup
/// from vouching that no build ships the target; see [`llamacpp_builds_unless_hooked`].
/// Always `false` in a build without `rocm/e2e-test-hooks`.
#[cfg(feature = "e2e-test-hooks")]
fn alignment_target_is_hooked() -> bool {
    std::env::var_os(ALIGNMENT_TARGET_TEST_ENV).is_some()
}

#[cfg(not(feature = "e2e-test-hooks"))]
const fn alignment_target_is_hooked() -> bool {
    false
}

/// Whether `version` is a plain `major.minor.patch` string with no build/date suffix
/// (e.g. `10.0.0`, not `7.14.0a20260601`).
fn looks_like_plain_semver(version: &str) -> bool {
    let parts: Vec<&str> = version.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()))
}

/// Read `resources/backend_versions.json`'s `therock.version` — Lemonade's pin for
/// which private ROCm runtime its `llamacpp:rocm` backend downloads.
fn read_backend_versions_therock_version(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    value
        .get("therock")?
        .get("version")?
        .as_str()
        .map(str::to_owned)
}

/// The ROCm version the ROCm llama.cpp backend of `manifest`'s runtime was fetched
/// for: the `therock.version` pin named in its `backend_versions.json`, when
/// `backend` is in the ROCm family (`rocm`, or a build channel such as `rocm-stable`
/// or `rocm-nightly`, which the direct route passes as the directory it found the
/// server in; [`crate::device_policy::reported_backend`] folds them the same way for
/// the `device:` row). `None` for any other backend, which has no such version, and
/// when the pin cannot be read.
///
/// What the engine publishes when it reports the server ready (ROCMAI-790), so
/// `rocm serve` can say which ROCm version inference runs on, which is Lemonade's own
/// pinned version and not the active runtime's when the backend was not aligned (the
/// opt-out, or a runtime activated since the install). It is the version the pin
/// named when the server became ready, not a measurement of the backend on disk.
/// `align_llamacpp_backend_to_version` writes the pin before it installs and puts it
/// back when that fails, so the pin names the installed backend once an install has
/// finished; where that restore fails, the pin keeps the target that failed
/// verification (the comment at that restore says so) and this names it.
pub(crate) fn backend_rocm_version(
    manifest: &LemonadeInstallManifest,
    backend: &str,
) -> Option<String> {
    if crate::device_policy::reported_backend(backend) != ROCM_BACKEND_NAME {
        return None;
    }
    read_backend_versions_therock_version(&manifest.runtime_dir.join(BACKEND_VERSIONS_RESOURCE))
}

/// Overwrite `resources/backend_versions.json`'s `therock.version` in place,
/// preserving every other key. Lemonade's own comment in that file invites exactly
/// this: "You can modify these values to pin specific versions without rebuilding the
/// application."
fn write_backend_versions_therock_version(path: &Path, version: &str) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut value: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    value
        .get_mut("therock")
        .and_then(Value::as_object_mut)
        .with_context(|| format!("{} has no 'therock' object to patch", path.display()))?
        .insert("version".to_owned(), Value::String(version.to_owned()));
    fs::write(path, serde_json::to_vec_pretty(&value)?)
        .with_context(|| format!("failed to write {}", path.display()))
}

/// Whether the vulkan-gate probe's result means alignment could possibly succeed --
/// only when the host would select Lemonade's `rocm` backend by itself. Any other
/// selection (including the probe itself failing to determine one) means every
/// alignment tier is guaranteed to fail ([`try_llamacpp_backend_alignment`]'s
/// `has_usable_binary` gate requires the `rocm` backend specifically), so callers
/// should skip straight to an ordinary install instead of patching
/// `backend_versions.json` and burning two forced reinstalls plus a GitHub round-trip
/// discovering what this decision already knows. A pure function so this gate is
/// unit-testable without spawning the real `lemond` process
/// [`best_llamacpp_backend_for_host`] needs.
fn should_attempt_llamacpp_backend_alignment(selected_backend: Option<&str>) -> bool {
    selected_backend == Some(ROCM_BACKEND_NAME)
}

/// Suffix appended to a ROCm-family backend directory moved aside by
/// [`set_aside_rocm_llamacpp_backend_dirs`].
const BACKEND_DIR_ASIDE_SUFFIX: &str = ".pre-alignment";

/// Move every existing ROCm-family llama.cpp backend directory aside (rather than
/// deleting it outright) before a forced alignment reinstall, so a failed install can
/// be recovered from via [`resolve_rocm_llamacpp_backend_dirs_aside`] instead of
/// leaving the host with no ROCm backend at all. Lemonade's installer extracts each
/// build into its own build-numbered subdirectory rather than replacing one in place,
/// so a tier that installs a different `therock.version`/llama.cpp tag than a prior
/// attempt (or the pinned default) can otherwise leave two builds side by side --
/// after which [`crate::llamacpp_backend::find_binary_in`]'s directory-order fallback, used by both alignment
/// verification and `rocm serve`, may resolve to whichever build a rejected tier
/// installed instead of the one just verified.
///
/// Returns the `(original, aside)` pairs actually moved; only those need resolving.
fn set_aside_rocm_llamacpp_backend_dirs(
    manifest: &LemonadeInstallManifest,
) -> Vec<(PathBuf, PathBuf)> {
    let llamacpp_dir = manifest.runtime_dir.join("bin").join("llamacpp");
    ROCM_LLAMACPP_BACKEND_DIRS
        .iter()
        .filter_map(|backend| {
            let original = llamacpp_dir.join(backend);
            if !original.exists() {
                return None;
            }
            let aside = llamacpp_dir.join(format!("{backend}{BACKEND_DIR_ASIDE_SUFFIX}"));
            // A leftover aside path from an earlier, interrupted attempt must not
            // block this rename.
            let _ = fs::remove_dir_all(&aside);
            match fs::rename(&original, &aside) {
                Ok(()) => Some((original, aside)),
                Err(error) => {
                    eprintln!(
                        "Warning: could not move {} aside before backend alignment: {error:#}",
                        original.display()
                    );
                    None
                }
            }
        })
        .collect()
}

/// Resolve the aside directories from [`set_aside_rocm_llamacpp_backend_dirs`]: on
/// success, discard them -- the fresh install replaced what they held. On failure,
/// clear every [`ROCM_LLAMACPP_BACKEND_DIRS`] name (not just the ones that were
/// actually asided) before moving each `aside` back into place: a failed install can
/// land its output under a *different* ROCm-family name than the one that was
/// asided (Lemonade extracts each release into its own build-numbered directory
/// rather than replacing one in place), and [`crate::llamacpp_backend::find_binary_in`]'s priority-ordered
/// lookup would otherwise let that stray, unverified directory shadow the good
/// build this function just restored. Best-effort: a failure here just risks the
/// same stale-directory ambiguity the aside exists to prevent, not the reinstall
/// itself.
fn resolve_rocm_llamacpp_backend_dirs_aside(
    manifest: &LemonadeInstallManifest,
    aside_dirs: &[(PathBuf, PathBuf)],
    success: bool,
) {
    if success {
        for (_, aside) in aside_dirs {
            let _ = fs::remove_dir_all(aside);
        }
        return;
    }
    let llamacpp_dir = manifest.runtime_dir.join("bin").join("llamacpp");
    for backend in ROCM_LLAMACPP_BACKEND_DIRS {
        let _ = fs::remove_dir_all(llamacpp_dir.join(backend));
    }
    for (original, aside) in aside_dirs {
        let _ = fs::rename(aside, original);
    }
}

/// The ROCm-family backend directories under `bin/llamacpp/` and the entries
/// directly inside each (Lemonade extracts every build into its own
/// build-numbered subdirectory), as they are right now.
fn list_rocm_llamacpp_backend_entries(
    manifest: &LemonadeInstallManifest,
) -> std::collections::BTreeSet<PathBuf> {
    let llamacpp_dir = manifest.runtime_dir.join("bin").join("llamacpp");
    let mut entries = std::collections::BTreeSet::new();
    for backend in ROCM_LLAMACPP_BACKEND_DIRS {
        let dir = llamacpp_dir.join(backend);
        if !dir.exists() {
            continue;
        }
        entries.insert(dir.clone());
        if let Ok(children) = fs::read_dir(&dir) {
            entries.extend(children.filter_map(Result::ok).map(|child| child.path()));
        }
    }
    entries
}

/// Remove every ROCm-family backend directory, and every entry directly inside
/// one, that is not in `keep` (from [`list_rocm_llamacpp_backend_entries`]).
/// Best-effort, like [`resolve_rocm_llamacpp_backend_dirs_aside`].
fn prune_rocm_llamacpp_backend_entries_not_in(
    manifest: &LemonadeInstallManifest,
    keep: &std::collections::BTreeSet<PathBuf>,
) {
    let llamacpp_dir = manifest.runtime_dir.join("bin").join("llamacpp");
    for backend in ROCM_LLAMACPP_BACKEND_DIRS {
        let dir = llamacpp_dir.join(backend);
        if !dir.exists() {
            continue;
        }
        if !keep.contains(&dir) {
            let _ = fs::remove_dir_all(&dir);
            continue;
        }
        let Ok(children) = fs::read_dir(&dir) else {
            continue;
        };
        for child in children.filter_map(Result::ok).map(|child| child.path()) {
            if !keep.contains(&child) {
                let _ = fs::remove_dir_all(&child).or_else(|_| fs::remove_file(&child));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LLAMACPP_RECIPE;
    use crate::install::platform_binary_name;
    use crate::test_support::{TestRoot, scratch_dir};
    use anyhow::{anyhow, bail};
    use serde_json::json;
    use std::fs;

    fn test_manifest(runtime_dir: PathBuf) -> LemonadeInstallManifest {
        LemonadeInstallManifest {
            env_id: "test".to_owned(),
            version: rocm_deps::LEMONADE_VERSION.to_owned(),
            runtime_dir,
            lemond: PathBuf::from("lemond"),
            lemonade: PathBuf::from("lemonade"),
            backend_recipe: LLAMACPP_RECIPE.to_owned(),
            backend_name: ROCM_BACKEND_NAME.to_owned(),
            installed_at_unix_ms: 0,
        }
    }

    #[test]
    fn plain_semver_accepts_release_versions_only() {
        assert!(looks_like_plain_semver("7.14.0"));
        assert!(looks_like_plain_semver("10.1.0"));
        assert!(!looks_like_plain_semver("7.14.0a20260601"));
        assert!(!looks_like_plain_semver("10.0"));
        assert!(!looks_like_plain_semver("10.0.0.1"));
        assert!(!looks_like_plain_semver(""));
    }

    #[test]
    fn backend_versions_therock_version_round_trips() {
        let dir = scratch_dir("backend-versions-round-trip");
        let path = dir.join("backend_versions.json");
        fs::write(
            &path,
            serde_json::to_vec_pretty(&json!({
                "llamacpp": { "rocm-stable": "b11580" },
                "therock": { "version": "10.1.0", "architectures": ["gfx1151"] },
            }))
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("10.1.0".to_owned())
        );

        write_backend_versions_therock_version(&path, "7.14.0").unwrap();
        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("7.14.0".to_owned())
        );

        // Every other key, including sibling keys under `therock`, is preserved.
        let value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["llamacpp"]["rocm-stable"], "b11580");
        assert_eq!(value["therock"]["architectures"][0], "gfx1151");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn backend_versions_therock_version_missing_object_is_an_error() {
        let dir = scratch_dir("backend-versions-missing-therock");
        let path = dir.join("backend_versions.json");
        fs::write(
            &path,
            serde_json::to_vec_pretty(&json!({"llamacpp": {}})).unwrap(),
        )
        .unwrap();

        assert_eq!(read_backend_versions_therock_version(&path), None);
        assert!(write_backend_versions_therock_version(&path, "7.14.0").is_err());

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn backend_versions_llamacpp_tag_round_trips() {
        let dir = scratch_dir("backend-versions-tag-round-trip");
        let path = dir.join("backend_versions.json");
        fs::write(
            &path,
            serde_json::to_vec_pretty(&json!({
                "llamacpp": { "rocm-stable": "b11580", "vulkan": "b11393" },
                "therock": { "version": "10.1.0" },
            }))
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            Some("b11580".to_owned())
        );

        write_backend_versions_llamacpp_tag(&path, "b12003").unwrap();
        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            Some("b12003".to_owned())
        );

        // Sibling keys, including the unrelated `llamacpp.vulkan` tag and the
        // whole `therock` object, are preserved.
        let value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["llamacpp"]["vulkan"], "b11393");
        assert_eq!(value["therock"]["version"], "10.1.0");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn backend_versions_llamacpp_tag_missing_object_is_an_error() {
        let dir = scratch_dir("backend-versions-missing-llamacpp");
        let path = dir.join("backend_versions.json");
        fs::write(
            &path,
            serde_json::to_vec_pretty(&json!({"therock": {}})).unwrap(),
        )
        .unwrap();

        assert_eq!(read_backend_versions_llamacpp_tag(&path), None);
        assert!(write_backend_versions_llamacpp_tag(&path, "b12003").is_err());

        fs::remove_dir_all(&dir).ok();
    }

    fn write_backend_versions_fixture(path: &Path, therock_version: &str, llamacpp_tag: &str) {
        fs::write(
            path,
            serde_json::to_vec_pretty(&json!({
                "llamacpp": { "rocm-stable": llamacpp_tag },
                "therock": { "version": therock_version },
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn set_aside_then_discard_removes_every_rocm_family_dir_but_not_vulkan() {
        // The bug this guards: Tier 2 installing a different llama.cpp tag than a
        // prior attempt left two build directories side by side, and the
        // directory-order lookup in `find_binary_in` could resolve to whichever one
        // a rejected tier installed instead of the one alignment just verified.
        let dir = scratch_dir("aside-then-discard-rocm-backend-dirs");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        for backend in ["rocm-stable", "rocm-nightly", "rocm", "vulkan"] {
            let backend_dir = llamacpp.join(backend);
            fs::create_dir_all(&backend_dir).unwrap();
            fs::write(backend_dir.join(&server), b"x").unwrap();
        }
        let manifest = test_manifest(runtime_dir);

        let aside_dirs = set_aside_rocm_llamacpp_backend_dirs(&manifest);
        for backend in ["rocm-stable", "rocm-nightly", "rocm"] {
            assert!(
                !llamacpp.join(backend).exists(),
                "{backend} should have been moved aside"
            );
        }
        resolve_rocm_llamacpp_backend_dirs_aside(&manifest, &aside_dirs, true);

        for backend in ["rocm-stable", "rocm-nightly", "rocm"] {
            assert!(
                !llamacpp.join(backend).exists(),
                "{backend} should still be gone after a discard"
            );
            assert!(
                !llamacpp
                    .join(format!("{backend}{BACKEND_DIR_ASIDE_SUFFIX}"))
                    .exists(),
                "{backend}'s aside copy should have been discarded on success"
            );
        }
        assert!(
            llamacpp.join("vulkan").join(&server).is_file(),
            "vulkan is untouched by ROCm alignment and must survive"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resolve_rocm_llamacpp_backend_dirs_aside_restores_on_failure() {
        // The bug this guards: a failed final install (e.g. the revert branch's
        // fallback_install erroring out) must never leave the host with zero ROCm
        // backend directories -- the whole reason to set builds aside instead of
        // deleting them outright.
        let dir = scratch_dir("aside-restores-on-failure");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        let rocm_dir = llamacpp.join("rocm");
        fs::create_dir_all(&rocm_dir).unwrap();
        fs::write(rocm_dir.join(&server), b"original").unwrap();
        let manifest = test_manifest(runtime_dir);

        let aside_dirs = set_aside_rocm_llamacpp_backend_dirs(&manifest);
        assert!(
            !rocm_dir.exists(),
            "the original must be moved aside before the install is attempted"
        );
        // Simulate a failed install leaving nothing behind at the original path.
        resolve_rocm_llamacpp_backend_dirs_aside(&manifest, &aside_dirs, false);

        assert_eq!(
            fs::read(rocm_dir.join(&server)).unwrap(),
            b"original",
            "the pre-existing backend must be restored after a failed install"
        );
        assert!(
            !llamacpp
                .join(format!("rocm{BACKEND_DIR_ASIDE_SUFFIX}"))
                .exists(),
            "the aside copy must be moved back, not left behind"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resolve_rocm_llamacpp_backend_dirs_aside_removes_a_failed_installs_stray_residue() {
        // The bug this guards: a failed install can land its (broken) output under a
        // DIFFERENT ROCm-family name than the one that was asided -- Lemonade
        // extracts each release into its own build-numbered directory rather than
        // replacing one in place. Only cleaning up the asided name left that stray
        // directory on disk, where `find_binary_in`'s priority order
        // (rocm-stable > rocm-nightly > rocm) could shadow the just-restored good
        // build with it.
        let dir = scratch_dir("aside-removes-stray-residue-in-different-dir");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        let rocm_dir = llamacpp.join("rocm");
        fs::create_dir_all(&rocm_dir).unwrap();
        fs::write(rocm_dir.join(&server), b"original").unwrap();
        let manifest = test_manifest(runtime_dir);

        let aside_dirs = set_aside_rocm_llamacpp_backend_dirs(&manifest);
        // Simulate a failed install that landed its (unverified) output in
        // `rocm-stable` instead of `rocm`, the name that was actually asided.
        let stray_dir = llamacpp.join("rocm-stable");
        fs::create_dir_all(&stray_dir).unwrap();
        fs::write(stray_dir.join(&server), b"stray").unwrap();

        resolve_rocm_llamacpp_backend_dirs_aside(&manifest, &aside_dirs, false);

        assert!(
            !stray_dir.exists(),
            "the failed install's residue in a different backend dir must be removed"
        );
        assert_eq!(
            fs::read(rocm_dir.join(&server)).unwrap(),
            b"original",
            "the pre-existing backend must still be restored"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn llamacpp_backend_alignment_requires_both_a_successful_install_and_a_usable_binary() {
        // The bug this guards: a failed install (e.g. Tier 1's pinned build 404ing
        // for a ROCm version it predates) must never be forgiven by a leftover
        // binary from a PREVIOUS, different-version install that happens to still
        // pass the ldd-resolves check -- `ldd` cannot tell the two apart.
        assert!(llamacpp_backend_alignment_succeeded(&Ok(()), true));
        assert!(!llamacpp_backend_alignment_succeeded(&Ok(()), false));
        assert!(!llamacpp_backend_alignment_succeeded(
            &Err(anyhow!("boom")),
            true
        ));
        assert!(!llamacpp_backend_alignment_succeeded(
            &Err(anyhow!("boom")),
            false
        ));
    }

    #[test]
    fn should_attempt_llamacpp_backend_alignment_requires_the_rocm_backend_specifically() {
        // The bug this guards: alignment is guaranteed to fail on a host that falls
        // back to vulkan (WSL2 being the documented case), so it must be skipped for
        // any selection other than exactly `rocm` -- including the probe itself
        // failing to determine one at all.
        assert!(should_attempt_llamacpp_backend_alignment(Some(
            ROCM_BACKEND_NAME
        )));
        assert!(!should_attempt_llamacpp_backend_alignment(Some("vulkan")));
        assert!(!should_attempt_llamacpp_backend_alignment(None));
    }

    #[test]
    fn align_honors_the_disabled_flag_without_touching_the_pin_or_the_injected_steps() {
        // This pins `align`'s own half of the opt-out contract in isolation: the pin
        // and llama.cpp tag stay byte-identical and `align`/`lookup_builds` are never
        // called. The real production gate -- whether this function is even reached
        // with `disabled == true` in the first place -- lives one level up, in
        // `prepare_llamacpp_backend_for_active_rocm_impl`; see
        // `prepare_disabled_early_return_skips_every_lookup_and_installs_unforced`
        // below for that half.
        let dir = scratch_dir("align-disabled");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            true,
            |_manifest, _target, _force_reinstall, _label| {
                panic!("disabled means no alignment attempt of any kind")
            },
            |_manifest, force_reinstall| {
                assert!(
                    !force_reinstall,
                    "the disabled path installs whatever is already pinned, not a fresh reinstall"
                );
                Ok(())
            },
            |_target, _pinned| panic!("disabled means the release lookup must not run either"),
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert_eq!(result.unwrap(), None);
        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("10.1.0".to_owned()),
            "the packaged pin must survive untouched when alignment is disabled"
        );
        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            Some("b11580".to_owned()),
            "the packaged llama.cpp tag must survive untouched when alignment is disabled"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prepare_disabled_early_return_skips_every_lookup_and_installs_unforced() {
        // The real production gate for the opt-out: previously this was covered only
        // by a @nightly @requires-gpu e2e scenario, which every per-PR and
        // merge-queue lane skips -- so a regression that silently re-enabled
        // alignment here shipped green everywhere that actually gates a merge. Every
        // lookup the disabled path is supposed to skip panics if reached; the
        // unforced install is the falsifiable positive.
        let mut manifest = test_manifest(PathBuf::from("unused-runtime-dir"));

        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            true,
            false,
            || SystemTime::UNIX_EPOCH,
            |_| {},
            || panic!("disabled means the active SDK version must never be probed"),
            || panic!("disabled means there is no runtime to name"),
            |_path| panic!("disabled means the packaged pin must never be read"),
            |_manifest| panic!("disabled means the vulkan-fallback probe must never run"),
            |_manifest, force_reinstall| {
                assert!(
                    !force_reinstall,
                    "the disabled path installs whatever is already pinned, not a fresh reinstall"
                );
                Ok(())
            },
            |_manifest| panic!("this path never restores the packaged pins"),
            |_manifest, _path, _target, _pinned, _disabled| {
                panic!("disabled means align must never be reached")
            },
        );

        assert_eq!(result.unwrap(), None);
    }

    #[test]
    fn prepare_unsupported_platform_skips_every_lookup_and_installs_unforced() {
        // The OS gate (neither Linux nor Windows, e.g. macOS): alignment is never
        // verifiable there, so every lookup below it must be skipped the same way the
        // disabled path skips them. Previously this branch called the `const fn`
        // platform checks directly and had no coverage outside a
        // `@nightly @requires-gpu` e2e lane that never runs on such a host.
        let mut manifest = test_manifest(PathBuf::from("unused-runtime-dir"));

        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            false,
            true,
            || SystemTime::UNIX_EPOCH,
            |_| {},
            || panic!("unsupported platform means the active SDK version must never be probed"),
            || panic!("unsupported platform means there is no runtime to name"),
            |_path| panic!("unsupported platform means the packaged pin must never be read"),
            |_manifest| {
                panic!("unsupported platform means the vulkan-fallback probe must never run")
            },
            |_manifest, force_reinstall| {
                assert!(
                    !force_reinstall,
                    "the unsupported-platform path installs whatever is already pinned, not a fresh reinstall"
                );
                Ok(())
            },
            |_manifest| panic!("this path never restores the packaged pins"),
            |_manifest, _path, _target, _pinned, _disabled| {
                panic!("unsupported platform means align must never be reached")
            },
        );

        assert_eq!(result.unwrap(), None);
    }

    #[test]
    fn prepare_probe_error_fails_naming_the_runtime_and_installs_nothing() {
        // A probe that errors (e.g. `lemond` failing to start) leaves it unknown
        // whether this host would select the ROCm backend. An ordinary install could
        // then select it and fetch the ROCm version the file pins beside the active
        // runtime, so the install fails instead.
        let mut manifest = test_manifest(PathBuf::from("unused-runtime-dir"));

        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            false,
            false,
            || SystemTime::UNIX_EPOCH,
            |_| {},
            || Ok(Some("7.14.0".to_owned())),
            || Some(RUNTIME_KEY.to_owned()),
            |_path| Some("10.1.0".to_owned()),
            |_manifest| Err(anyhow!("lemond failed to start")),
            |_manifest, _force_reinstall| panic!("a probe error must install nothing"),
            |_manifest| panic!("this path never restores the packaged pins"),
            |_manifest, _path, _target, _pinned, _disabled| {
                panic!("a probe error must skip align entirely")
            },
        );

        let error = result.unwrap_err();
        assert_eq!(
            error.to_string(),
            no_backend_for_runtime(Some(RUNTIME_KEY), "7.14.0")
        );
        assert!(
            format!("{error:#}").ends_with("lemond failed to start"),
            "{error:#}"
        );
    }

    /// The key of the active runtime in the tests that check a failure names it.
    const RUNTIME_KEY: &str = "release-wheel-multi-arch-7-14-0-feaf90daccc2630b";

    #[test]
    fn a_failure_names_the_runtime_key_and_the_rocm_version() {
        assert_eq!(
            no_backend_for_runtime(Some(RUNTIME_KEY), "7.14.0"),
            format!(
                "No verified Lemonade llama.cpp ROCm backend is available for active runtime \
                 {RUNTIME_KEY} (ROCm 7.14.0)"
            )
        );
        assert!(no_backend_for_runtime(None, "7.14.0").contains("active runtime 7.14.0 "));
    }

    /// With no readable pin, nothing says which ROCm version a ROCm backend install
    /// would fetch, so it fails on a host that would select that backend, and only
    /// there: a Vulkan install fetches no ROCm.
    #[test]
    fn an_unreadable_pin_fails_only_where_the_rocm_backend_would_be_installed() {
        for (selected, installs) in [(ROCM_BACKEND_NAME, 0), ("vulkan", 1)] {
            let mut manifest = test_manifest(PathBuf::from("unused-runtime-dir"));
            let mut installed = 0;

            let result = prepare_llamacpp_backend_for_active_rocm_impl(
                &mut manifest,
                false,
                false,
                || SystemTime::UNIX_EPOCH,
                |message| panic!("no record is read without a pin: {message}"),
                || Ok(Some("7.14.0".to_owned())),
                || Some(RUNTIME_KEY.to_owned()),
                |_path| None,
                |_manifest| Ok(Some(selected.to_owned())),
                |_manifest, force_reinstall| {
                    assert!(!force_reinstall);
                    installed += 1;
                    Ok(())
                },
                |_manifest| panic!("this path never restores the packaged pins"),
                |_manifest, _path, _target, _pinned, _disabled| panic!("there is no pin to align"),
            );

            assert_eq!(installed, installs, "{selected}");
            if installs == 0 {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    no_backend_for_runtime(Some(RUNTIME_KEY), "7.14.0")
                );
            } else {
                assert_eq!(result.unwrap(), None);
            }
        }
    }

    /// A registry record of a managed ROCm `version`, as `rocm install sdk` leaves it.
    #[cfg(target_os = "linux")]
    fn plant_managed_runtime(registry: &Path, name: &str, version: &str) {
        fs::write(
            registry.join(format!("{name}.json")),
            serde_json::to_vec(&json!({
                "runtime_key": name,
                "runtime_id": format!("therock-release:{name}"),
                "family": "gfx120X-all",
                "version": version,
                "installed_at_unix_ms": 20,
                "rocm_sdk": { "import_ok": true },
            }))
            .unwrap(),
        )
        .unwrap();
    }

    /// The backend is aligned to the runtime Lemonade runs with, or to none: with an
    /// adopted system SDK active, the newest managed install is not that runtime.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_alignment_target_is_the_active_managed_runtime_and_never_an_inactive_one() {
        let dir = scratch_dir("alignment-target");
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry).unwrap();
        fs::create_dir_all(&paths.config_dir).unwrap();
        plant_managed_runtime(&registry, "managed", "10.0.0");
        let system = dir.join("system-rocm");
        fs::create_dir_all(system.join("lib")).unwrap();
        fs::write(system.join("lib").join("libamdhip64.so.7"), b"hip").unwrap();
        fs::write(
            registry.join("system.json"),
            serde_json::to_vec(&json!({
                "runtime_key": "system",
                "format": "system",
                "read_only": true,
                "install_root": system,
                "system_sdk": {
                    "root": system,
                    "version": "7.2.0",
                    "bin_paths": [],
                    "library_paths": [system.join("lib")],
                    "gfx_targets": [],
                },
            }))
            .unwrap(),
        )
        .unwrap();

        for (active, expected) in [
            ("managed", Some("10.0.0")),
            ("system", None),
            ("uninstalled", None),
        ] {
            RocmCliConfig {
                active_runtime_key: Some(active.to_owned()),
                ..RocmCliConfig::default()
            }
            .save(&paths)
            .unwrap();
            assert_eq!(
                active_rocm_sdk_version_for_alignment(&paths)
                    .unwrap()
                    .as_deref(),
                expected,
                "{active}"
            );
        }
        // The system SDK is what Lemonade runs with there, so the `None` above is not
        // an SDK the registry reader rejected.
        let config = RocmCliConfig {
            active_runtime_key: Some("system".to_owned()),
            ..RocmCliConfig::default()
        };
        assert_eq!(
            active_runtime_environment(&paths, &config)
                .unwrap()
                .and_then(|env| env.rocm_root),
            Some(system)
        );
    }

    /// The e2e hook fails the install the way a real failed alignment does, also when
    /// the pin already names the active version, and leaves no trace for the
    /// scenarios that share the runtime tree.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_forced_failure_names_the_runtime_and_leaves_the_pins_and_no_record() {
        for pinned in ["10.1.0", "10.0.0"] {
            let (dir, pin_file) = runtime_dir_with_packaged_pin("forced-failure");
            write_backend_versions_fixture(&pin_file, pinned, "b11580");
            let before = fs::read(&pin_file).unwrap();
            let paths = AppPaths {
                config_dir: dir.join("config"),
                data_dir: dir.join("data"),
                cache_dir: dir.join("cache"),
            };
            let registry = paths.data_dir.join("runtimes").join("registry");
            fs::create_dir_all(&registry).unwrap();
            plant_managed_runtime(&registry, "managed", "10.0.0");
            let mut manifest = test_manifest(dir.to_path_buf());

            let error = fail_alignment_for_e2e(&paths, &mut manifest, Some("managed".to_owned()))
                .unwrap_err();

            assert_eq!(
                error.to_string(),
                no_backend_for_runtime(Some("managed"), "10.0.0")
            );
            assert_eq!(fs::read(&pin_file).unwrap(), before, "pinned {pinned}");
            assert_eq!(read_alignment_failure(&dir), StoredAlignmentFailure::Absent);
        }
    }

    /// Runs the pin-equals-target branch of
    /// `prepare_llamacpp_backend_for_active_rocm_impl` with scripted install and
    /// restore steps, returning the result and the `force_reinstall` flag of every
    /// install attempt in order.
    ///
    /// No scenario does the restore: it needs a runtime tree that already holds
    /// a stale pin and a live backend download that fails, and no scenario sets
    /// that up, so a green lane does not show that the restore works.
    fn prepare_with_equal_pin(
        mut installs: Vec<Result<()>>,
        restore: Result<bool>,
    ) -> (Result<Option<String>>, Vec<bool>, usize) {
        installs.reverse();
        let mut attempts = Vec::new();
        let mut restores = 0;
        let mut restore = Some(restore);
        let mut manifest = test_manifest(PathBuf::from("unused-runtime-dir"));
        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            false,
            false,
            || SystemTime::UNIX_EPOCH,
            |_| {},
            || Ok(Some("7.14.1".to_owned())),
            || Some(RUNTIME_KEY.to_owned()),
            |_path| Some("7.14.1".to_owned()),
            |_manifest| panic!("an equal pin never reaches the backend probe"),
            |_manifest, force_reinstall| {
                attempts.push(force_reinstall);
                installs.pop().expect("more install attempts than scripted")
            },
            |_manifest| {
                restores += 1;
                restore
                    .take()
                    .expect("restore ran more than once")
                    .map(|changed| {
                        changed.then(|| {
                            PinFileBackup::new(PathBuf::from("unused-pin-file-backup"), None)
                        })
                    })
            },
            |_manifest, _path, _target, _pinned, _disabled| {
                panic!("an equal pin never reaches align")
            },
        );
        (result, attempts, restores)
    }

    #[test]
    fn equal_pin_that_installs_never_touches_the_pin_file() {
        let (result, attempts, restores) =
            prepare_with_equal_pin(vec![Ok(())], Err(anyhow!("must not restore")));

        assert_eq!(result.unwrap(), None);
        assert_eq!(attempts, [false]);
        assert_eq!(restores, 0);
    }

    #[test]
    fn equal_pin_kept_from_an_earlier_alignment_is_restored_when_it_no_longer_installs() {
        // The CI failure this pins: a runner's shared Lemonade tree kept
        // `therock.version` = the active ROCm version plus a newer llama.cpp tag
        // from an alignment run days earlier. The ROCm tarball that pin names has
        // since been withdrawn, so every install failed outright -- and the pin
        // equals the target, so alignment, whose revert is the only other thing
        // that rewrites the pin, was never reached.
        let (result, attempts, restores) = prepare_with_equal_pin(
            vec![
                Err(anyhow!("HTTP error 403 for the pinned tarball")),
                Ok(()),
            ],
            Ok(true),
        );

        assert_eq!(result.unwrap(), None);
        assert_eq!(restores, 1);
        assert_eq!(
            attempts,
            [false, true],
            "the retry after restoring the pins must force a fresh install"
        );
    }

    #[test]
    fn a_stale_pin_is_not_recovered_with_packaged_pins_for_another_rocm_version() {
        // The kept pin names the active ROCm version and no longer installs, but what
        // Lemonade ships is for another version: installing that would download a
        // second ROCm runtime beside the active one.
        let (dir, pin_file) = runtime_dir_with_packaged_pin("restore-other-version");
        write_backend_versions_fixture(&pin_file, RECORD_TARGET, "b11783");
        let kept = fs::read(&pin_file).unwrap();
        let rocm = dir.join("bin").join("llamacpp").join("rocm-stable");
        fs::create_dir_all(&rocm).unwrap();
        fs::write(rocm.join("old-build"), b"old").unwrap();
        let mut attempts = Vec::new();
        let mut manifest = test_manifest(dir.to_path_buf());

        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            false,
            false,
            || SystemTime::UNIX_EPOCH,
            |message| panic!("no record is read for an equal pin: {message}"),
            || Ok(Some(RECORD_TARGET.to_owned())),
            || Some(RUNTIME_KEY.to_owned()),
            read_backend_versions_therock_version,
            |_manifest| panic!("an equal pin never reaches the backend probe"),
            |_manifest, force_reinstall| {
                attempts.push(force_reinstall);
                fs::write(rocm.join("partial-build"), b"half").unwrap();
                bail!("HTTP error 403 for the pinned tarball")
            },
            |_manifest| {
                let previous = fs::read(&pin_file).unwrap();
                write_backend_versions_fixture(&pin_file, RECORD_PIN, "b9752");
                Ok(Some(PinFileBackup::new(pin_file.clone(), Some(previous))))
            },
            |_manifest, _path, _target, _pinned, _disabled| {
                panic!("an equal pin never reaches align")
            },
        );

        let error = result.unwrap_err();
        assert_eq!(
            error.to_string(),
            no_backend_for_runtime(Some(RUNTIME_KEY), RECORD_TARGET)
        );
        assert!(format!("{error:#}").contains("HTTP error 403"), "{error:#}");
        assert_eq!(attempts, [false], "the packaged pins are never installed");
        assert_eq!(
            fs::read(&pin_file).unwrap(),
            kept,
            "the previous pins are back"
        );
        assert!(rocm.join("old-build").exists());
        assert!(
            !rocm.join("partial-build").exists(),
            "what the failed attempt left is removed"
        );
    }

    #[test]
    fn equal_pin_that_is_already_the_packaged_pin_reports_the_original_failure() {
        // Nothing to restore means a second attempt would fail identically.
        let (result, attempts, restores) = prepare_with_equal_pin(
            vec![Err(anyhow!("HTTP error 403 for the pinned tarball"))],
            Ok(false),
        );

        let error = result.unwrap_err();
        assert!(format!("{error:#}").contains("HTTP error 403"));
        assert_eq!(attempts, [false]);
        assert_eq!(restores, 1);
    }

    #[test]
    fn equal_pin_whose_restore_fails_reports_the_original_failure() {
        let (result, attempts, restores) = prepare_with_equal_pin(
            vec![Err(anyhow!("HTTP error 403 for the pinned tarball"))],
            Err(anyhow!("archive digest mismatch")),
        );

        let error = result.unwrap_err();
        assert!(format!("{error:#}").contains("HTTP error 403"));
        assert!(!format!("{error:#}").contains("digest mismatch"));
        assert_eq!(attempts, [false]);
        assert_eq!(restores, 1, "the restore must have been attempted");
    }

    /// Drives the restore flow against a real pin file: the restore step
    /// writes the packaged pins and hands back a backup of what it replaced.
    /// Returns the result, every message shown to the user, the `force`
    /// flag of each install attempt, and the pin file's final content.
    fn restore_flow_with_real_pin_file(
        installs: Vec<Result<()>>,
    ) -> (Result<Option<String>>, Vec<String>, Vec<bool>, String) {
        let dir = scratch_dir("restore-flow-real-pin-file");
        let pin_file = dir.join("backend_versions.json");
        fs::write(&pin_file, "KEPT").unwrap();
        let mut installs = installs;
        installs.reverse();
        let mut attempts = Vec::new();
        let mut warnings = Vec::new();
        let mut manifest = test_manifest(dir.to_path_buf());
        let result = install_pinned_backend_or_restore_packaged_pins(
            &mut manifest,
            &mut |_manifest, force| {
                attempts.push(force);
                installs.pop().expect("more install attempts than scripted")
            },
            |_manifest| {
                let previous = fs::read(&pin_file).unwrap();
                fs::write(&pin_file, "PACKAGED").unwrap();
                Ok(Some(PinFileBackup::new(pin_file.clone(), Some(previous))))
            },
            || None,
            &mut |message| warnings.push(message),
        );
        let content = fs::read_to_string(&pin_file).unwrap();
        fs::remove_dir_all(&dir).ok();
        (result, warnings, attempts, content)
    }

    #[test]
    fn the_restored_message_is_true_of_the_pin_file_when_the_retry_succeeds() {
        let (result, warnings, attempts, content) = restore_flow_with_real_pin_file(vec![
            Err(anyhow!("HTTP error 403 for the pinned tarball")),
            Ok(()),
        ]);

        assert_eq!(result.unwrap(), None);
        assert_eq!(attempts, [false, true]);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].contains("restored the pins Lemonade ships")
                && warnings[0].contains("HTTP error 403"),
            "{warnings:?}"
        );
        assert_eq!(content, "PACKAGED", "the message says restored, so it is");
    }

    #[test]
    fn a_failed_retry_puts_the_previous_pin_file_back_and_says_so() {
        // The first failure may have been transient, so a pin that was fine must
        // not stay discarded by a retry that failed for another reason.
        let (result, warnings, attempts, content) = restore_flow_with_real_pin_file(vec![
            Err(anyhow!("connection reset")),
            Err(anyhow!("HTTP 404 for the packaged tarball")),
        ]);

        let error = format!("{:#}", result.unwrap_err());
        assert!(
            error.contains("HTTP 404 for the packaged tarball"),
            "{error}"
        );
        assert!(
            !error.contains("connection reset"),
            "the retry's error is reported; the first was printed in the warning: {error}"
        );
        assert_eq!(attempts, [false, true]);
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings[0].contains("connection reset"), "{warnings:?}");
        assert!(warnings[1].contains("put the previous"), "{warnings:?}");
        assert_eq!(content, "KEPT", "the message says put back, so it is");
    }

    #[test]
    fn a_failure_after_complete_is_not_repeated_by_the_pin_restore() {
        let flow = restore_flow(
            vec![Err(crate::backend_install::NotRetried::new(
                "disk full",
                crate::backend_install::NOT_RETRIED_AFTER_COMPLETE,
            )
            .into())],
            restore_writing_packaged,
        );

        assert!(flow.result.is_err());
        assert_eq!(
            flow.attempts,
            [false],
            "one install request, and no forced second one"
        );
        assert!(flow.warnings.is_empty(), "{:?}", flow.warnings);
        assert_eq!(
            flow.pin_file, "KEPT",
            "the restore is skipped, so the pins stay as they were"
        );
        fs::remove_dir_all(&flow.dir).ok();
    }

    #[test]
    fn a_lost_install_stream_is_followed_by_the_pin_restore_and_a_forced_install() {
        // The install ran in a `lemond` that was stopped before the error got here,
        // so the forced install cannot overlap it.
        let flow = restore_flow(
            vec![
                Err(crate::backend_install::NotRetried::new(
                    "stream lost",
                    crate::backend_install::NOT_RETRIED_STREAM_LOST,
                )
                .into()),
                Ok(()),
            ],
            restore_writing_packaged,
        );

        assert!(flow.result.is_ok(), "{:?}", flow.result);
        assert_eq!(flow.attempts, [false, true]);
        fs::remove_dir_all(&flow.dir).ok();
    }

    /// What `restore_flow` observed.
    struct RestoreFlow {
        result: Result<Option<String>>,
        warnings: Vec<String>,
        attempts: Vec<bool>,
        pin_file: String,
        /// During the forced retry, the existing ROCm backend directory was
        /// moved aside and nothing stood in its place yet.
        aside_during_retry: bool,
        dir: TestRoot,
    }

    /// Drives `install_pinned_backend_or_restore_packaged_pins` against a real
    /// pin file (holding `KEPT`) and a real ROCm backend directory
    /// (`bin/llamacpp/rocm-stable/old-build`). The restore step is supplied by
    /// the test; a forced retry that succeeds installs `rocm-stable/new-build`,
    /// and one that fails leaves a stray `rocm-nightly/stray`, the way a failed
    /// install can land its output under a different ROCm-family name.
    fn restore_flow(
        installs: Vec<Result<()>>,
        restore: impl FnOnce(&Path, &Path) -> Result<Option<PinFileBackup>>,
    ) -> RestoreFlow {
        restore_flow_with_partial(false, installs, restore)
    }

    /// [`restore_flow`], where the first attempt can also leave a half-installed
    /// build behind: `rocm-stable/partial-build` next to the existing build and a
    /// whole `rocm/partial` directory, before it fails.
    fn restore_flow_with_partial(
        first_attempt_leaves_partial: bool,
        installs: Vec<Result<()>>,
        restore: impl FnOnce(&Path, &Path) -> Result<Option<PinFileBackup>>,
    ) -> RestoreFlow {
        let dir = scratch_dir("restore-flow");
        let pin_file = dir.join("backend_versions.json");
        fs::write(&pin_file, "KEPT").unwrap();
        let llamacpp = dir.join("bin").join("llamacpp");
        fs::create_dir_all(llamacpp.join("rocm-stable")).unwrap();
        fs::write(llamacpp.join("rocm-stable").join("old-build"), "old").unwrap();
        let mut installs = installs;
        installs.reverse();
        let mut attempts = Vec::new();
        let mut warnings = Vec::new();
        let mut aside_during_retry = false;
        let mut restore = Some(restore);
        let mut manifest = test_manifest(dir.to_path_buf());
        let result = install_pinned_backend_or_restore_packaged_pins(
            &mut manifest,
            &mut |_manifest, force| {
                attempts.push(force);
                let outcome = installs.pop().expect("more install attempts than scripted");
                if !force && first_attempt_leaves_partial {
                    fs::create_dir_all(llamacpp.join("rocm-stable").join("partial-build")).unwrap();
                    fs::write(
                        llamacpp
                            .join("rocm-stable")
                            .join("partial-build")
                            .join("half"),
                        "half",
                    )
                    .unwrap();
                    fs::create_dir_all(llamacpp.join("rocm")).unwrap();
                    fs::write(llamacpp.join("rocm").join("partial"), "half").unwrap();
                }
                if force {
                    aside_during_retry = !llamacpp.join("rocm-stable").exists()
                        && llamacpp.join("rocm-stable.pre-alignment").exists();
                    if outcome.is_ok() {
                        fs::create_dir_all(llamacpp.join("rocm-stable")).unwrap();
                        fs::write(llamacpp.join("rocm-stable").join("new-build"), "new").unwrap();
                    } else {
                        fs::create_dir_all(llamacpp.join("rocm-nightly")).unwrap();
                        fs::write(llamacpp.join("rocm-nightly").join("stray"), "stray").unwrap();
                    }
                }
                outcome
            },
            |_manifest| restore.take().expect("restore ran once")(&pin_file, &dir),
            || None,
            &mut |message| warnings.push(message),
        );
        let pin_file_content = fs::read_to_string(&pin_file).unwrap();
        RestoreFlow {
            result,
            warnings,
            attempts,
            pin_file: pin_file_content,
            aside_during_retry,
            dir,
        }
    }

    /// A restore step that behaves like the real one: writes the packaged
    /// pins and hands back a backup of what it replaced.
    fn restore_writing_packaged(pin_file: &Path, _dir: &Path) -> Result<Option<PinFileBackup>> {
        let previous = fs::read(pin_file).unwrap();
        fs::write(pin_file, "PACKAGED").unwrap();
        Ok(Some(PinFileBackup::new(
            pin_file.to_path_buf(),
            Some(previous),
        )))
    }

    #[test]
    fn a_failed_restore_says_so_reports_the_original_error_and_changes_nothing() {
        let flow = restore_flow(
            vec![Err(anyhow!("HTTP error 403 for the pinned tarball"))],
            |_pin_file, _dir| Err(anyhow!("archive digest mismatch")),
        );

        let error = format!("{:#}", flow.result.unwrap_err());
        assert!(error.contains("HTTP error 403"), "{error}");
        assert!(!error.contains("digest mismatch"), "{error}");
        assert_eq!(flow.warnings.len(), 1, "{:?}", flow.warnings);
        assert!(
            flow.warnings[0].contains("could not restore the pins Lemonade ships")
                && flow.warnings[0].contains("archive digest mismatch"),
            "{:?}",
            flow.warnings
        );
        assert_eq!(flow.attempts, [false], "no retry after a failed restore");
        // The message claims nothing was restored: the pin file and the backend
        // directory are as they were.
        assert_eq!(flow.pin_file, "KEPT");
        assert!(flow.dir.join("bin/llamacpp/rocm-stable/old-build").exists());
        fs::remove_dir_all(&flow.dir).ok();
    }

    #[test]
    fn a_failed_put_back_says_so_and_leaves_the_restored_pins_in_place() {
        // The backup points at a directory that does not exist, so writing the
        // previous bytes back fails.
        let flow = restore_flow(
            vec![
                Err(anyhow!("connection reset")),
                Err(anyhow!("HTTP 404 for the packaged tarball")),
            ],
            |pin_file, dir| {
                let previous = fs::read(pin_file).unwrap();
                fs::write(pin_file, "PACKAGED").unwrap();
                Ok(Some(PinFileBackup::new(
                    dir.join("no-such-dir").join("backend_versions.json"),
                    Some(previous),
                )))
            },
        );

        assert!(
            format!("{:#}", flow.result.unwrap_err()).contains("HTTP 404"),
            "the retry's error is the one reported"
        );
        assert_eq!(flow.warnings.len(), 2, "{:?}", flow.warnings);
        assert!(
            flow.warnings[1].contains("could not be put back"),
            "{:?}",
            flow.warnings
        );
        // The message says the previous file could not be put back, and it was
        // not: the restored pins are still what is on disk.
        assert_eq!(flow.pin_file, "PACKAGED");
        fs::remove_dir_all(&flow.dir).ok();
    }

    #[test]
    fn the_retry_sets_the_backend_directories_aside_and_a_success_discards_them() {
        let flow = restore_flow(
            vec![Err(anyhow!("HTTP error 403")), Ok(())],
            restore_writing_packaged,
        );

        assert!(flow.result.is_ok());
        assert_eq!(flow.attempts, [false, true]);
        assert!(
            flow.aside_during_retry,
            "the existing ROCm backend must be moved aside before the forced reinstall"
        );
        let llamacpp = flow.dir.join("bin").join("llamacpp");
        assert!(llamacpp.join("rocm-stable").join("new-build").exists());
        assert!(
            !llamacpp.join("rocm-stable").join("old-build").exists(),
            "two builds must not be left side by side"
        );
        assert!(!llamacpp.join("rocm-stable.pre-alignment").exists());
        fs::remove_dir_all(&flow.dir).ok();
    }

    #[test]
    fn a_failed_retry_puts_the_backend_directories_back() {
        let flow = restore_flow(
            vec![
                Err(anyhow!("connection reset")),
                Err(anyhow!("HTTP 404 for the packaged tarball")),
            ],
            restore_writing_packaged,
        );

        assert!(flow.result.is_err());
        assert!(flow.aside_during_retry);
        let llamacpp = flow.dir.join("bin").join("llamacpp");
        assert!(
            llamacpp.join("rocm-stable").join("old-build").exists(),
            "a failed retry must not leave the host without its ROCm backend"
        );
        assert!(
            !llamacpp.join("rocm-nightly").exists(),
            "a stray directory from the failed install must not shadow the restored build"
        );
        assert!(!llamacpp.join("rocm-stable.pre-alignment").exists());
        assert_eq!(flow.pin_file, "KEPT", "the previous pins are back too");
        fs::remove_dir_all(&flow.dir).ok();
    }

    #[test]
    fn a_failed_retry_does_not_put_back_what_the_first_attempt_left_half_installed() {
        let flow = restore_flow_with_partial(
            true,
            vec![
                Err(anyhow!("connection reset")),
                Err(anyhow!("HTTP 404 for the packaged tarball")),
            ],
            restore_writing_packaged,
        );

        assert!(flow.result.is_err());
        let llamacpp = flow.dir.join("bin").join("llamacpp");
        assert!(
            llamacpp.join("rocm-stable").join("old-build").exists(),
            "the build that was there before the first attempt is back"
        );
        assert!(
            !llamacpp.join("rocm-stable").join("partial-build").exists(),
            "a partial build from the first attempt must not be put back"
        );
        assert!(
            !llamacpp.join("rocm").exists() && !llamacpp.join("rocm-nightly").exists(),
            "neither a directory the first attempt created nor the retry's stray may stay"
        );
        assert!(!llamacpp.join("rocm-stable.pre-alignment").exists());
        assert_eq!(flow.pin_file, "KEPT");
        fs::remove_dir_all(&flow.dir).ok();
    }

    fn runtime_pinning(version: &str, backend: &str) -> (TestRoot, LemonadeInstallManifest) {
        let dir = scratch_dir("backend-rocm-version");
        fs::create_dir_all(dir.join("resources")).unwrap();
        fs::write(
            dir.join("resources/backend_versions.json"),
            format!(r#"{{"therock":{{"version":"{version}"}}}}"#),
        )
        .unwrap();
        let mut manifest = test_manifest(dir.to_path_buf());
        manifest.backend_name = backend.to_owned();
        (dir, manifest)
    }

    #[test]
    fn the_backend_rocm_version_is_the_pin_in_effect_for_the_rocm_backend() {
        // Without an alignment the pin is Lemonade's own, not the active runtime's,
        // which is the case `rocm serve` has to name.
        let (_dir, manifest) = runtime_pinning("7.13.0", ROCM_BACKEND_NAME);
        assert_eq!(
            backend_rocm_version(&manifest, ROCM_BACKEND_NAME).as_deref(),
            Some("7.13.0")
        );
    }

    #[test]
    fn the_rocm_build_channels_have_the_rocm_version_too() {
        // The direct route passes the name of the directory it found the server in,
        // which is a build channel in practice, so `rocm` alone would leave the
        // default Linux route without a version.
        let (_dir, manifest) = runtime_pinning("7.13.0", ROCM_BACKEND_NAME);
        for channel in ["rocm-stable", "rocm-nightly"] {
            assert_eq!(
                backend_rocm_version(&manifest, channel).as_deref(),
                Some("7.13.0"),
                "{channel}"
            );
        }
    }

    #[test]
    fn a_backend_that_is_not_the_rocm_one_has_no_rocm_version() {
        // The backend that serves decides, not the one the install recorded: Lemonade
        // can serve on Vulkan from a runtime whose manifest names ROCm.
        let (_dir, manifest) = runtime_pinning("7.13.0", ROCM_BACKEND_NAME);
        assert_eq!(backend_rocm_version(&manifest, "vulkan"), None);
    }

    #[test]
    fn an_unreadable_pin_file_reports_no_version_rather_than_a_guess() {
        let (dir, manifest) = runtime_pinning("7.13.0", ROCM_BACKEND_NAME);
        fs::write(dir.join("resources/backend_versions.json"), "not json").unwrap();
        assert_eq!(backend_rocm_version(&manifest, ROCM_BACKEND_NAME), None);
        fs::remove_file(dir.join("resources/backend_versions.json")).unwrap();
        assert_eq!(backend_rocm_version(&manifest, ROCM_BACKEND_NAME), None);
    }

    /// The error an install gives after its one retry also failed, as the real
    /// install path builds it.
    fn exhausted_install(reason: &str) -> Result<()> {
        Err(anyhow!("{reason}")
            .context("Lemonade backend install of llamacpp:rocm failed")
            .context(crate::llamacpp_backend::BACKEND_INSTALL_RETRY_FAILED))
    }

    #[test]
    fn a_failed_attempt_names_what_failed_and_gives_no_advice_the_cli_is_already_following() {
        let reason = "Download failed after 6 attempts. Last error: HTTP error 404";
        let attempt = |has_usable_binary| {
            alignment_attempt_failure(
                "its pinned llama.cpp build",
                "10.1.0",
                &exhausted_install(reason),
                has_usable_binary,
            )
        };
        assert_eq!(
            attempt(false),
            format!(
                "could not install its pinned llama.cpp build for ROCm 10.1.0: Lemonade backend \
                 install of llamacpp:rocm failed: {reason}"
            )
        );
        assert_eq!(
            attempt(true),
            format!(
                "aligning its pinned llama.cpp build to ROCm 10.1.0 did not complete (Lemonade \
                 backend install of llamacpp:rocm failed: {reason}); a backend binary is present \
                 and its libraries resolve, but nothing in this attempt verified that it serves, \
                 so it is not trusted."
            )
        );
        for message in [attempt(false), attempt(true)] {
            assert!(
                !message.contains("--reinstall") && !message.contains("retry `rocm serve`"),
                "the CLI goes on by itself, so the message must not tell the user to retry: {message}"
            );
        }
    }

    #[test]
    fn a_failed_attempt_is_printed_with_its_reason_and_no_retry_advice() {
        // The text is asserted where the attempt prints it, with the state the attempt
        // leaves: `try_llamacpp_backend_alignment` is the only production caller of
        // `alignment_attempt_failure`, so a print that bypassed the helper (and its
        // `--reinstall` filtering) would pass the tests of the helper alone.
        let dir = scratch_dir("attempt-failure-printed");
        let mut manifest = test_manifest(dir.to_path_buf());
        let reason = "Download failed after 6 attempts. Last error: HTTP error 404";
        let mut warnings = Vec::new();

        let aligned = try_llamacpp_backend_alignment(
            &mut manifest,
            "10.1.0",
            true,
            "its pinned llama.cpp build",
            |_manifest, force| {
                assert!(force, "an alignment attempt forces a reinstall");
                exhausted_install(reason)
            },
            &mut |message| warnings.push(message),
        );

        assert!(!aligned);
        assert_eq!(
            warnings,
            [format!(
                "could not install its pinned llama.cpp build for ROCm 10.1.0: Lemonade backend \
                 install of llamacpp:rocm failed: {reason}"
            )]
        );
        assert!(
            warnings
                .iter()
                .all(|w| !w.contains("--reinstall") && !w.contains("failed again")),
            "{warnings:?}"
        );
    }

    #[test]
    fn a_failure_to_reach_lemonade_keeps_the_address_that_was_tried() {
        // The root cause alone would read "connection refused" and lose the address.
        let error = Err(anyhow::Error::new(std::io::Error::from(
            std::io::ErrorKind::ConnectionRefused,
        ))
        .context("could not reach Lemonade at http://127.0.0.1:8000/api/v1/install")
        .context(crate::llamacpp_backend::BACKEND_INSTALL_RETRY_FAILED));
        let message =
            alignment_attempt_failure("the latest llama.cpp build", "10.1.0", &error, false);
        assert!(
            message.contains("could not reach Lemonade at http://127.0.0.1:8000/api/v1/install: "),
            "{message}"
        );
        assert!(!message.contains("--reinstall"), "{message}");
    }

    #[test]
    fn an_installed_backend_that_does_not_resolve_says_so_without_a_reason() {
        assert_eq!(
            alignment_attempt_failure("the latest llama.cpp build", "10.1.0", &Ok(()), false),
            "the latest llama.cpp build installed for ROCm 10.1.0, but its GPU backend does not \
             resolve against rocm-cli's active ROCm SDK; not using it."
        );
    }

    #[test]
    fn the_revert_names_the_rocm_version_whose_backend_was_not_installed() {
        // Pins the wording. That the pin is back and nothing was installed is asserted
        // with this line in `a_failed_alignment_is_not_repeated_by_the_next_install_within_a_day`.
        assert_eq!(
            alignment_reverted("10.1.0", "7.13.0"),
            "could not align Lemonade's ROCm backend to 10.1.0; the pin is back on ROCm 7.13.0, \
             and the backend for that version was not installed."
        );
    }

    #[test]
    fn the_restored_warning_names_the_root_cause_not_the_reinstall_advice() {
        // The install path wraps its error in advice to run `--reinstall`; the
        // warning says the CLI is already doing the equivalent, so it must not
        // repeat that advice.
        let first = anyhow!("HTTP error 403 for the pinned tarball")
            .context(crate::llamacpp_backend::BACKEND_INSTALL_RETRY_FAILED);
        let flow = restore_flow(vec![Err(first), Ok(())], restore_writing_packaged);

        assert!(flow.result.is_ok());
        assert_eq!(flow.warnings.len(), 1, "{:?}", flow.warnings);
        assert!(
            flow.warnings[0].contains("HTTP error 403"),
            "{:?}",
            flow.warnings
        );
        assert!(
            !flow.warnings[0].contains("--reinstall"),
            "{:?}",
            flow.warnings
        );
        fs::remove_dir_all(&flow.dir).ok();
    }

    #[test]
    fn equal_pin_still_failing_after_the_restore_reports_the_retry_failure() {
        let (result, attempts, _restores) = prepare_with_equal_pin(
            vec![
                Err(anyhow!("first failure")),
                Err(anyhow!("failure against the packaged pins")),
            ],
            Ok(true),
        );

        assert!(format!("{:#}", result.unwrap_err()).contains("packaged pins"));
        assert_eq!(attempts, [false, true]);
    }

    #[test]
    fn align_tier1_success_keeps_target_version_pinned() {
        let dir = scratch_dir("align-tier1-success");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            false,
            |_manifest, _target, force_reinstall, _label| {
                // A stale backend installed against the OLD pin must not be able to
                // fake success just because it happens to still resolve -- Tier 1
                // must force a real reinstall attempt every time.
                assert!(force_reinstall, "tier 1 must force a reinstall");
                true
            },
            |_manifest, _force_reinstall| panic!("tier 1 succeeded; no fallback install"),
            |target, pinned| {
                // The listing is read before any download, to tell Tier 1 whether
                // the pinned build can 404; here it ships the archive, so Tier 1 runs.
                assert_eq!((target, pinned), ("7.14.0", Some("b11580")));
                listed_builds(Ok("b12003"), Some(true))
            },
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert_eq!(result.unwrap(), Some("7.14.0".to_owned()));
        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("7.14.0".to_owned())
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// What the injected release lookup returns: the newest build shipping the
    /// archive (or the reason none does) and whether the pinned build ships it.
    fn listed_builds(
        newest_with_asset: std::result::Result<&str, &str>,
        pinned_build_ships_asset: Option<bool>,
    ) -> Result<LlamacppBuilds> {
        Ok(LlamacppBuilds {
            newest_with_asset: newest_with_asset
                .map(str::to_owned)
                .map_err(|reason| anyhow!("{reason}")),
            pinned_build_ships_asset,
        })
    }

    /// One `GET /repos/lemonade-sdk/llama.cpp/releases` entry, trimmed to the
    /// fields Tier 2 reads.
    fn llamacpp_release(tag: &str, published_at: &str, assets: &[&str]) -> Value {
        json!({
            "tag_name": tag,
            "draft": false,
            "prerelease": false,
            "published_at": published_at,
            "assets": assets
                .iter()
                .map(|name| json!({ "name": name, "state": "uploaded" }))
                .collect::<Vec<_>>(),
        })
    }

    /// Synthetic, modelled on the real listing in early November 2026, where
    /// b12062 carries only qualification reports and b11997 no ROCm 7.14
    /// archive. The real b12003 ships both platforms; here it ships Linux
    /// archives only, so Linux and Windows pick different builds.
    fn llamacpp_releases_fixture() -> Value {
        json!([
            llamacpp_release(
                "b12062",
                "2026-11-03T03:41:03Z",
                &[
                    "qualification-llama-b12062-bin-ubuntu-rocm-10.1-x64.json",
                    "qualification-llama-b12062-bin-ubuntu-rocm-7.14-x64.json",
                ],
            ),
            llamacpp_release(
                "b12003",
                "2026-10-30T03:47:50Z",
                &[
                    "llama-b12003-bin-ubuntu-rocm-10.1-x64.tar.gz",
                    "llama-b12003-bin-ubuntu-rocm-7.14-x64.tar.gz",
                ],
            ),
            llamacpp_release(
                "b11997",
                "2026-10-29T16:11:35Z",
                &[
                    "llama-b11997-bin-ubuntu-rocm-10.1-x64.tar.gz",
                    "llama-b11997-bin-win-rocm-10.1-x64.zip",
                    "qualification-llama-b11997-bin-ubuntu-rocm-7.14-x64.json",
                ],
            ),
            llamacpp_release(
                "b11972",
                "2026-10-29T00:43:52Z",
                &[
                    "llama-b11972-bin-ubuntu-rocm-10.1-x64.tar.gz",
                    "llama-b11972-bin-ubuntu-rocm-7.14-x64.tar.gz",
                    "llama-b11972-bin-win-rocm-10.1-x64.zip",
                    "llama-b11972-bin-win-rocm-7.14-x64.zip",
                ],
            ),
        ])
    }

    #[test]
    fn llamacpp_asset_name_matches_what_lemonade_downloads() {
        assert_eq!(
            llamacpp_rocm_stable_asset_name("b11580", "10.1.0", false),
            "llama-b11580-bin-ubuntu-rocm-10.1-x64.tar.gz"
        );
        assert_eq!(
            llamacpp_rocm_stable_asset_name("b11580", "7.14.0", true),
            "llama-b11580-bin-win-rocm-7.14-x64.zip"
        );
    }

    #[test]
    fn tier2_skips_a_newer_release_that_does_not_ship_the_archive() {
        let releases = llamacpp_releases_fixture();
        assert_eq!(
            newest_llamacpp_tag_with_asset(&releases, "10.1.0", false).as_deref(),
            Some("b12003"),
            "the newest release ships only qualification reports"
        );
        assert_eq!(
            newest_llamacpp_tag_with_asset(&releases, "10.1.0", true).as_deref(),
            Some("b11997"),
            "b12003 ships no Windows archive"
        );
        assert_eq!(
            newest_llamacpp_tag_with_asset(&releases, "7.14.0", false).as_deref(),
            Some("b12003")
        );
        assert_eq!(
            newest_llamacpp_tag_with_asset(&releases, "7.14.0", true).as_deref(),
            Some("b11972"),
            "b12003 ships no Windows archive and b11997 no ROCm 7.14 archive"
        );
        assert_eq!(
            newest_llamacpp_tag_with_asset(&releases, "7.13.0", false),
            None,
            "no release ships ROCm 7.13"
        );
    }

    #[test]
    fn tier2_picks_by_publication_date_and_skips_unfinished_releases() {
        let mut draft = llamacpp_release(
            "b12100",
            "2026-11-04T00:00:00Z",
            &["llama-b12100-bin-ubuntu-rocm-10.1-x64.tar.gz"],
        );
        draft["draft"] = json!(true);
        let mut prerelease = llamacpp_release(
            "b12101",
            "2026-11-04T01:00:00Z",
            &["llama-b12101-bin-ubuntu-rocm-10.1-x64.tar.gz"],
        );
        prerelease["prerelease"] = json!(true);
        let mut uploading = llamacpp_release(
            "b12102",
            "2026-11-04T02:00:00Z",
            &["llama-b12102-bin-ubuntu-rocm-10.1-x64.tar.gz"],
        );
        uploading["assets"][0]["state"] = json!("open");
        // An asset whose upload state is not reported is not known to be complete.
        let mut stateless = llamacpp_release(
            "b12103",
            "2026-11-04T03:00:00Z",
            &["llama-b12103-bin-ubuntu-rocm-10.1-x64.tar.gz"],
        );
        stateless["assets"][0]
            .as_object_mut()
            .expect("asset object")
            .remove("state");
        // Listed out of date order: the listing's order is not trusted.
        let releases = json!([
            llamacpp_release(
                "b11900",
                "2026-10-26T14:08:13Z",
                &["llama-b11900-bin-ubuntu-rocm-10.1-x64.tar.gz"],
            ),
            draft,
            prerelease,
            uploading,
            stateless,
            llamacpp_release(
                "b11945",
                "2026-10-28T00:47:33Z",
                &["llama-b11945-bin-ubuntu-rocm-10.1-x64.tar.gz"],
            ),
        ]);
        assert_eq!(
            newest_llamacpp_tag_with_asset(&releases, "10.1.0", false).as_deref(),
            Some("b11945")
        );
        assert_eq!(
            newest_llamacpp_tag_with_asset(&json!({}), "10.1.0", false),
            None
        );
    }

    #[test]
    fn tier2_lookup_asks_for_this_hosts_archive() {
        // The newer build ships only the other platform's archive, so only a
        // lookup that names this host's platform settles on the older one.
        let (this_host, other_host) = if cfg!(windows) {
            (
                "llama-b11945-bin-win-rocm-10.1-x64.zip",
                "llama-b11960-bin-ubuntu-rocm-10.1-x64.tar.gz",
            )
        } else {
            (
                "llama-b11945-bin-ubuntu-rocm-10.1-x64.tar.gz",
                "llama-b11960-bin-win-rocm-10.1-x64.zip",
            )
        };
        let releases = json!([
            llamacpp_release("b11960", "2026-10-28T12:41:07Z", &[other_host]),
            llamacpp_release("b11945", "2026-10-28T00:47:33Z", &[this_host]),
        ]);
        let mut requested = String::new();
        let builds = llamacpp_builds_via("10.1.0", Some("b11960"), |url| {
            requested = url.to_owned();
            Ok(Some(releases.clone()))
        })
        .unwrap();
        assert_eq!(builds.newest_with_asset.unwrap(), "b11945");
        assert_eq!(
            builds.pinned_build_ships_asset,
            Some(false),
            "the pinned build is listed, and ships only the other platform's archive"
        );
        assert_eq!(
            requested,
            "https://api.github.com/repos/lemonade-sdk/llama.cpp/releases?per_page=30"
        );

        let missing = llamacpp_builds_via("7.13.0", Some("b11945"), |_| {
            Ok(Some(json!([llamacpp_release(
                "b11945",
                "2026-10-28T00:47:33Z",
                &[this_host]
            )])))
        })
        .unwrap();
        let reason = missing.newest_with_asset.unwrap_err();
        assert!(format!("{reason:#}").contains("rocm-7.13"), "{reason:#}");
        assert_eq!(missing.pinned_build_ships_asset, Some(false));
        let failed = llamacpp_builds_via("10.1.0", None, |_| Err(anyhow!("offline")))
            .map(|_| ())
            .unwrap_err();
        assert!(format!("{failed:#}").contains("offline"), "{failed:#}");
    }

    #[test]
    fn a_pinned_build_older_than_the_listing_is_looked_up_by_tag() {
        // Issue 1158: the embeddable's pin (b11580) was days older than the 30 newest
        // releases, so the listing alone could never say its archive was missing and
        // Tier 1 still downloaded it. Such a build is asked about by tag.
        let this_host_asset =
            llamacpp_rocm_stable_asset_name("b11580", "10.2.0", runtime_is_windows());
        let listing = json!([llamacpp_release(
            "b12120",
            "2026-11-05T04:35:00Z",
            &["llama-b12120-bin-ubuntu-rocm-10.1-x64.tar.gz"]
        )]);
        let lookup = |tag: &str, by_tag: Result<Option<Value>>| {
            let mut requested = Vec::new();
            let mut by_tag = Some(by_tag);
            let builds = llamacpp_builds_via("10.2.0", Some(tag), |url| {
                requested.push(url.to_owned());
                if url.contains("/releases/tags/") {
                    by_tag.take().expect("the tag is asked about once")
                } else {
                    Ok(Some(listing.clone()))
                }
            })
            .unwrap();
            (builds.pinned_build_ships_asset, requested)
        };

        let (ships, requested) = lookup(
            "b11580",
            Ok(Some(llamacpp_release(
                "b11580",
                "2026-10-01T00:00:00Z",
                &[&this_host_asset],
            ))),
        );
        assert_eq!(ships, Some(true));
        assert_eq!(
            requested[1],
            "https://api.github.com/repos/lemonade-sdk/llama.cpp/releases/tags/b11580"
        );
        let (ships, _) = lookup(
            "b11580",
            Ok(Some(llamacpp_release(
                "b11580",
                "2026-10-01T00:00:00Z",
                &["llama-b11580-bin-ubuntu-rocm-10.1-x64.tar.gz"],
            ))),
        );
        assert_eq!(
            ships,
            Some(false),
            "the release exists without the 10.2 archive"
        );
        let (ships, _) = lookup("b11580", Ok(None));
        assert_eq!(
            ships,
            Some(false),
            "no release by that tag: a download 404s"
        );
        let (ships, _) = lookup("b11580", Err(anyhow!("rate limited")));
        assert_eq!(ships, None, "a failed lookup cannot vouch either way");

        // A build the listing already shows is not asked about again, and a tag that
        // is not plain is never put in a URL.
        let (ships, requested) = lookup("b12120", Err(anyhow!("must not be asked")));
        assert_eq!(ships, Some(false));
        assert_eq!(requested.len(), 1);
        let (ships, requested) = lookup("b1/../x", Err(anyhow!("must not be asked")));
        assert_eq!(ships, None);
        assert_eq!(requested.len(), 1);
    }

    #[test]
    fn align_falls_through_to_tier2_and_succeeds() {
        let dir = scratch_dir("align-tier2-success");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());
        let mut align_calls = 0;

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            false,
            |_manifest, _target, force_reinstall, _label| {
                // Both tiers force a reinstall now, so the mock can no longer use
                // force_reinstall itself to distinguish tier 1 from tier 2 -- use
                // call order instead. Tier 1 fails; Tier 2 succeeds.
                assert!(
                    force_reinstall,
                    "every alignment attempt forces a reinstall"
                );
                align_calls += 1;
                align_calls > 1
            },
            |_manifest, _force_reinstall| panic!("tier 2 succeeded; no fallback install"),
            |target, _pinned| {
                assert_eq!(
                    target, "7.14.0",
                    "tier 2 looks for a build that ships the active ROCm version's archive"
                );
                listed_builds(Ok("b12003"), Some(true))
            },
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert_eq!(result.unwrap(), Some("7.14.0".to_owned()));
        assert_eq!(align_calls, 2, "both tiers were attempted");
        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("7.14.0".to_owned())
        );
        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            Some("b12003".to_owned()),
            "tier 2 pins the newer llama.cpp tag"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn align_reverts_the_llamacpp_tag_when_tier2_pinned_a_newer_one_and_still_fails() {
        // Regression test: the tag restore used to be silently skipped whenever
        // deleted, and nothing caught it -- both tiers must fail here so the
        // revert path actually runs, and the tag must come back to its original
        // value rather than staying on Tier 2's newer pin.
        let dir = scratch_dir("align-revert-restores-tag");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            false,
            |_manifest, _target, _force_reinstall, _label| false,
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_target, _pinned| listed_builds(Ok("b12003"), Some(true)),
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains(REINSTALL_LEMONADE_COMMAND)
        );
        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("10.1.0".to_owned())
        );
        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            Some("b11580".to_owned()),
            "the llama.cpp tag must be restored to its original value, not left on Tier 2's pin"
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// Why a failed alignment must never reach the install of the pinned backend.
    const NO_PINNED_INSTALL: &str =
        "a failed alignment must not install the backend pinned for another ROCm version";

    #[test]
    fn align_removes_the_llamacpp_tag_on_revert_when_none_was_pinned_before() {
        // The resource file may have no `llamacpp.rocm-stable` key at all (an
        // embeddable that never shipped a pin). Tier 2 still writes one; reverting
        // must remove it again rather than leaving it in place with no original
        // value to restore it to.
        let dir = scratch_dir("align-revert-removes-tag");
        let path = dir.join("backend_versions.json");
        fs::write(
            &path,
            serde_json::to_vec_pretty(&json!({
                "llamacpp": {},
                "therock": { "version": "10.1.0" },
            }))
            .unwrap(),
        )
        .unwrap();
        let mut manifest = test_manifest(dir.to_path_buf());

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            false,
            |_manifest, _target, _force_reinstall, _label| false,
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_target, _pinned| listed_builds(Ok("b12003"), Some(true)),
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert!(result.is_err());
        assert_eq!(
            read_backend_versions_therock_version(&path).as_deref(),
            Some("10.1.0")
        );
        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            None,
            "no tag was pinned before Tier 2; reverting must remove it, not invent a value"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn align_skips_tier2_reinstall_when_the_pinned_tag_is_the_one_found() {
        let dir = scratch_dir("align-tier2-tag-unchanged");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());
        let mut align_calls = 0;

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            false,
            |_manifest, _target, _force_reinstall, _label| {
                align_calls += 1;
                false
            },
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            // The pinned tag is the build Tier 2 found, which Tier 1 already tried:
            // Tier 2's own reinstall must not be attempted.
            |_target, _pinned| listed_builds(Ok("b11580"), Some(true)),
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert!(result.is_err());
        assert_eq!(align_calls, 1, "only tier 1 was attempted");
        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("10.1.0".to_owned()),
            "reverted to the original pinned version"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn align_downloads_nothing_when_the_listing_shows_no_build_ships_the_archive() {
        // The bug this guards (issue 1158): with no 10.2 build published, Tier 1 still
        // downloaded the pinned build's 10.2 archive, which 404s, and every download
        // is retried. When the listing shows the pinned build lacks the archive and no
        // other build has it, no install of any kind may be attempted, the pin files
        // stay as shipped, and nothing is recorded, so the next install asks again.
        let dir = scratch_dir("align-nothing-published");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let shipped = fs::read(&path).unwrap();
        let mut manifest = test_manifest(dir.to_path_buf());

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "10.2.0",
            "10.1.0",
            false,
            |_manifest, _target, _force_reinstall, label| {
                panic!("a download of a build the listing lacks was attempted: {label}")
            },
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_target, _pinned| {
                listed_builds(
                    Err("none of the 30 newest releases ships the archive"),
                    Some(false),
                )
            },
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        let error = format!("{:#}", result.unwrap_err());
        assert_eq!(
            error,
            "no llama.cpp build ships a ROCm 10.2.0 backend yet: none of the 30 newest \
             releases ships the archive"
        );
        assert_eq!(
            fs::read(&path).unwrap(),
            shipped,
            "the pin must not be rewritten for a build that cannot be downloaded"
        );
        assert_eq!(read_alignment_failure(&dir), StoredAlignmentFailure::Absent);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn align_goes_straight_to_tier2_when_the_pinned_build_lacks_the_archive() {
        let dir = scratch_dir("align-pinned-build-lacks-archive");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());
        let mut labels = Vec::new();

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "10.2.0",
            "10.1.0",
            false,
            |_manifest, _target, _force_reinstall, label| {
                labels.push(label.to_owned());
                true
            },
            |_manifest, _force_reinstall| panic!("tier 2 succeeded; no fallback install"),
            |_target, _pinned| listed_builds(Ok("b12100"), Some(false)),
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert_eq!(result.unwrap(), Some("10.2.0".to_owned()));
        assert_eq!(
            labels,
            ["the newest llama.cpp build for this ROCm version"],
            "the pinned build is known to 404, so only the newer build is downloaded"
        );
        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            Some("b12100".to_owned())
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn align_reverts_both_pins_when_tier2_alone_fails_after_tier1_was_skipped() {
        let dir = scratch_dir("align-tier1-skipped-tier2-fails");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());
        let mut align_calls = 0;

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "10.2.0",
            "10.1.0",
            false,
            |_manifest, _target, _force_reinstall, _label| {
                align_calls += 1;
                false
            },
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_target, _pinned| listed_builds(Ok("b12100"), Some(false)),
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert!(result.is_err());
        assert_eq!(align_calls, 1, "tier 1 was skipped; only tier 2 ran");
        assert_eq!(
            read_backend_versions_therock_version(&path),
            Some("10.1.0".to_owned())
        );
        assert_eq!(
            read_backend_versions_llamacpp_tag(&path),
            Some("b11580".to_owned())
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn align_still_tries_tier1_when_the_listing_cannot_vouch_either_way() {
        // Only `Some(false)` is the listing's word that Tier 1 would 404. A pinned
        // build older than the listing reaches (`None`), and a listing that could
        // not be fetched at all, must behave as before: Tier 1 is attempted.
        let lookups: [fn() -> Result<LlamacppBuilds>; 2] = [
            || listed_builds(Err("none of the 30 newest releases ships it"), None),
            || bail!("offline"),
        ];
        for lookup in lookups {
            let dir = scratch_dir("align-listing-cannot-vouch");
            let path = dir.join("backend_versions.json");
            write_backend_versions_fixture(&path, "10.1.0", "b11580");
            let mut manifest = test_manifest(dir.to_path_buf());
            let mut labels = Vec::new();

            let result = align_llamacpp_backend_to_version(
                &mut manifest,
                &path,
                "10.2.0",
                "10.1.0",
                false,
                |_manifest, _target, _force_reinstall, label| {
                    labels.push(label.to_owned());
                    true
                },
                |_manifest, _force_reinstall| panic!("tier 1 succeeded; no fallback install"),
                |_target, _pinned| lookup(),
                || SystemTime::UNIX_EPOCH,
                &mut |_| {},
            );

            assert_eq!(result.unwrap(), Some("10.2.0".to_owned()));
            assert_eq!(labels, ["its pinned llama.cpp build"]);
            fs::remove_dir_all(&dir).ok();
        }
    }

    /// The GitHub answers for a ROCm version no build ships: the listing carries no
    /// archive for it, and the pinned build's release lacks it too (404 by tag).
    fn github_with_no_build_for_the_target(url: &str) -> Result<Option<Value>> {
        if url.contains("/releases/tags/") {
            Ok(None)
        } else {
            Ok(Some(llamacpp_releases_fixture()))
        }
    }

    #[test]
    fn the_e2e_target_hook_makes_the_lookup_decline_without_asking_github() {
        let error = llamacpp_builds_unless_hooked("7.99.0", Some("b11580"), true, |url| {
            panic!("the hooked lookup asked GitHub for {url}")
        })
        .err()
        .expect("a hooked lookup must not vouch for anything");

        assert!(
            format!("{error:#}").contains("e2e test hook"),
            "the warning alignment prints must name why the lookup was skipped: {error:#}"
        );
    }

    #[test]
    fn without_the_hook_the_lookup_still_reads_the_listing() {
        let builds = llamacpp_builds_unless_hooked(
            "7.99.0",
            Some("b11580"),
            false,
            github_with_no_build_for_the_target,
        )
        .expect("an unhooked lookup reads the listing");

        assert!(builds.newest_with_asset.is_err(), "no build ships 7.99.0");
        assert_eq!(builds.pinned_build_ships_asset, Some(false));
    }

    #[test]
    fn a_version_no_build_ships_fails_and_is_recorded_only_when_the_lookup_is_hooked() {
        // runtime-33 names ROCm 7.99.0 and needs the alignment to fail so the next
        // install has a failure to remember. Once the lookup could tell that no
        // build ships a version (issue 1158), the unhooked path fails without an
        // attempt, a revert or a record, and the scenario's first install no longer
        // printed "could not align". The hook has to keep that lookup from vouching.
        for (hooked, attempts, recorded) in [(false, 0, false), (true, 1, true)] {
            let dir = scratch_dir("align-hooked-target");
            let path = dir.join("backend_versions.json");
            write_backend_versions_fixture(&path, "10.1.0", "b11580");
            let mut manifest = test_manifest(dir.to_path_buf());
            let mut attempted = 0;

            let result = align_llamacpp_backend_to_version(
                &mut manifest,
                &path,
                "7.99.0",
                "10.1.0",
                false,
                |_manifest, _target, _force_reinstall, _label| {
                    attempted += 1;
                    false
                },
                |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
                |target, pinned| {
                    llamacpp_builds_unless_hooked(
                        target,
                        pinned,
                        hooked,
                        github_with_no_build_for_the_target,
                    )
                },
                || SystemTime::UNIX_EPOCH,
                &mut |_| {},
            );

            assert!(result.is_err(), "hooked: {hooked}");
            assert_eq!(attempted, attempts, "alignment attempts, hooked: {hooked}");
            assert_eq!(
                crate::alignment_record::alignment_failure_path(&dir).is_file(),
                recorded,
                "the failure record, hooked: {hooked}"
            );
            fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn release_ships_asset_distinguishes_missing_from_unlisted() {
        let mut unfinished = llamacpp_release("b3", "2026-11-03T00:00:00Z", &["llama-b3.tar.gz"]);
        unfinished["prerelease"] = json!(true);
        unfinished["assets"][0]["state"] = json!("open");
        let releases = json!([
            llamacpp_release("b1", "2026-11-01T00:00:00Z", &["llama-b1.tar.gz"]),
            llamacpp_release("b2", "2026-11-02T00:00:00Z", &["other.tar.gz"]),
            unfinished,
        ]);
        assert_eq!(
            release_ships_asset(&releases, "b1", "llama-b1.tar.gz"),
            Some(true)
        );
        assert_eq!(
            release_ships_asset(&releases, "b2", "llama-b2.tar.gz"),
            Some(false)
        );
        assert_eq!(
            release_ships_asset(&releases, "b3", "llama-b3.tar.gz"),
            Some(false),
            "an asset not reported as uploaded cannot be downloaded"
        );
        assert_eq!(
            release_ships_asset(&releases, "b0", "llama-b0.tar.gz"),
            None,
            "a build the listing does not reach is unknown, not missing"
        );
        assert_eq!(
            release_ships_asset(&json!({}), "b1", "llama-b1.tar.gz"),
            None
        );
    }

    #[test]
    fn a_pin_that_cannot_be_restored_is_not_reported_as_restored() {
        // Restoring the pin is best-effort: when it fails, the alignment failure is
        // still the error reported, and the line saying the pin is back is not printed.
        let dir = scratch_dir("align-revert-write-fails");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());
        let mut warnings = Vec::new();

        // Corrupt the file's `therock` object between tier attempts and the revert, so
        // the revert's own write fails.
        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            false,
            |_manifest, _target, _force_reinstall, _label| {
                fs::write(
                    &path,
                    serde_json::to_vec_pretty(&json!({"llamacpp": {}})).unwrap(),
                )
                .unwrap();
                false
            },
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_target, _pinned| bail!("network unavailable"),
            || SystemTime::UNIX_EPOCH,
            &mut |message| warnings.push(message),
        );

        assert!(
            result
                .unwrap_err()
                .to_string()
                .starts_with("aligning Lemonade's ROCm backend to 7.14.0 failed"),
            "the restore-write failure must not replace the alignment failure"
        );
        assert_ne!(
            read_backend_versions_therock_version(&path).as_deref(),
            Some("10.1.0")
        );
        assert!(warnings.is_empty(), "{warnings:?}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_failed_alignment_leaves_the_backend_that_was_there() {
        // A failed alignment installs nothing in its place, so the backend that was
        // there before must come back rather than leave the host with no ROCm backend.
        // Both tiers run the real attempt, whose install fails after leaving a stray
        // build behind.
        let dir = scratch_dir("align-revert-keeps-backend-dir");
        let path = dir.join("backend_versions.json");
        write_backend_versions_fixture(&path, "10.1.0", "b11580");
        let mut manifest = test_manifest(dir.to_path_buf());
        let llamacpp = dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        let rocm_dir = llamacpp.join("rocm");
        fs::create_dir_all(&rocm_dir).unwrap();
        fs::write(rocm_dir.join(&server), b"pre-existing").unwrap();
        let mut attempts = 0;

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &path,
            "7.14.0",
            "10.1.0",
            false,
            |manifest, target, force_reinstall, label| {
                try_llamacpp_backend_alignment(
                    manifest,
                    target,
                    force_reinstall,
                    label,
                    |_manifest, _force| {
                        attempts += 1;
                        assert!(!rocm_dir.exists(), "set aside during the attempt");
                        fs::create_dir_all(llamacpp.join("rocm-stable").join("stray")).unwrap();
                        bail!("network unavailable")
                    },
                    &mut |_| {},
                )
            },
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_target, _pinned| listed_builds(Ok("b12003"), Some(true)),
            || SystemTime::UNIX_EPOCH,
            &mut |_| {},
        );

        assert!(result.is_err());
        assert_eq!(attempts, 2);
        assert_eq!(
            fs::read(rocm_dir.join(&server)).unwrap(),
            b"pre-existing",
            "the pre-existing backend must be restored, not left deleted"
        );
        assert!(
            !llamacpp.join("rocm-stable").exists(),
            "a stray build must not shadow the restored one"
        );
        fs::remove_dir_all(&dir).ok();
    }

    // The record of a failed alignment (ROCMAI-437). Each test below is one row of
    // the record's state matrix: no record, a record that applies, one for another
    // target, an expired one, an unreadable one, a record that cannot be written,
    // an alignment that later succeeds, and the opt-out. No attempt writes no record:
    // that is asserted in
    // `align_downloads_nothing_when_the_listing_shows_no_build_ships_the_archive`.
    // `--reinstall` removing the record is in `install.rs`
    // (`reinstall_removes_the_record_of_a_failed_alignment`).

    const RECORD_TARGET: &str = "7.99.0";
    const RECORD_PIN: &str = "7.13.0";
    const FAILED_AT: u64 = 1_800_000_000;
    const HOUR: u64 = 60 * 60;

    fn at(secs: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(secs)
    }

    fn recorded_failure(target: &str, failed_at_unix_secs: u64) -> AlignmentFailure {
        AlignmentFailure {
            target_rocm_version: target.to_owned(),
            pinned_rocm_version: RECORD_PIN.to_owned(),
            pinned_llamacpp_tag: Some("b9752".to_owned()),
            latest_llamacpp_tag: Some("b10952".to_owned()),
            lemonade_version: rocm_deps::LEMONADE_VERSION.to_owned(),
            failed_at_unix_secs,
        }
    }

    /// A runtime directory whose `backend_versions.json` pins [`RECORD_PIN`].
    fn runtime_dir_with_packaged_pin(tag: &str) -> (TestRoot, PathBuf) {
        let dir = scratch_dir(tag);
        let pin_file = dir.join(BACKEND_VERSIONS_RESOURCE);
        fs::create_dir_all(pin_file.parent().unwrap()).unwrap();
        write_backend_versions_fixture(&pin_file, RECORD_PIN, "b9752");
        (dir, pin_file)
    }

    struct PrepareRun {
        result: Result<Option<String>>,
        align_calls: usize,
        installs: Vec<bool>,
        notices: Vec<String>,
    }

    /// Asserts that `result` is the failure an install reports when `failure` was
    /// recorded and read at `now`: the active runtime, then why nothing was tried.
    fn assert_refused_by_record(
        result: Result<Option<String>>,
        failure: &AlignmentFailure,
        now: SystemTime,
    ) {
        assert_eq!(
            format!("{:#}", result.unwrap_err()),
            format!(
                "{}: {}",
                no_backend_for_runtime(Some(RUNTIME_KEY), &failure.target_rocm_version),
                failure.skip_notice(now)
            )
        );
    }

    /// Runs `prepare` for an active SDK at [`RECORD_TARGET`] against the real pin
    /// file and record in `dir`, with a stand-in `align` that only counts its calls
    /// and an install of the pinned backend that succeeds.
    fn prepare_against_record(dir: &Path, disabled: bool, now: SystemTime) -> PrepareRun {
        prepare_against_record_with_probe(dir, disabled, now, || {
            Ok(Some(ROCM_BACKEND_NAME.to_owned()))
        })
    }

    /// [`prepare_against_record`] with the backend probe's answer scripted.
    fn prepare_against_record_with_probe(
        dir: &Path,
        disabled: bool,
        now: SystemTime,
        probe: fn() -> Result<Option<String>>,
    ) -> PrepareRun {
        prepare_against_record_as(dir, rocm_deps::LEMONADE_VERSION, disabled, now, probe)
    }

    /// [`prepare_against_record_with_probe`] for an install of Lemonade
    /// `lemonade_version` rather than the pinned one.
    fn prepare_against_record_as(
        dir: &Path,
        lemonade_version: &str,
        disabled: bool,
        now: SystemTime,
        probe: fn() -> Result<Option<String>>,
    ) -> PrepareRun {
        let mut manifest = test_manifest(dir.to_path_buf());
        manifest.version = lemonade_version.to_owned();
        let mut align_calls = 0;
        let mut installs = Vec::new();
        let mut notices = Vec::new();
        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            disabled,
            false,
            || now,
            |message| notices.push(message),
            || Ok(Some(RECORD_TARGET.to_owned())),
            || Some(RUNTIME_KEY.to_owned()),
            read_backend_versions_therock_version,
            |_manifest| probe(),
            |_manifest, force_reinstall| {
                installs.push(force_reinstall);
                Ok(())
            },
            |_manifest| panic!("a pin that differs from the target never restores"),
            |_manifest, _path, _target, _pinned, _disabled| {
                align_calls += 1;
                Ok(None)
            },
        );
        PrepareRun {
            result,
            align_calls,
            installs,
            notices,
        }
    }

    #[test]
    fn a_failed_alignment_is_not_repeated_by_the_next_install_within_a_day() {
        // The regression: a failed alignment reverts the pin to a version that still
        // differs from the active SDK, so before the record every later install ran
        // both tiers again. The first prepare runs the real tier/revert state machine;
        // the second must not reach it. Neither may install the pinned backend, which
        // is for another ROCm version.
        let (dir, pin_file) = runtime_dir_with_packaged_pin("record-not-repeated");
        let mut tier_attempts = 0;
        let mut first_warnings = Vec::new();
        let mut manifest = test_manifest(dir.to_path_buf());
        let first = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            false,
            false,
            || at(FAILED_AT),
            |message| panic!("nothing is recorded yet, so nothing is noticed: {message}"),
            || Ok(Some(RECORD_TARGET.to_owned())),
            || Some(RUNTIME_KEY.to_owned()),
            read_backend_versions_therock_version,
            |_manifest| Ok(Some(ROCM_BACKEND_NAME.to_owned())),
            |_manifest, _force| panic!("the first install aligns rather than installing directly"),
            |_manifest| panic!("a pin that differs from the target never restores"),
            |manifest, path, target, pinned, disabled| {
                align_llamacpp_backend_to_version(
                    manifest,
                    path,
                    target,
                    pinned,
                    disabled,
                    |_manifest, _target, _force, _label| {
                        tier_attempts += 1;
                        false
                    },
                    |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
                    |_target, _pinned| listed_builds(Ok("b10952"), Some(true)),
                    || at(FAILED_AT),
                    &mut |message| first_warnings.push(message),
                )
            },
        );
        assert_eq!(
            format!("{:#}", first.unwrap_err()),
            format!(
                "{}: aligning Lemonade's ROCm backend to {RECORD_TARGET} failed; run \
                 `{REINSTALL_LEMONADE_COMMAND}` to try again",
                no_backend_for_runtime(Some(RUNTIME_KEY), RECORD_TARGET)
            )
        );
        assert_eq!(
            first_warnings,
            [alignment_reverted(RECORD_TARGET, RECORD_PIN)],
            "the record is writable, so the revert is the only thing said"
        );
        assert_eq!(
            read_backend_versions_therock_version(&pin_file).as_deref(),
            Some(RECORD_PIN),
            "the warning says the pin is back, so it is"
        );
        assert_eq!(tier_attempts, 2, "the first install tries both tiers");
        assert_eq!(
            read_alignment_failure(&dir),
            StoredAlignmentFailure::Recorded(recorded_failure(RECORD_TARGET, FAILED_AT)),
            "the failure is recorded with what was tried"
        );

        let now = at(FAILED_AT + HOUR);
        let second = prepare_against_record(&dir, false, now);

        assert_eq!(
            second.align_calls, 0,
            "the recorded alignment is not tried again"
        );
        assert!(
            second.installs.is_empty(),
            "the message says the pinned backend was not installed: {:?}",
            second.installs
        );
        assert!(second.notices.is_empty(), "{:?}", second.notices);
        let failure = recorded_failure(RECORD_TARGET, FAILED_AT);
        assert_refused_by_record(second.result, &failure, now);
        let notice = failure.skip_notice(now);
        assert!(
            notice.contains("aligned to ROCm 7.99.0 1 hour ago"),
            "{notice}"
        );
        // Pins the advice only. That `--reinstall` removes the record is
        // `reinstall_removes_the_record_of_a_failed_alignment` in `install.rs`, and
        // that the alignment then runs is `with_no_record_the_alignment_runs_as_before`.
        assert!(
            notice.contains(crate::REINSTALL_LEMONADE_COMMAND),
            "{notice}"
        );
        assert!(
            notice.contains("otherwise an install run 23 hours from now or later tries it again."),
            "{notice}"
        );
        assert_eq!(
            read_backend_versions_therock_version(&pin_file).as_deref(),
            Some(RECORD_PIN),
            "the pin is untouched"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn with_no_record_the_alignment_runs_as_before() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-absent");

        let run = prepare_against_record(&dir, false, at(FAILED_AT));

        assert_eq!(run.result.unwrap(), None);
        assert_eq!(run.align_calls, 1);
        assert!(
            run.installs.is_empty(),
            "align owns every install on this path"
        );
        assert!(run.notices.is_empty(), "{:?}", run.notices);
        fs::remove_dir_all(&dir).ok();
    }

    /// An unreadable record is handled where any record is read, before the
    /// backend probe: by the time the probe runs (the alignment can still go
    /// ahead), the record is already gone and its warning already printed.
    #[test]
    fn an_unreadable_record_is_removed_and_reported_before_the_backend_probe_runs() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-corrupt-before-probe");
        let record_path = dir.join(crate::alignment_record::ALIGNMENT_FAILURE_RECORD);
        fs::write(&record_path, b"{ torn").unwrap();
        let mut manifest = test_manifest(dir.to_path_buf());
        let notices = std::cell::RefCell::new(Vec::new());
        let mut probe_calls = 0;
        let mut align_calls = 0;

        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            false,
            false,
            || at(FAILED_AT),
            |message| notices.borrow_mut().push(message),
            || Ok(Some(RECORD_TARGET.to_owned())),
            || Some(RUNTIME_KEY.to_owned()),
            read_backend_versions_therock_version,
            |_manifest| {
                probe_calls += 1;
                assert!(
                    !record_path.exists(),
                    "the probe ran before the unreadable record was removed"
                );
                assert_eq!(
                    notices.borrow().len(),
                    1,
                    "the probe ran before the warning was printed"
                );
                Ok(Some(ROCM_BACKEND_NAME.to_owned()))
            },
            |_manifest, _force_reinstall| panic!("align owns every install on this path"),
            |_manifest| panic!("a pin that differs from the target never restores"),
            |_manifest, _path, _target, _pinned, _disabled| {
                align_calls += 1;
                Ok(None)
            },
        );

        assert_eq!(result.unwrap(), None);
        assert_eq!(probe_calls, 1);
        assert_eq!(align_calls, 1);
        assert!(
            notices.borrow()[0].starts_with("Warning: removed an unreadable record"),
            "{:?}",
            notices.borrow()
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// The record is checked before the backend probe, which starts `lemond`: an
    /// install the record skips never pays for that probe.
    #[test]
    fn a_record_that_applies_skips_before_the_backend_probe_runs() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-skips-probe");
        write_alignment_failure(&dir, &recorded_failure(RECORD_TARGET, FAILED_AT)).unwrap();

        let now = at(FAILED_AT + HOUR);
        let run = prepare_against_record_with_probe(&dir, false, now, || {
            panic!("the record skipped the alignment; the backend probe must not run")
        });

        assert_refused_by_record(run.result, &recorded_failure(RECORD_TARGET, FAILED_AT), now);
        assert_eq!(run.align_calls, 0);
        assert!(run.installs.is_empty(), "{:?}", run.installs);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_record_for_another_pin_does_not_skip_the_alignment() {
        // Target and Lemonade version as recorded; only the pin on disk differs
        // from the one the failed attempt started from.
        let (dir, pin_file) = runtime_dir_with_packaged_pin("record-other-pin");
        write_alignment_failure(&dir, &recorded_failure(RECORD_TARGET, FAILED_AT)).unwrap();
        write_backend_versions_fixture(&pin_file, "7.12.0", "b9752");

        let run = prepare_against_record(&dir, false, at(FAILED_AT + HOUR));

        assert_eq!(run.result.unwrap(), None);
        assert_eq!(
            run.align_calls, 1,
            "the pin changed since the failure, so the alignment runs"
        );
        assert!(run.installs.is_empty());
        assert!(run.notices.is_empty(), "{:?}", run.notices);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_record_from_another_lemonade_version_does_not_skip_the_alignment() {
        // Target and pin as recorded; only the installed Lemonade differs from the
        // one the failed attempt ran in.
        let (dir, _) = runtime_dir_with_packaged_pin("record-other-lemonade");
        write_alignment_failure(&dir, &recorded_failure(RECORD_TARGET, FAILED_AT)).unwrap();
        let other_lemonade = format!("{}-next", rocm_deps::LEMONADE_VERSION);

        let run =
            prepare_against_record_as(&dir, &other_lemonade, false, at(FAILED_AT + HOUR), || {
                Ok(Some(ROCM_BACKEND_NAME.to_owned()))
            });

        assert_eq!(run.result.unwrap(), None);
        assert_eq!(
            run.align_calls, 1,
            "another Lemonade version ships other builds, so the alignment runs"
        );
        assert!(run.installs.is_empty());
        assert!(run.notices.is_empty(), "{:?}", run.notices);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_record_for_another_rocm_version_does_not_skip_the_alignment() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-other-target");
        let other = recorded_failure("7.98.0", FAILED_AT);
        write_alignment_failure(&dir, &other).unwrap();

        let run = prepare_against_record(&dir, false, at(FAILED_AT + HOUR));

        assert_eq!(run.result.unwrap(), None);
        assert_eq!(
            run.align_calls, 1,
            "the active SDK changed, so the alignment runs"
        );
        assert!(run.installs.is_empty());
        assert!(run.notices.is_empty(), "{:?}", run.notices);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_record_a_day_old_no_longer_skips_the_alignment() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-expired");
        write_alignment_failure(&dir, &recorded_failure(RECORD_TARGET, FAILED_AT)).unwrap();

        let run = prepare_against_record(&dir, false, at(FAILED_AT + 24 * HOUR));

        assert_eq!(run.result.unwrap(), None);
        assert_eq!(
            run.align_calls, 1,
            "after 24 hours the alignment is tried again"
        );
        assert!(run.installs.is_empty());
        assert!(run.notices.is_empty(), "{:?}", run.notices);

        let just_inside = prepare_against_record(&dir, false, at(FAILED_AT + 24 * HOUR - 1));
        assert_eq!(
            just_inside.align_calls, 0,
            "one second earlier it is still skipped"
        );
        assert!(just_inside.installs.is_empty());
        assert!(just_inside.result.is_err());
        fs::remove_dir_all(&dir).ok();
    }

    /// The record is consulted only once an install could align. On every path
    /// that returns before that, an unreadable record is left as it is and
    /// nothing is said about it. An unreadable pin also returns before it; it may probe
    /// the backend, so `an_unreadable_pin_fails_only_where_the_rocm_backend_would_be_installed`
    /// covers it.
    #[test]
    fn an_unreadable_record_is_left_alone_and_unmentioned_by_every_install_that_cannot_align() {
        type SdkLookup = fn() -> Result<Option<String>>;
        type PinLookup = fn(&Path) -> Option<String>;
        let target: SdkLookup = || Ok(Some(RECORD_TARGET.to_owned()));
        let packaged_pin: PinLookup = read_backend_versions_therock_version;
        let rows: [(&str, bool, bool, SdkLookup, PinLookup); 5] = [
            ("opt-out", true, false, target, packaged_pin),
            ("unsupported platform", false, true, target, packaged_pin),
            (
                "no active ROCm version",
                false,
                false,
                || Ok(None),
                packaged_pin,
            ),
            (
                "active ROCm version lookup fails",
                false,
                false,
                || Err(anyhow!("no runtime record")),
                packaged_pin,
            ),
            (
                "pin equals the active ROCm version",
                false,
                false,
                target,
                |_path| Some(RECORD_TARGET.to_owned()),
            ),
        ];
        for (label, disabled, unsupported_platform, sdk, pin) in rows {
            let (dir, _) = runtime_dir_with_packaged_pin("record-corrupt-early-exit");
            let record_path = dir.join(crate::alignment_record::ALIGNMENT_FAILURE_RECORD);
            fs::write(&record_path, b"{ torn").unwrap();
            let mut manifest = test_manifest(dir.to_path_buf());
            let mut notices = Vec::new();
            let mut installs = Vec::new();

            let result = prepare_llamacpp_backend_for_active_rocm_impl(
                &mut manifest,
                disabled,
                unsupported_platform,
                || at(FAILED_AT),
                |message| notices.push(message),
                sdk,
                || Some(RUNTIME_KEY.to_owned()),
                pin,
                |_manifest| panic!("{label}: the backend probe is past the record"),
                |_manifest, force_reinstall| {
                    installs.push(force_reinstall);
                    Ok(())
                },
                |_manifest| panic!("{label}: the pinned install succeeded; nothing restores"),
                |_manifest, _path, _target, _pinned, _disabled| {
                    panic!("{label}: this install cannot align")
                },
            );

            assert_eq!(result.unwrap(), None, "{label}");
            assert_eq!(installs, vec![false], "{label}");
            assert!(notices.is_empty(), "{label}: {notices:?}");
            assert_eq!(
                fs::read(&record_path).unwrap(),
                b"{ torn",
                "{label}: the record is left as it was"
            );
            fs::remove_dir_all(&dir).ok();
        }
    }

    /// An unreadable record is removed whatever happens next, so the warning
    /// says only that, and is true on each path below: the alignment runs, the
    /// probe fails (and the install with it), or the probe selects Vulkan.
    #[test]
    fn an_unreadable_record_is_removed_with_one_warning_on_every_path() {
        type Probe = fn() -> Result<Option<String>>;
        let probes: [(&str, Probe, usize, Vec<bool>); 3] = [
            ("rocm", || Ok(Some(ROCM_BACKEND_NAME.to_owned())), 1, vec![]),
            (
                "probe error",
                || Err(anyhow!("lemond failed to start")),
                0,
                vec![],
            ),
            ("vulkan", || Ok(Some("vulkan".to_owned())), 0, vec![false]),
        ];
        for (label, probe, align_calls, installs) in probes {
            let (dir, _) = runtime_dir_with_packaged_pin("record-corrupt");
            let record_path = dir.join(crate::alignment_record::ALIGNMENT_FAILURE_RECORD);
            fs::write(&record_path, b"{ torn").unwrap();

            let run = prepare_against_record_with_probe(&dir, false, at(FAILED_AT), probe);

            assert_eq!(run.result.is_err(), probe().is_err(), "{label}");
            assert_eq!(run.align_calls, align_calls, "{label}");
            assert_eq!(run.installs, installs, "{label}");
            assert_eq!(run.notices.len(), 1, "{label}: {:?}", run.notices);
            assert!(
                run.notices[0].starts_with(
                    "Warning: removed an unreadable record of an earlier failed Lemonade \
                     backend alignment"
                ),
                "{label}: {:?}",
                run.notices
            );
            assert!(
                !record_path.exists(),
                "{label}: the warning says the record was removed"
            );

            let next = prepare_against_record_with_probe(&dir, false, at(FAILED_AT), probe);
            assert!(
                next.notices.is_empty(),
                "{label}: the warning does not recur: {:?}",
                next.notices
            );
            fs::remove_dir_all(&dir).ok();
        }
    }

    /// When the unreadable record cannot be removed either, the warning says so
    /// and names the command that does remove it (`--reinstall` deletes the
    /// runtime tree; `reinstall_removes_the_record_of_a_failed_alignment` in
    /// `install.rs` proves that), and the alignment still runs.
    #[test]
    fn an_unreadable_record_that_cannot_be_removed_names_the_command_that_removes_it() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-corrupt-stuck");
        // A directory where the record file goes: reading a directory as a file
        // fails, and so does removing it as one, since `remove_file` refuses any
        // directory, empty or not.
        let record_path = dir.join(crate::alignment_record::ALIGNMENT_FAILURE_RECORD);
        fs::create_dir_all(&record_path).unwrap();
        // What the platform says when that removal fails, so the warning can be held
        // to carrying it on Linux and Windows alike.
        let removal_error = fs::remove_file(&record_path).unwrap_err().to_string();

        let run = prepare_against_record(&dir, false, at(FAILED_AT));

        assert_eq!(run.result.unwrap(), None);
        assert_eq!(
            run.align_calls, 1,
            "an unreadable record does not skip the alignment"
        );
        assert_eq!(run.notices.len(), 1, "{:?}", run.notices);
        assert!(
            run.notices[0].starts_with(
                "Warning: the record of an earlier failed Lemonade backend alignment is \
                 unreadable (could not read "
            ) && run.notices[0].contains(&format!("`{}`", crate::REINSTALL_LEMONADE_COMMAND)),
            "{:?}",
            run.notices
        );
        assert_eq!(
            run.notices[0]
                .matches(record_path.display().to_string().as_str())
                .count(),
            1,
            "the path is named once: {:?}",
            run.notices
        );
        assert!(
            run.notices[0].contains(&format!("and could not be removed ({removal_error}); ")),
            "expected the removal's own error `{removal_error}`: {:?}",
            run.notices
        );
        assert!(record_path.is_dir(), "the warning says it was not removed");
        fs::remove_dir_all(&dir).ok();
    }

    /// The skip decision and the error must use the one `now` the decision read: a
    /// message that reads the clock again can name an age, or a time left, that the
    /// decision never saw. The clock here moves on by five hours each time it is read,
    /// so a second read shows in the text.
    #[test]
    fn the_skip_message_uses_the_time_the_skip_decision_read() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-one-clock-read");
        let failure = recorded_failure(RECORD_TARGET, FAILED_AT);
        write_alignment_failure(&dir, &failure).unwrap();
        let clock = std::cell::Cell::new(FAILED_AT + HOUR);
        let mut manifest = test_manifest(dir.to_path_buf());

        let result = prepare_llamacpp_backend_for_active_rocm_impl(
            &mut manifest,
            false,
            false,
            || {
                let now = clock.get();
                clock.set(now + 5 * HOUR);
                at(now)
            },
            |message| panic!("the error says why, not a separate line: {message}"),
            || Ok(Some(RECORD_TARGET.to_owned())),
            || Some(RUNTIME_KEY.to_owned()),
            read_backend_versions_therock_version,
            |_manifest| panic!("the record skipped the backend probe"),
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_manifest| panic!("a pin that differs from the target never restores"),
            |_manifest, _path, _target, _pinned, _disabled| {
                panic!("the record skipped the alignment")
            },
        );

        assert_refused_by_record(result, &failure, at(FAILED_AT + HOUR));
        assert_eq!(
            read_alignment_failure(&dir),
            StoredAlignmentFailure::Recorded(failure),
            "the record is kept"
        );
    }

    #[test]
    fn the_opt_out_leaves_a_record_alone() {
        let (dir, _) = runtime_dir_with_packaged_pin("record-opt-out");
        write_alignment_failure(&dir, &recorded_failure(RECORD_TARGET, FAILED_AT)).unwrap();
        let record_path = dir.join(crate::alignment_record::ALIGNMENT_FAILURE_RECORD);
        let before = fs::read(&record_path).unwrap();

        let run = prepare_against_record(&dir, true, at(FAILED_AT + HOUR));

        assert_eq!(run.result.unwrap(), None);
        assert_eq!(run.align_calls, 0);
        assert_eq!(run.installs, [false]);
        assert!(
            run.notices.is_empty(),
            "the opt-out prints its own line, not the record's: {:?}",
            run.notices
        );
        assert_eq!(fs::read(&record_path).unwrap(), before);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_verified_alignment_removes_the_record_of_an_earlier_failure() {
        for tier2 in [false, true] {
            let (dir, pin_file) = runtime_dir_with_packaged_pin("record-cleared");
            write_alignment_failure(&dir, &recorded_failure(RECORD_TARGET, FAILED_AT)).unwrap();
            let mut manifest = test_manifest(dir.to_path_buf());
            let mut attempts = 0;
            let mut warnings = Vec::new();

            let result = align_llamacpp_backend_to_version(
                &mut manifest,
                &pin_file,
                RECORD_TARGET,
                RECORD_PIN,
                false,
                |_manifest, _target, _force, _label| {
                    attempts += 1;
                    !tier2 || attempts == 2
                },
                |_manifest, _force| panic!("a verified alignment needs no fallback install"),
                |_target, _pinned| listed_builds(Ok("b10952"), Some(true)),
                || at(FAILED_AT + 25 * HOUR),
                &mut |message| warnings.push(message),
            );

            assert_eq!(result.unwrap(), Some(RECORD_TARGET.to_owned()));
            assert_eq!(
                read_alignment_failure(&dir),
                StoredAlignmentFailure::Absent,
                "tier {} succeeded, so the record must go",
                if tier2 { 2 } else { 1 }
            );
            assert!(warnings.is_empty(), "{warnings:?}");
            fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn a_record_that_cannot_be_removed_after_a_verified_alignment_warns_and_keeps_the_alignment() {
        let (dir, pin_file) = runtime_dir_with_packaged_pin("record-not-removable");
        // A directory where the record file goes: `remove_file` refuses any
        // directory, empty or not.
        let record_path = dir.join(crate::alignment_record::ALIGNMENT_FAILURE_RECORD);
        fs::create_dir_all(&record_path).unwrap();
        let mut manifest = test_manifest(dir.to_path_buf());
        let mut warnings = Vec::new();

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &pin_file,
            RECORD_TARGET,
            RECORD_PIN,
            false,
            |_manifest, _target, _force, _label| true,
            |_manifest, _force| panic!("a verified alignment needs no fallback install"),
            |_target, _pinned| listed_builds(Ok("b10952"), Some(true)),
            || at(FAILED_AT),
            &mut |message| warnings.push(message),
        );

        assert_eq!(
            result.unwrap(),
            Some(RECORD_TARGET.to_owned()),
            "the alignment itself succeeded and is kept"
        );
        assert_eq!(
            read_backend_versions_therock_version(&pin_file).as_deref(),
            Some(RECORD_TARGET)
        );
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].starts_with(
                "could not remove the record of an earlier failed Lemonade backend alignment"
            ),
            "{warnings:?}"
        );
        assert!(record_path.is_dir(), "the warning says it was not removed");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_record_that_cannot_be_written_warns_and_the_alignment_failure_is_reported() {
        let (dir, pin_file) = runtime_dir_with_packaged_pin("record-unwritable");
        // A non-empty directory where the record file goes: no write can replace it.
        let record_path = dir.join(crate::alignment_record::ALIGNMENT_FAILURE_RECORD);
        fs::create_dir_all(record_path.join("occupied")).unwrap();
        let mut manifest = test_manifest(dir.to_path_buf());
        let mut warnings = Vec::new();

        let result = align_llamacpp_backend_to_version(
            &mut manifest,
            &pin_file,
            RECORD_TARGET,
            RECORD_PIN,
            false,
            |_manifest, _target, _force, _label| false,
            |_manifest, _force_reinstall| panic!("{NO_PINNED_INSTALL}"),
            |_target, _pinned| listed_builds(Ok("b10952"), Some(true)),
            || at(FAILED_AT),
            &mut |message| warnings.push(message),
        );

        assert!(
            result
                .unwrap_err()
                .to_string()
                .starts_with("aligning Lemonade's ROCm backend to 7.99.0 failed"),
            "the write failure must not replace the alignment failure"
        );
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert_eq!(warnings[0], alignment_reverted(RECORD_TARGET, RECORD_PIN));
        assert!(
            warnings[1].contains("could not record")
                && warnings[1].contains("the next install tries it again"),
            "{warnings:?}"
        );
        assert!(
            !matches!(
                read_alignment_failure(&dir),
                StoredAlignmentFailure::Recorded(_)
            ),
            "nothing was recorded, so the warning's claim holds"
        );
        assert_eq!(
            read_backend_versions_therock_version(&pin_file).as_deref(),
            Some(RECORD_PIN)
        );
        fs::remove_dir_all(&dir).ok();
    }
}
