// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Whether the ROCm libraries an installed llama.cpp backend needs resolve in the
//! environment it will run with.

#[cfg(any(target_os = "windows", test))]
use std::ffi::OsString;
#[cfg(any(target_os = "windows", test))]
use std::fs;
use std::path::Path;
#[cfg(any(target_os = "windows", test))]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::process::{Command as ProcessCommand, Stdio};

use crate::process::LemonadeProcessEnvironment;
#[cfg(target_os = "linux")]
use crate::process::apply_lemonade_process_environment_with_parent;
#[cfg(target_os = "windows")]
use crate::process::lemonade_process_environment_vars;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::runtime_dir::ParentRuntimeEnvironment;

/// ROCm shared-library sonames the `llamacpp:rocm` backend's `libggml-hip.so` links
/// against. If any fail to resolve, the backend would silently fall back to CPU
/// inference at runtime instead of failing loudly — unacceptable under the
/// GPU-required policy (AGENTS.md §6), so this must be verified, not assumed from
/// version numbers matching.
///
/// Linux-only, like the `ldd`-based verification it exists for: the non-Linux
/// `rocm_backend_resolves` stub below never references it, so leaving it
/// ungated makes it dead code — and a build failure under `-D warnings` — on
/// every other target.
#[cfg(target_os = "linux")]
const ROCM_BACKEND_REQUIRED_SONAMES: [&str; 4] = [
    "libhipblas.so",
    "librocblas.so",
    "libamdhip64.so",
    "libhsa-runtime64.so",
];

/// Whether the ROCm GPU backend beside `llama_server_binary` actually resolves its
/// required ROCm libraries under `process_env` (rocm-cli's injected ROCm environment),
/// checked with `ldd` rather than assumed. `false` on any I/O/parse failure.
#[cfg(target_os = "linux")]
pub(crate) fn rocm_backend_resolves(
    llama_server_binary: &Path,
    process_env: &LemonadeProcessEnvironment,
) -> bool {
    let Some(backend_dir) = llama_server_binary.parent() else {
        return false;
    };
    let hip_backend = backend_dir.join("libggml-hip.so");
    if !hip_backend.is_file() {
        return false;
    }
    let mut command = ProcessCommand::new("ldd");
    command
        .arg(&hip_backend)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if apply_lemonade_process_environment_with_parent(
        &mut command,
        process_env,
        &ParentRuntimeEnvironment::current(),
    )
    .is_err()
    {
        return false;
    }
    let Ok(output) = command.output() else {
        return false;
    };
    output.status.success()
        && ldd_output_resolves_all(
            &String::from_utf8_lossy(&output.stdout),
            &ROCM_BACKEND_REQUIRED_SONAMES,
        )
}

/// ROCm DLL shortnames the `llamacpp:rocm` backend's `ggml-hip.dll` depends on,
/// matched by filename *prefix* rather than an exact name: TheRock's Windows HIP
/// runtime ships a version-suffixed `amdhip64_N.dll`, which the loader resolves by
/// import name, not by any one literal file existing.
#[cfg(any(target_os = "windows", test))]
const ROCM_BACKEND_REQUIRED_LIBRARY_SHORTNAMES: [&str; 4] =
    ["amdhip64", "hipblas", "rocblas", "hsa-runtime64"];

/// Whether the ROCm GPU backend beside `llama_server_binary` has its required ROCm
/// DLLs present somewhere the real process would actually search: the backend
/// directory itself (Windows's loader always checks the loading module's own
/// directory first) and `process_env`'s resolved `PATH`.
///
/// Weaker than Linux's `ldd` check: this confirms a matching file is present, not
/// that the OS loader can actually load and link it (an architecture mismatch or a
/// truncated download would still pass). ponytail: good enough to stop Windows from
/// *always* skipping alignment and paying Lemonade's full redundant-download tax
/// (ROCm/rocm-cli#392); upgrade to a real loader probe (e.g. spawning a throwaway
/// child that calls `LoadLibraryExW`) if false positives turn up in practice.
#[cfg(target_os = "windows")]
pub(crate) fn rocm_backend_resolves(
    llama_server_binary: &Path,
    process_env: &LemonadeProcessEnvironment,
) -> bool {
    let Ok(env_vars) =
        lemonade_process_environment_vars(process_env, &ParentRuntimeEnvironment::current())
    else {
        return false;
    };
    rocm_backend_resolves_with_vars(llama_server_binary, &env_vars)
}

/// The DLL-search half of `rocm_backend_resolves` (Windows), split out so a test can
/// drive it with an explicit, controlled `env_vars` set instead of the real spawned
/// child's actual environment -- `env_vars` is only ever additive on top of the
/// current process's real environment (never `env_clear()`'d), so a missing `"PATH"`
/// entry here does not mean the real child sees no `PATH`; it means the child
/// inherits this process's own, which is what `std::env::var_os("PATH")` reads.
#[cfg(any(target_os = "windows", test))]
fn rocm_backend_resolves_with_vars(
    llama_server_binary: &Path,
    env_vars: &[(&'static str, OsString)],
) -> bool {
    let Some(backend_dir) = llama_server_binary.parent() else {
        return false;
    };
    let path = env_vars
        .iter()
        .find(|(key, _)| *key == "PATH")
        .map(|(_, value)| value.clone())
        .or_else(|| std::env::var_os("PATH"));
    let Some(path) = path else {
        return false;
    };
    let search_dirs: Vec<PathBuf> = std::iter::once(backend_dir.to_path_buf())
        .chain(std::env::split_paths(&path))
        .collect();
    windows_backend_resolves(backend_dir, &search_dirs)
}

/// The actual DLL-presence verification `rocm_backend_resolves` (Windows) checks
/// once it has a backend directory and search path: split out, and compiled
/// under `cfg(test)` on every target (not just real Windows builds), so
/// `cargo test` exercises this logic -- the part that was previously
/// untested end-to-end -- on the ordinary Linux CI lane too, not only the
/// separate self-hosted Windows job.
#[cfg(any(target_os = "windows", test))]
fn windows_backend_resolves(backend_dir: &Path, search_dirs: &[PathBuf]) -> bool {
    backend_dir.join("ggml-hip.dll").is_file()
        && ROCM_BACKEND_REQUIRED_LIBRARY_SHORTNAMES
            .iter()
            .all(|shortname| library_present_in(shortname, search_dirs))
}

/// Whether some file directly inside any of `search_dirs` looks like the DLL for
/// `shortname` -- a case-insensitive filename-prefix match anchored at a version
/// separator, so version-suffixed names (`amdhip64_7.dll`) match alongside
/// unsuffixed ones (`hipblas.dll`), but a distinct sibling library that merely
/// starts with the same letters (`hipblaslt.dll` vs. shortname `"hipblas"`) does
/// not.
#[cfg(any(target_os = "windows", test))]
fn library_present_in(shortname: &str, search_dirs: &[PathBuf]) -> bool {
    search_dirs.iter().any(|dir| {
        let Ok(entries) = fs::read_dir(dir) else {
            return false;
        };
        entries.filter_map(Result::ok).any(|entry| {
            entry.file_name().to_str().is_some_and(|name| {
                let stem = name.to_ascii_lowercase();
                let Some(stem) = stem.strip_suffix(".dll") else {
                    return false;
                };
                stem.strip_prefix(shortname).is_some_and(|rest| {
                    rest.is_empty() || rest.starts_with(|c: char| c == '_' || c.is_ascii_digit())
                })
            })
        })
    })
}

/// Off Linux and Windows, no verification mechanism exists: a version-aligned
/// backend is never accepted without one, so this always reports unresolved.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub(crate) const fn rocm_backend_resolves(
    _llama_server_binary: &Path,
    _process_env: &LemonadeProcessEnvironment,
) -> bool {
    false
}

/// Whether every `required` soname prefix appears in `ldd` output with a resolved
/// path (i.e. not `=> not found`). Linux-only: see [`ROCM_BACKEND_REQUIRED_SONAMES`].
#[cfg(target_os = "linux")]
fn ldd_output_resolves_all(output: &str, required: &[&str]) -> bool {
    required.iter().all(|soname| {
        output.lines().any(|line| {
            let line = line.trim();
            line.starts_with(soname) && !line.contains("not found")
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::scratch_dir;

    #[test]
    #[cfg(target_os = "linux")]
    fn ldd_output_resolves_all_requires_every_soname_resolved() {
        let resolved = "\
\tlibggml-base.so.0 => /opt/rocm/lib/libggml-base.so.0 (0x00007f0)\n\
\tlibhipblas.so.3 => /opt/rocm/lib/libhipblas.so.3 (0x00007f1)\n\
\tlibrocblas.so.5 => /opt/rocm/lib/librocblas.so.5 (0x00007f2)\n\
\tlibamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x00007f3)\n\
\tlibhsa-runtime64.so.1 => /opt/rocm/lib/libhsa-runtime64.so.1 (0x00007f4)\n";
        assert!(ldd_output_resolves_all(
            resolved,
            &ROCM_BACKEND_REQUIRED_SONAMES
        ));

        let missing_one = "\
\tlibhipblas.so.3 => not found\n\
\tlibrocblas.so.5 => /opt/rocm/lib/librocblas.so.5 (0x00007f2)\n\
\tlibamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x00007f3)\n\
\tlibhsa-runtime64.so.1 => /opt/rocm/lib/libhsa-runtime64.so.1 (0x00007f4)\n";
        assert!(!ldd_output_resolves_all(
            missing_one,
            &ROCM_BACKEND_REQUIRED_SONAMES
        ));
    }

    #[test]
    #[cfg(target_os = "windows")]
    fn library_present_in_requires_prefix_match_in_some_dir() {
        let root = scratch_dir("library-present-in");
        let bin_dir = root.join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(bin_dir.join("amdhip64_7.dll"), b"x").unwrap();
        fs::write(bin_dir.join("hipblas.dll"), b"x").unwrap();

        let search_dirs = [bin_dir.clone()];
        assert!(library_present_in("amdhip64", &search_dirs));
        assert!(library_present_in("hipblas", &search_dirs));
        assert!(!library_present_in("rocblas", &search_dirs));

        let other_dir = root.join("other");
        fs::create_dir_all(&other_dir).unwrap();
        let split_dirs = [other_dir, bin_dir];
        assert!(library_present_in("amdhip64", &split_dirs));
    }

    #[test]
    #[cfg(target_os = "windows")]
    fn library_present_in_does_not_match_a_distinct_sibling_library() {
        // hipBLASLt and rocBLASLt are real, distinct ROCm/TheRock libraries commonly
        // shipped alongside hipBLAS/rocBLAS. Their presence must not satisfy a
        // requirement for the base library when it is itself absent.
        let root = scratch_dir("library-present-in-sibling");
        let bin_dir = root.join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(bin_dir.join("hipblaslt.dll"), b"x").unwrap();
        fs::write(bin_dir.join("rocblaslt.dll"), b"x").unwrap();

        let search_dirs = [bin_dir];
        assert!(!library_present_in("hipblas", &search_dirs));
        assert!(!library_present_in("rocblas", &search_dirs));
    }

    #[test]
    fn rocm_backend_resolves_requires_every_dll_present() {
        // Pins a controlled, empty `PATH` through `env_vars` rather than letting
        // `rocm_backend_resolves_with_vars` fall back to this process's real,
        // inherited `PATH` -- on the self-hosted Windows runner that real `PATH`
        // genuinely has ROCm/Lemonade DLLs on it for other engine tests, which would
        // make the assertion below (after deleting `hipblas.dll` from `bin_dir`)
        // depend on whatever else happens to be installed there instead of on this
        // test's own scratch directory.
        let root = scratch_dir("rocm-backend-resolves");
        let bin_dir = root.join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(bin_dir.join("ggml-hip.dll"), b"x").unwrap();
        for shortname in ROCM_BACKEND_REQUIRED_LIBRARY_SHORTNAMES {
            fs::write(bin_dir.join(format!("{shortname}.dll")), b"x").unwrap();
        }
        let llama_server_binary = bin_dir.join("llama-server.exe");
        let env_vars = [("PATH", OsString::new())];

        assert!(rocm_backend_resolves_with_vars(
            &llama_server_binary,
            &env_vars
        ));

        fs::remove_file(bin_dir.join("hipblas.dll")).unwrap();
        assert!(!rocm_backend_resolves_with_vars(
            &llama_server_binary,
            &env_vars
        ));
    }

    #[test]
    fn windows_backend_resolves_requires_every_dll_present_across_search_dirs() {
        // Runs on every target (see windows_backend_resolves's cfg), so this --
        // unlike rocm_backend_resolves_requires_every_dll_present above -- also
        // exercises the DLL-presence verification on the ordinary Linux CI lane.
        let root = scratch_dir("windows-backend-resolves");
        let backend_dir = root.join("backend");
        let path_dir = root.join("path-entry");
        fs::create_dir_all(&backend_dir).unwrap();
        fs::create_dir_all(&path_dir).unwrap();
        fs::write(backend_dir.join("ggml-hip.dll"), b"x").unwrap();
        fs::write(backend_dir.join("amdhip64_7.dll"), b"x").unwrap();
        fs::write(path_dir.join("hipblas.dll"), b"x").unwrap();
        fs::write(path_dir.join("rocblas.dll"), b"x").unwrap();
        fs::write(path_dir.join("hsa-runtime64.dll"), b"x").unwrap();

        let search_dirs = [backend_dir.clone(), path_dir.clone()];
        assert!(windows_backend_resolves(&backend_dir, &search_dirs));

        fs::remove_file(path_dir.join("hipblas.dll")).unwrap();
        assert!(!windows_backend_resolves(&backend_dir, &search_dirs));
    }
}
