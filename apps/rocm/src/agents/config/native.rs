// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Setup plans that go through a harness's own `config set` command (Hermes and
//! OpenClaw), and running them.

use super::yaml::{parse_yaml, yaml_path_string};
use super::{
    AppliedConfig, ConfigPlan, ConfigState, HermesDesired, NativeInvocation, NativePlan,
    OpenClawDesired, PlanPayload, SemanticChange, json_at, parse_json_value, push_change,
};
use crate::agents::transaction::{self, Rollback};
use crate::agents::{AgentHarness, ResolvedTarget, VersionInfo};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::env;
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(super) fn native_hermes_plan(
    state: &ConfigState,
    version: &VersionInfo,
    target: &ResolvedTarget,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let executable = native_executable(version, AgentHarness::Hermes)?;
    let desired = HermesDesired::new(target);
    let mut changes = Vec::new();
    for (setting, value) in desired.settings() {
        native_change(
            &mut changes,
            setting,
            yaml_raw_string(state, setting)?,
            value,
        );
    }
    let invocations = if changes.is_empty() {
        Vec::new()
    } else {
        desired
            .settings()
            .into_iter()
            .map(|(setting, value)| native_set(setting, value))
            .collect()
    };
    let payload = if changes.is_empty() {
        PlanPayload::None
    } else {
        PlanPayload::Native(NativePlan {
            executable,
            invocations,
        })
    };
    Ok((changes, payload))
}

pub(super) fn native_openclaw_plan(
    state: &ConfigState,
    version: &VersionInfo,
    target: &ResolvedTarget,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let executable = native_executable(version, AgentHarness::OpenClaw)?;
    let desired = OpenClawDesired::new(target);
    let file = state.file(0);
    let value = file
        .snapshot
        .raw
        .as_deref()
        .map(std::str::from_utf8)
        .transpose()
        .with_context(|| format!("{} is not valid UTF-8", file.path.display()))?
        .map(|text| parse_json_value(text, &file.path))
        .transpose()?
        .unwrap_or_else(|| json!({}));
    let mut changes = Vec::new();
    native_json_change(
        &mut changes,
        "models.mode",
        json_at(&value, &["models", "mode"]),
        desired.mode,
    );
    native_json_change(
        &mut changes,
        "models.providers.rocm-local.baseUrl",
        json_at(
            &value,
            &["models", "providers", desired.provider, "baseUrl"],
        ),
        desired.base_url,
    );
    native_json_change(
        &mut changes,
        "models.providers.rocm-local.apiKey",
        json_at(&value, &["models", "providers", desired.provider, "apiKey"]),
        desired.api_key,
    );
    native_json_change(
        &mut changes,
        "models.providers.rocm-local.api",
        json_at(&value, &["models", "providers", desired.provider, "api"]),
        desired.api,
    );
    native_json_change(
        &mut changes,
        "agents.defaults.model.primary",
        json_at(&value, &["agents", "defaults", "model", "primary"]),
        &desired.primary,
    );
    let mut provider_models = json_at(&value, &["models", "providers", desired.provider, "models"])
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(model) = provider_models
        .iter_mut()
        .find(|model| model.get("id").and_then(Value::as_str) == Some(desired.model))
    {
        let desired_name = Value::String(desired.model.to_owned());
        if model.get("name") != Some(&desired_name) {
            push_change(
                &mut changes,
                "models.providers.rocm-local.models[].name",
                model.get("name"),
                &desired_name,
            );
            let object = model.as_object_mut().ok_or_else(|| {
                anyhow::anyhow!("OpenClaw rocm-local model entry must be an object")
            })?;
            object.insert("name".to_owned(), desired_name);
        }
    } else {
        changes.push(SemanticChange {
            setting: "models.providers.rocm-local.models[]".to_owned(),
            old_value: None,
            new_value: desired.model.to_owned(),
        });
        provider_models.push(json!({ "id": desired.model, "name": desired.model }));
    }
    if changes.is_empty() {
        return Ok((changes, PlanPayload::None));
    }
    let patch = desired.patch(provider_models);
    let invocation = NativeInvocation {
        arguments: vec![
            OsString::from("config"),
            OsString::from("patch"),
            OsString::from("--stdin"),
        ],
        stdin: Some(
            serde_json::to_vec(&patch).context("failed to encode OpenClaw configuration patch")?,
        ),
    };
    Ok((
        changes,
        PlanPayload::Native(NativePlan {
            executable,
            invocations: vec![invocation],
        }),
    ))
}

fn native_executable(version: &VersionInfo, harness: AgentHarness) -> Result<PathBuf> {
    version.executable.clone().ok_or_else(|| anyhow::anyhow!(
        "{} setup requires the installed {} executable because its validated native configuration command is the only supported write surface",
        harness.canonical_name(), harness.executable()
    ))
}

pub(super) fn refuse_managed_direct(harness: AgentHarness, variable: &str) -> Result<()> {
    if env::var_os(variable).is_some() {
        bail!(
            "refusing direct {} configuration because {variable} marks the environment as managed/declarative; install {} and rerun setup so its native configuration policy can be enforced",
            harness.canonical_name(),
            harness.executable()
        );
    }
    Ok(())
}

fn native_set(setting: &str, value: &str) -> NativeInvocation {
    NativeInvocation {
        arguments: ["config", "set", setting, value]
            .into_iter()
            .map(OsString::from)
            .collect(),
        stdin: None,
    }
}

fn yaml_raw_string(state: &ConfigState, path: &str) -> Result<Option<String>> {
    let file = state.file(0);
    let Some(raw) = file.snapshot.raw.as_deref() else {
        return Ok(None);
    };
    let text = std::str::from_utf8(raw)
        .with_context(|| format!("{} is not valid UTF-8", file.path.display()))?;
    Ok(yaml_path_string(&parse_yaml(text, &file.path)?, path))
}

fn native_change(
    changes: &mut Vec<SemanticChange>,
    setting: &str,
    old: Option<String>,
    desired: &str,
) {
    if old.as_deref() != Some(desired) {
        push_change(
            changes,
            setting,
            old.as_ref()
                .map(|value| Value::String(value.clone()))
                .as_ref(),
            &Value::String(desired.to_owned()),
        );
    }
}

fn native_json_change(
    changes: &mut Vec<SemanticChange>,
    setting: &str,
    old: Option<&Value>,
    desired: &str,
) {
    let desired = Value::String(desired.to_owned());
    if old != Some(&desired) {
        push_change(changes, setting, old, &desired);
    }
}

pub(super) fn apply_native(plan: &ConfigPlan, native: &NativePlan) -> Result<AppliedConfig> {
    let file = plan.state.file(0);
    for invocation in &native.invocations {
        if let Err(error) = run_native(&native.executable, invocation) {
            let _ = transaction::restore_if_changed(&file.path, &file.snapshot);
            return Err(error);
        }
    }
    transaction::reject_symlink(&file.path)?;
    let after = transaction::read_optional(&file.path)?;
    Ok(AppliedConfig {
        changed: true,
        rollbacks: vec![Rollback::new(
            file.path.clone(),
            file.snapshot.clone(),
            after,
        )],
    })
}

fn run_native(executable: &Path, invocation: &NativeInvocation) -> Result<()> {
    let mut command = Command::new(executable);
    command
        .args(&invocation.arguments)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if invocation.stdin.is_some() {
        command.stdin(Stdio::piped());
    } else {
        command.stdin(Stdio::null());
    }
    let mut child = command
        .spawn()
        .with_context(|| format!("failed to run {}", executable.display()))?;
    if let Some(input) = &invocation.stdin {
        child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("failed to open native configuration command input"))?
            .write_all(input)
            .context("failed to send native configuration patch")?;
    }
    let output = child
        .wait_with_output()
        .context("failed to wait for native configuration command")?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !stderr.is_empty() {
        bail!(stderr)
    }
    if !stdout.is_empty() {
        bail!(stdout)
    }
    bail!("native configuration command exited with {}", output.status)
}
