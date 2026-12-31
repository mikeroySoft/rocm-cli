// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Setup plans for the harnesses configured in YAML (Aider, Continue, OMP and
//! Hermes), and the YAML edits they share.

use super::{
    ConfigFileState, ConfigState, HermesDesired, LOCAL_CREDENTIAL, PlanPayload, SemanticChange,
    direct_result, push_change,
};
use crate::agents::ResolvedTarget;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;
use std::str::FromStr;
use yaml_edit::path::YamlPath;
use yaml_edit::{Mapping, MappingBuilder, SequenceBuilder, YamlFile};

pub(super) fn direct_aider_plan(
    state: &ConfigState,
    target: &ResolvedTarget,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let file = yaml_file(state)?;
    let root = file
        .document()
        .and_then(|document| document.as_mapping())
        .ok_or_else(|| anyhow::anyhow!("{} must contain a YAML mapping", state.path.display()))?;
    let mut changes = Vec::new();
    yaml_set_string(
        &root,
        "model",
        &format!("openai/{}", target.model),
        "model",
        &mut changes,
    );
    yaml_set_string(
        &root,
        "openai-api-base",
        &target.api_base,
        "openai-api-base",
        &mut changes,
    );
    yaml_set_string(
        &root,
        "openai-api-key",
        LOCAL_CREDENTIAL,
        "openai-api-key",
        &mut changes,
    );
    yaml_result(&file, changes)
}

pub(super) fn direct_continue_plan(
    state: &ConfigState,
    target: &ResolvedTarget,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let file = yaml_file(state)?;
    let root = file
        .document()
        .and_then(|document| document.as_mapping())
        .ok_or_else(|| anyhow::anyhow!("{} must contain a YAML mapping", state.path.display()))?;
    let mut changes = Vec::new();
    let mut found = false;
    if let Some(node) = root.get("models") {
        let models = node
            .as_sequence()
            .ok_or_else(|| anyhow::anyhow!("configuration setting models must be a YAML sequence"))?
            .clone();
        for entry in models.values() {
            let Some(mapping) = entry.as_mapping() else {
                continue;
            };
            if yaml_mapping_string(mapping, "name").as_deref() == Some("ROCm Local") {
                yaml_set_string(
                    mapping,
                    "provider",
                    "openai",
                    "models[ROCm Local].provider",
                    &mut changes,
                );
                yaml_set_string(
                    mapping,
                    "model",
                    &target.model,
                    "models[ROCm Local].model",
                    &mut changes,
                );
                yaml_set_string(
                    mapping,
                    "apiBase",
                    &target.api_base,
                    "models[ROCm Local].apiBase",
                    &mut changes,
                );
                yaml_set_string(
                    mapping,
                    "apiKey",
                    LOCAL_CREDENTIAL,
                    "models[ROCm Local].apiKey",
                    &mut changes,
                );
                found = true;
                break;
            }
        }
        if !found {
            changes.push(SemanticChange {
                setting: "models[ROCm Local]".to_owned(),
                old_value: None,
                new_value: "ROCm Local".to_owned(),
            });
            models.push(continue_model(target)?);
        }
    } else {
        changes.push(SemanticChange {
            setting: "models[ROCm Local]".to_owned(),
            old_value: None,
            new_value: "ROCm Local".to_owned(),
        });
        let models = SequenceBuilder::new()
            .item(continue_model(target)?)
            .build_document()
            .as_sequence()
            .context("the built model list is not a YAML sequence")?;
        root.set("models", models);
    }
    yaml_result(&file, changes)
}

fn continue_model(target: &ResolvedTarget) -> Result<Mapping> {
    MappingBuilder::new()
        .pair("name", "ROCm Local")
        .pair("provider", "openai")
        .pair("model", target.model.clone())
        .pair("apiBase", target.api_base.clone())
        .pair("apiKey", LOCAL_CREDENTIAL)
        .build_document()
        .as_mapping()
        .context("the built model entry is not a YAML mapping")
}

fn yaml_file(state: &ConfigState) -> Result<YamlFile> {
    yaml_file_at(&state.files, 0)
}

pub(super) fn yaml_file_at(files: &[ConfigFileState], file_index: usize) -> Result<YamlFile> {
    let file = &files[file_index];
    let text = file
        .snapshot
        .raw
        .as_deref()
        .map(std::str::from_utf8)
        .transpose()
        .with_context(|| format!("{} is not valid UTF-8", file.path.display()))?
        .unwrap_or("");
    if text.trim().is_empty() {
        let yaml = YamlFile::new();
        yaml.ensure_document();
        Ok(yaml)
    } else {
        parse_yaml(text, &file.path)
    }
}

pub(super) fn parse_yaml(text: &str, path: &Path) -> Result<YamlFile> {
    let file = YamlFile::from_str(text)
        .with_context(|| format!("failed to parse {} as YAML", path.display()))?;
    if file.documents().nth(1).is_some() {
        bail!(
            "failed to parse {} as YAML: input contains multiple YAML documents",
            path.display()
        );
    }
    Ok(file)
}

fn yaml_result(
    file: &YamlFile,
    changes: Vec<SemanticChange>,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let after = (!changes.is_empty()).then(|| file.to_string().into_bytes());
    Ok(direct_result(0, changes, after))
}

fn yaml_set_string(
    mapping: &Mapping,
    key: &str,
    desired: &str,
    setting: &str,
    changes: &mut Vec<SemanticChange>,
) {
    let old = yaml_mapping_string(mapping, key);
    if old.as_deref() == Some(desired) {
        return;
    }
    push_change(
        changes,
        setting,
        old.as_ref()
            .map(|value| Value::String(value.clone()))
            .as_ref(),
        &Value::String(desired.to_owned()),
    );
    mapping.set(key, desired);
}

pub(super) fn yaml_mapping_string(mapping: &Mapping, key: &str) -> Option<String> {
    mapping
        .get(key)
        .and_then(|node| node.as_scalar().map(yaml_edit::Scalar::as_string))
}

pub(super) fn yaml_path_string(file: &YamlFile, path: &str) -> Option<String> {
    file.document()?
        .get_path(path)
        .and_then(|node| node.as_scalar().map(yaml_edit::Scalar::as_string))
}

pub(super) fn direct_omp_plan(
    state: &ConfigState,
    target: &ResolvedTarget,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let models_file = yaml_file_at(&state.files, 0)?;
    let models_root = models_file
        .document()
        .and_then(|document| document.as_mapping())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{} must contain a YAML mapping",
                state.file(0).path.display()
            )
        })?;
    let mut changes = Vec::new();
    let models_after = if models_root.get("providers").is_none() {
        push_omp_provider_changes(&mut changes, target);
        Some(yaml_append_mapping_entry(
            &models_file,
            &models_root,
            omp_models(target)?,
        )?)
    } else {
        let providers = yaml_mapping(&models_root, "providers")?;
        if providers.get("rocm-local").is_none() {
            push_omp_provider_changes(&mut changes, target);
            Some(yaml_append_mapping_entry(
                &models_file,
                &providers,
                omp_provider(target)?.build().build(),
            )?)
        } else {
            let provider = yaml_mapping(&providers, "rocm-local")?;
            yaml_set_string(
                &provider,
                "baseUrl",
                &target.api_base,
                "providers.rocm-local.baseUrl",
                &mut changes,
            );
            yaml_set_string(
                &provider,
                "auth",
                "none",
                "providers.rocm-local.auth",
                &mut changes,
            );
            yaml_set_string(
                &provider,
                "api",
                "openai-completions",
                "providers.rocm-local.api",
                &mut changes,
            );
            let missing_entry = if let Some(node) = provider.get("models") {
                let models = node
                    .as_sequence()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "configuration setting providers.rocm-local.models must be a YAML sequence"
                        )
                    })?
                    .clone();
                let mut found = false;
                for entry in models.values() {
                    let Some(model) = entry.as_mapping() else {
                        continue;
                    };
                    if yaml_mapping_string(model, "id").as_deref() == Some(target.model.as_str()) {
                        yaml_set_string(
                            model,
                            "name",
                            &target.model,
                            "providers.rocm-local.models[].name",
                            &mut changes,
                        );
                        found = true;
                        break;
                    }
                }
                if found {
                    None
                } else {
                    if models.is_flow_style() {
                        bail!(
                            "configuration setting providers.rocm-local.models must use block YAML style"
                        );
                    }
                    changes.push(SemanticChange {
                        setting: "providers.rocm-local.models[].id".to_owned(),
                        old_value: None,
                        new_value: target.model.clone(),
                    });
                    let source = models_file.to_string();
                    let start = models.byte_range().start as usize;
                    if start > source.len() || !source.is_char_boundary(start) {
                        bail!("failed to locate YAML sequence insertion point");
                    }
                    let line_start = source[..start].rfind('\n').map_or(0, |index| index + 1);
                    let indent = source[line_start..]
                        .bytes()
                        .take_while(|byte| *byte == b' ')
                        .count();
                    let model = omp_model(target)?;
                    Some((
                        models.byte_range().end as usize,
                        SequenceBuilder::new().item(model).build().build(),
                        indent,
                    ))
                }
            } else {
                if provider.is_flow_style() {
                    bail!("configuration setting providers.rocm-local must use block YAML style");
                }
                changes.push(SemanticChange {
                    setting: "providers.rocm-local.models[].id".to_owned(),
                    old_value: None,
                    new_value: target.model.clone(),
                });
                let model = omp_model(target)?;
                Some((
                    provider.byte_range().end as usize,
                    MappingBuilder::new()
                        .sequence("models", |models| models.item(model))
                        .build()
                        .build(),
                    provider.detect_indentation_level(),
                ))
            };
            if changes.is_empty() {
                None
            } else if let Some((offset, entry, indent)) = missing_entry {
                Some(yaml_append_entry(&models_file, offset, entry, indent)?)
            } else {
                Some(models_file.to_string().into_bytes())
            }
        }
    };

    Ok(direct_result(0, changes, models_after))
}

pub(super) fn direct_omp_default_plan(
    state: &ConfigState,
    target: &ResolvedTarget,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let config_file = yaml_file_at(&state.files, 1)?;
    let config_root = config_file
        .document()
        .and_then(|document| document.as_mapping())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{} must contain a YAML mapping",
                state.file(1).path.display()
            )
        })?;
    let mut changes = Vec::new();
    let desired = format!("rocm-local/{}", target.model);
    let after = if config_root.get("modelRoles").is_none() {
        push_change(
            &mut changes,
            "modelRoles.default",
            None,
            &Value::String(desired.clone()),
        );
        Some(yaml_append_mapping_entry(
            &config_file,
            &config_root,
            MappingBuilder::new()
                .mapping("modelRoles", |roles| roles.pair("default", desired))
                .build()
                .build(),
        )?)
    } else {
        let roles = yaml_mapping(&config_root, "modelRoles")?;
        yaml_set_string(
            &roles,
            "default",
            &desired,
            "modelRoles.default",
            &mut changes,
        );
        (!changes.is_empty()).then(|| config_file.to_string().into_bytes())
    };
    Ok(direct_result(1, changes, after))
}

fn yaml_mapping(parent: &Mapping, key: &str) -> Result<Mapping> {
    parent
        .get(key)
        .and_then(|node| node.as_mapping().cloned())
        .ok_or_else(|| anyhow::anyhow!("configuration setting {key} must be a YAML mapping"))
}

fn push_omp_provider_changes(changes: &mut Vec<SemanticChange>, target: &ResolvedTarget) {
    for (setting, value) in [
        ("providers.rocm-local.baseUrl", target.api_base.as_str()),
        ("providers.rocm-local.auth", "none"),
        ("providers.rocm-local.api", "openai-completions"),
    ] {
        push_change(changes, setting, None, &Value::String(value.to_owned()));
    }
    changes.push(SemanticChange {
        setting: "providers.rocm-local.models[].id".to_owned(),
        old_value: None,
        new_value: target.model.clone(),
    });
}

fn yaml_append_mapping_entry(
    file: &YamlFile,
    parent: &Mapping,
    entry: YamlFile,
) -> Result<Vec<u8>> {
    if parent.is_flow_style() {
        bail!("configuration mapping must use block YAML style");
    }
    yaml_append_entry(
        file,
        parent.byte_range().end as usize,
        entry,
        parent.detect_indentation_level(),
    )
}

fn yaml_append_entry(
    file: &YamlFile,
    offset: usize,
    entry: YamlFile,
    indent: usize,
) -> Result<Vec<u8>> {
    let mut yaml = file.to_string();
    if offset > yaml.len() || !yaml.is_char_boundary(offset) {
        bail!("failed to locate YAML mapping insertion point");
    }
    let rendered = entry.to_string();
    let eol = if yaml.contains("\r\n") { "\r\n" } else { "\n" };
    let mut addition =
        String::with_capacity(rendered.len() + indent * rendered.lines().count() + eol.len() * 2);
    if offset > 0 && !yaml[..offset].ends_with('\n') {
        addition.push_str(eol);
    }
    let padding = " ".repeat(indent);
    for (index, line) in rendered.lines().enumerate() {
        if index > 0 {
            addition.push_str(eol);
        }
        addition.push_str(&padding);
        addition.push_str(line);
    }
    if offset == yaml.len() || !yaml[offset..].starts_with(eol) {
        addition.push_str(eol);
    }
    yaml.insert_str(offset, &addition);
    Ok(yaml.into_bytes())
}

fn omp_models(target: &ResolvedTarget) -> Result<YamlFile> {
    Ok(MappingBuilder::new()
        .mapping("providers", |providers| {
            providers.mapping("rocm-local", |provider| {
                provider
                    .pair("baseUrl", target.api_base.clone())
                    .pair("auth", "none")
                    .pair("api", "openai-completions")
                    .sequence("models", |models| {
                        models.mapping(|model| {
                            model
                                .pair("id", target.model.clone())
                                .pair("name", target.model.clone())
                        })
                    })
            })
        })
        .build()
        .build())
}

fn omp_provider(target: &ResolvedTarget) -> Result<MappingBuilder> {
    let model = omp_model(target)?;
    Ok(MappingBuilder::new().mapping("rocm-local", |provider| {
        provider
            .pair("baseUrl", target.api_base.clone())
            .pair("auth", "none")
            .pair("api", "openai-completions")
            .sequence("models", |models| models.item(model))
    }))
}

fn omp_model(target: &ResolvedTarget) -> Result<Mapping> {
    MappingBuilder::new()
        .pair("id", target.model.clone())
        .pair("name", target.model.clone())
        .build_document()
        .as_mapping()
        .ok_or_else(|| anyhow::anyhow!("failed to build OMP model mapping"))
}

pub(super) fn direct_hermes_plan(
    state: &ConfigState,
    target: &ResolvedTarget,
) -> Result<(Vec<SemanticChange>, PlanPayload)> {
    let file = yaml_file(state)?;
    let root = file
        .document()
        .and_then(|document| document.as_mapping())
        .ok_or_else(|| anyhow::anyhow!("{} must contain a YAML mapping", state.path.display()))?;
    let model = if let Some(node) = root.get("model") {
        node.as_mapping()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("configuration setting model must be a YAML mapping"))?
    } else {
        let empty = MappingBuilder::new()
            .build_document()
            .as_mapping()
            .context("the built model setting is not a YAML mapping")?;
        root.set("model", empty);
        root.get("model")
            .and_then(|node| node.as_mapping().cloned())
            .context("the inserted model setting is not a YAML mapping")?
    };
    let desired = HermesDesired::new(target);
    let mut changes = Vec::new();
    for (setting, value) in desired.settings() {
        yaml_set_string(
            &model,
            setting.rsplit('.').next().unwrap_or(setting),
            value,
            setting,
            &mut changes,
        );
    }
    yaml_result(&file, changes)
}
