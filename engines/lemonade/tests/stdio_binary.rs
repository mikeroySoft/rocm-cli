// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm-engine-lemonade stdio` binary, end to end: what it reads on stdin goes
//! through the shared request reader, so a request it cannot serve, or input
//! that is not a request, is answered with an error envelope on stdout and a
//! clean exit. Also what it answers from the files under its app roots.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration-test crate: its helpers sit outside `#[test]` fns, and a failure must fail the test"
)]

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

use rocm_core::test_scratch::TestRoot;
use rocm_engine_protocol::{DEFAULT_LOG_TAIL_LINES, ENGINE_PROTOCOL_VERSION};
use serde_json::{Value, json};

/// Run `rocm-engine-lemonade stdio` with `request` on stdin, on scratch app roots,
/// and return its exit status and the error code of the envelope it printed.
fn answer(label: &str, request: &str) -> (Option<i32>, String) {
    let root = std::env::temp_dir().join(format!(
        "rocm-engine-lemonade-stdio-{label}-{}",
        std::process::id()
    ));
    let (status, envelope) = answer_in(&root, label, request);
    let _ = std::fs::remove_dir_all(&root);
    let code = envelope["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    (status, code)
}

/// Run `rocm-engine-lemonade stdio` with `request` on stdin and its app roots under
/// `root`, and return its exit status and the envelope it printed.
fn answer_in(root: &Path, label: &str, request: &str) -> (Option<i32>, Value) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_rocm-engine-lemonade"))
        .arg("stdio")
        .env("ROCM_CLI_CONFIG_DIR", root.join("config"))
        .env("ROCM_CLI_DATA_DIR", root.join("data"))
        .env("ROCM_CLI_CACHE_DIR", root.join("cache"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the engine binary");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(request.as_bytes())
        .expect("write the request");
    let output = child
        .wait_with_output()
        .expect("wait for the engine binary");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let envelope = serde_json::from_str(&stdout).unwrap_or_else(|error| {
        panic!(
            "{label}: no envelope on stdout ({error}): {stdout:?}; stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    (output.status.code(), envelope)
}

/// The data of the successful answer to `method` with `payload`.
fn data_in(root: &Path, method: &str, payload: &Value) -> Value {
    let request = json!({
        "protocol_version": ENGINE_PROTOCOL_VERSION,
        "method": method,
        "payload": payload,
    });
    let (_, envelope) = answer_in(root, method, &request.to_string());
    assert_eq!(envelope["ok"], true, "{envelope}");
    envelope["data"].clone()
}

#[test]
fn a_logs_request_without_tail_lines_gets_the_protocols_default_from_the_end() {
    let root = TestRoot::new("rocm-engine-lemonade-logs");
    let logs = root.path().join("data/engines/lemonade/logs");
    std::fs::create_dir_all(&logs).unwrap();
    let lines: Vec<String> = (0..DEFAULT_LOG_TAIL_LINES * 3)
        .map(|n| format!("line {n}"))
        .collect();
    std::fs::write(logs.join("svc.log"), lines.join("\n") + "\n").unwrap();

    let data = data_in(root.path(), "logs", &json!({ "service_id": "svc" }));

    assert_eq!(
        data["recent_lines"],
        json!(lines[lines.len() - DEFAULT_LOG_TAIL_LINES..])
    );
}

/// The embeddable without a GPU `llama-server` cannot serve, so it is not reported as
/// installed: `rocm serve` installs an engine that says it is not.
#[test]
fn detect_reports_installed_only_with_a_llama_server_for_the_selected_backend() {
    const MISSING: &str =
        "Lemonade's managed GPU llama.cpp backend is missing; run `rocm engines install lemonade`";
    let root = TestRoot::new("rocm-engine-lemonade-detect");
    let runtime = root.path().join("runtime");
    let manifests = root.path().join("data/engines/lemonade/manifests");
    std::fs::create_dir_all(&runtime).unwrap();
    std::fs::create_dir_all(&manifests).unwrap();
    std::fs::write(runtime.join("lemond"), b"").unwrap();
    std::fs::write(
        manifests.join("runtime.json"),
        json!({
            "env_id": "lemonade-test",
            "version": "0.0.0",
            "runtime_dir": runtime,
            "lemond": runtime.join("lemond"),
            "lemonade": runtime.join("lemonade"),
            "backend_recipe": "llamacpp",
            "backend_name": "rocm",
            "installed_at_unix_ms": 0,
        })
        .to_string(),
    )
    .unwrap();
    let detect = || data_in(root.path(), "detect", &json!({}));
    let says_missing = |data: &Value| data["notes"].as_array().unwrap().contains(&json!(MISSING));

    let without = detect();
    assert_eq!(without["installed"], false, "{without}");
    assert!(says_missing(&without), "{without}");

    let build = runtime.join("bin/llamacpp/rocm-stable/build");
    std::fs::create_dir_all(&build).unwrap();
    let server = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    std::fs::write(build.join(server), b"").unwrap();
    let with = detect();
    assert_eq!(with["installed"], true, "{with}");
    assert!(!says_missing(&with), "{with}");
}

#[test]
fn the_stdio_binary_answers_requests_it_cannot_serve() {
    assert_eq!(
        answer(
            "incompatible",
            r#"{"protocol_version":"9.0.0","method":"frobnicate","payload":{}}"#
        ),
        (Some(0), "incompatible_protocol".to_owned())
    );
    assert_eq!(
        answer("garbage", "this is not a request"),
        (Some(0), "invalid_request".to_owned())
    );
}
