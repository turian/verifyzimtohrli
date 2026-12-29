#![forbid(unsafe_code)]
//! Fast offline integration tests for the `autograd-edges-claims` and
//! `metric-state-claims` verifier binaries (<100 ms in `ci.yml`).
//!
//! Tracked in <https://github.com/turian/verifyzimtohrli/issues/398>.

mod support;

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};
use support::Scratch;
use verifyzimtohrli::json::parse_unique_str;

const AUTOGRAD_BIN: &str = env!("CARGO_BIN_EXE_autograd-edges-claims");
const METRIC_STATE_BIN: &str = env!("CARGO_BIN_EXE_metric-state-claims");

fn run_with_stdin(bin: &str, args: &[&str], stdin_bytes: &[u8]) -> std::process::Output {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn verifier binary");
    child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(stdin_bytes)
        .expect("write stdin");
    child.wait_with_output().expect("wait for verifier binary")
}

#[test]
fn autograd_edges_and_metric_state_controls_pass_fast() {
    let out_ag = Command::new(AUTOGRAD_BIN)
        .arg("--controls")
        .output()
        .expect("run autograd-edges-claims --controls");
    assert!(
        out_ag.status.success(),
        "autograd-edges-claims --controls failed: {}",
        String::from_utf8_lossy(&out_ag.stderr)
    );
    assert!(out_ag.stderr.is_empty());
    let ag_stdout = String::from_utf8_lossy(&out_ag.stdout);
    assert!(
        ag_stdout.contains("8 positive controls, 55 planted negative controls"),
        "unexpected stdout: {ag_stdout}"
    );

    let out_ms = Command::new(METRIC_STATE_BIN)
        .arg("--controls")
        .output()
        .expect("run metric-state-claims --controls");
    assert!(
        out_ms.status.success(),
        "metric-state-claims --controls failed: {}",
        String::from_utf8_lossy(&out_ms.stderr)
    );
    assert!(out_ms.stderr.is_empty());
    let ms_stdout = String::from_utf8_lossy(&out_ms.stdout);
    assert!(
        ms_stdout.contains("15 positive controls, 110 planted negative controls"),
        "unexpected stdout: {ms_stdout}"
    );
}

#[test]
fn inputs_subcommands_emit_canonical_unique_key_recipes() {
    let ag_out = Command::new(AUTOGRAD_BIN)
        .arg("inputs")
        .output()
        .expect("run autograd-edges-claims inputs");
    assert!(ag_out.status.success());
    assert!(ag_out.stderr.is_empty());
    let ag_recipe = parse_unique_str(std::str::from_utf8(&ag_out.stdout).unwrap())
        .expect("autograd recipe must be valid unique-key JSON");
    assert_eq!(ag_recipe["schema"], "autograd-edges-recipe-v1");
    assert_eq!(ag_recipe["cases"].as_array().unwrap().len(), 28);

    let ms_out = Command::new(METRIC_STATE_BIN)
        .arg("inputs")
        .output()
        .expect("run metric-state-claims inputs");
    assert!(ms_out.status.success());
    assert!(ms_out.stderr.is_empty());
    let ms_recipe = parse_unique_str(std::str::from_utf8(&ms_out.stdout).unwrap())
        .expect("metric-state recipe must be valid unique-key JSON");
    assert_eq!(ms_recipe["schema"], "metric-state-recipe-v1");
    assert_eq!(ms_recipe["cases"].as_array().unwrap().len(), 3);

    let ms_v2_out = Command::new(METRIC_STATE_BIN)
        .args(["inputs", "--contract", "v2"])
        .output()
        .expect("run metric-state-claims inputs --contract v2");
    assert!(ms_v2_out.status.success());
    assert!(ms_v2_out.stderr.is_empty());
    let ms_v2_recipe = parse_unique_str(std::str::from_utf8(&ms_v2_out.stdout).unwrap())
        .expect("metric-state v2 recipe must be valid unique-key JSON");
    assert_eq!(ms_v2_recipe["schema"], "metric-state-recipe-v2");
    assert_eq!(
        ms_v2_recipe["merge_state_validation"]["cases"]
            .as_array()
            .unwrap()
            .len(),
        14
    );
    let acc = &ms_v2_recipe["checked_accumulation"];
    let doubling = &acc["self_merge_63x_doubling_overflow"];
    assert_eq!(doubling["seed_state"]["update_count"], 1);
    assert_eq!(doubling["populate_compute_cache_before_last_merge"], true);
    assert_eq!(
        acc["inconsistent_positive_sum_zero_total"]["compute_order"],
        "fresh_instance_per_operation_snapshot_before_compute"
    );
    assert_eq!(
        ms_v2_recipe["metric_collection_grouping"]["grouped_control"],
        true
    );
    assert!(ms_v2_recipe["strict_load_atomicity"].is_object());
    assert_eq!(
        ms_v2_recipe["metric_collection_grouping"]["compute_groups"],
        false
    );
}

#[test]
fn check_cli_rejects_tampered_installation_helper_and_missing_provenance() {
    let scratch = Scratch::new();
    let dir = &scratch.0;

    // Create dummy observer + tampered sibling installation.py.
    let observer = dir.join("observer.py");
    let tampered_helper = dir.join("installation.py");
    fs::write(&observer, b"# synthetic observer\n").unwrap();
    fs::write(&tampered_helper, b"# tampered installation helper\n").unwrap();

    // Minimal structurally valid metric-state observation header with pinned 0.9.3 digests
    // so provenance check reaches the tampered sibling installation.py digest comparison.
    let ms_obs = r#"{"schema":"metric-state-observation-v1","recipe_sha256":"3c74cca528ebcc7387aad55ae3d1f72e71c3734f556dcb5e7be8e0be3898f811","torchzimtohrli_version":"0.9.3","torch_version":"2.14.1+cpu","torchmetrics_version":"1.9.0","python_version":"3.13.18","metric_module_sha256":"a044bb952c9cb0d903f17f3bd1e59df09dd489149f8492fce5852e660fa2eeb4","cases":[]}"#;

    // 1. Tampered sibling installation.py rejected when passing --observer-sha256 + --installation-helper.
    let res = run_with_stdin(
        METRIC_STATE_BIN,
        &[
            "check",
            "--wheel-sha256",
            "534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c",
            "--observer-sha256",
            "404b13d752766a28a11bc5b9bd4a663b4a31c7b03c9c4504c99abfab94e6eed7",
            "--installation-helper",
            tampered_helper.to_str().unwrap(),
        ],
        ms_obs.as_bytes(),
    );
    assert!(!res.status.success());
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        stderr.contains("installation helper sha256 mismatch"),
        "expected tampered installation helper error, got: {stderr}"
    );

    // 2. Missing CLI provenance rejected under default PinnedRelease mode.
    let res_missing = run_with_stdin(METRIC_STATE_BIN, &["check"], ms_obs.as_bytes());
    assert!(!res_missing.status.success());
    let stderr_missing = String::from_utf8_lossy(&res_missing.stderr);
    assert!(
        stderr_missing.contains("missing CLI wheel_sha256"),
        "expected missing CLI provenance error, got: {stderr_missing}"
    );

    // 3. Auto-discovered tampered sibling installation.py beside observer rejected by autograd-edges-claims.
    let ag_recipe_out = Command::new(AUTOGRAD_BIN).arg("inputs").output().unwrap();
    let ag_recipe_sha = {
        use sha2::{Digest, Sha256};
        use verifyzimtohrli::hex::to_hex;
        to_hex(Sha256::digest(&ag_recipe_out.stdout))
    };
    let ag_obs = format!(
        r#"{{"schema":"autograd-edges-observation-v1","recipe_sha256":"{ag_recipe_sha}","python":"3.13.18","torch":"2.14.1+cpu","torchzimtohrli_version":"0.9.4","results":[]}}"#
    );
    let res_ag = run_with_stdin(
        AUTOGRAD_BIN,
        &[
            "check",
            "--wheel-sha256",
            "3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1",
            "--observer",
            observer.to_str().unwrap(),
        ],
        ag_obs.as_bytes(),
    );
    assert!(!res_ag.status.success());
    let stderr_ag = String::from_utf8_lossy(&res_ag.stderr);
    assert!(
        stderr_ag.contains("installation helper sha256 mismatch"),
        "expected tampered sibling installation.py rejection, got: {stderr_ag}"
    );

    // 4. Duplicate JSON key rejected before reaching case verification.
    let dup = ag_obs.replacen(
        r#""schema":"#,
        r#""schema":"autograd-edges-observation-v1","schema":"#,
        1,
    );
    let res_dup = run_with_stdin(
        AUTOGRAD_BIN,
        &["check", "--allow-candidate-pins"],
        dup.as_bytes(),
    );
    assert!(!res_dup.status.success());
    let stderr_dup = String::from_utf8_lossy(&res_dup.stderr);
    assert!(
        stderr_dup.contains("duplicate JSON key"),
        "expected duplicate JSON key rejection, got: {stderr_dup}"
    );
}
