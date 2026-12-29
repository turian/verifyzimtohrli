//! Exercise the offline reader on constructed observations and a pinned wheel run.
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;
use verifyzimtohrli::hex::to_hex;

const PIN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn observation() -> Value {
    // Independent SHA-256 of 384 little-endian f32 zeros, then the same buffer
    // with only word 256 set to 1. Predictions are explicit, outside the walker.
    let row = |case: &str, digest: &str, axial: f64| {
        json!({
            "case": case, "shape": [3,128], "reference_sha256": digest, "estimate_sha256": digest,
            "path": [[0,0],[1,1],[2,2]], "diagnostic_path": [[0,0],[1,1],[2,2]],
            "length": 3, "terminal": [2,2], "successors": [0.0,axial,axial],
            "similarity": 1.0, "distance": 0.0
        })
    };
    let inventory: Vec<Value> =
        serde_json::from_str(include_str!("../fixtures/synthetic/v1.json")).unwrap();
    let first = inventory
        .iter()
        .find(|item| item["id"] == "first-31")
        .unwrap();
    json!({
        "schema": "installed-tie-v1", "version": "0.9.0", "device": "cpu",
        "python": "3.12.10", "torch": "2.14.1+cpu",
        "module": "torchzimtohrli/_alignment.py", "module_sha256": PIN,
        "rows": [
            row("zero-features-3x128", "80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca", 0.0),
            row("unique-features-3x128", "d3f1231fb5562f3f78838e1bdfb32a1686d8d0e69b34998ae4e3ee0a67e11f05", 1.0)
        ],
        "waveform": {
            "case": "first-31", "sample_rate": 48000,
            "reference_sha256": first["reference_sha256"], "estimate_sha256": first["estimate_sha256"],
            // Arbitrary equal values exercise consistency, with no waveform prediction.
            "public_distance": 0.25, "diagnostic_distance": 0.25
        }
    })
}

fn check_bytes(input: &[u8], code: i32, verdict: &str) -> Value {
    check_module(input, PIN, code, verdict)
}

fn check_module(input: &[u8], module: &str, code: i32, verdict: &str) -> Value {
    let dir = Scratch::new();
    let file = dir.0.join("observation.json");
    fs::write(&file, input).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_tie"))
        .current_dir(&dir.0)
        .arg(module)
        .arg(file)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["verdict"], verdict, "{report}");
    assert_eq!(report["qualified"], false, "{report}");
    assert_eq!(report["benchmark_pairs"], 0);
    if verdict != "BLOCKED" {
        assert_eq!(report["module_sha256"], module);
        assert_eq!(
            report["observation_sha256"],
            to_hex(Sha256::digest(input))
        );
    }
    report
}

fn check(input: &Value, code: i32, verdict: &str) -> Value {
    check_bytes(&serde_json::to_vec(input).unwrap(), code, verdict)
}

fn axial_first() -> Value {
    let mut changed = observation();
    let tie = &mut changed["rows"][0];
    tie["path"][2] = json!([2, 1]);
    tie["diagnostic_path"][2] = json!([2, 1]);
    tie["terminal"] = json!([2, 1]);
    changed
}

#[test]
fn same_zero_distance_wrong_walk_then_restore() {
    let original = observation();
    let pass = check(&original, 0, "PASS");
    assert_eq!(pass["scope"], "supplied-features");
    assert_eq!(pass["rows"], 2);
    assert_eq!(pass["features"], original["rows"]);
    assert_eq!(pass["waveform"], "first-31");
    assert_eq!(pass["waveform_consistent"], true);
    assert_eq!(
        pass["public_distance"],
        original["waveform"]["public_distance"]
    );
    assert_eq!(pass["diagnostic_distance"], pass["public_distance"]);

    let changed = axial_first();
    let fail = check(&changed, 1, "FAIL");
    assert_eq!(fail["case"], "zero-features-3x128");
    assert_eq!(fail["field"], "path");
    assert_eq!(fail["index"], 2);
    assert_eq!(fail["expected"], json!([2, 2]));
    assert_eq!(fail["actual"], json!([2, 1]));
    assert_eq!(fail["only_tie_change"], true);
    assert_eq!(fail["features"], changed["rows"]);
    assert_eq!(fail["public_distance"], pass["public_distance"]);
    assert_eq!(check(&original, 0, "PASS"), pass);
}

#[test]
fn clipped_padded_and_disagreeing_walks_retain_the_first_difference() {
    for (field, path, index, expected, actual) in [
        (
            "path",
            json!([[0, 0], [1, 1]]),
            2,
            json!([2, 2]),
            Value::Null,
        ),
        (
            "path",
            json!([[0, 0], [1, 1], [2, 2], [2, 2]]),
            3,
            Value::Null,
            json!([2, 2]),
        ),
        (
            "diagnostic_path",
            json!([[0, 0], [1, 1], [2, 1]]),
            2,
            json!([2, 2]),
            json!([2, 1]),
        ),
    ] {
        let mut bad = observation();
        bad["rows"][0][field] = path;
        let fail = check(&bad, 1, "FAIL");
        assert_eq!(fail["field"], field);
        assert_eq!(fail["index"], index);
        assert_eq!(fail.get("expected"), Some(&expected));
        assert_eq!(fail.get("actual"), Some(&actual));
        assert_eq!(fail["only_tie_change"], false);
    }
}

#[test]
fn other_faults_cannot_certify_the_predicted_mutation() {
    for (pointer, value, field) in [
        ("/rows/0/length", json!(2), "length"),
        ("/rows/1/path/2", json!([2, 1]), "path"),
        ("/rows/1/terminal", json!([2, 1]), "terminal"),
        ("/rows/1/successors/1", json!(0.0), "successors"),
        ("/rows/0/similarity", json!(0.99), "similarity"),
        ("/rows/0/distance", json!(f64::EPSILON), "distance"),
        ("/rows/0/distance", json!(-0.0), "distance"),
        (
            "/waveform/diagnostic_distance",
            json!(0.5),
            "diagnostic_distance",
        ),
    ] {
        for (mut input, first_field) in [(observation(), field), (axial_first(), "path")] {
            *input.pointer_mut(pointer).unwrap() = value.clone();
            let fail = check(&input, 1, "FAIL");
            assert_eq!(fail["field"], first_field);
            assert_eq!(fail["only_tie_change"], false);
        }
    }
}

#[test]
fn waveform_zeros_must_agree_in_sign() {
    let mut input = observation();
    input["waveform"]["public_distance"] = json!(0.0);
    input["waveform"]["diagnostic_distance"] = json!(0.0);
    check(&input, 0, "PASS");
    input["waveform"]["diagnostic_distance"] = json!(-0.0);
    let fail = check(&input, 1, "FAIL");
    assert_eq!(fail["field"], "diagnostic_distance");
    assert_eq!(fail["waveform_consistent"], false);
}

#[test]
fn absent_or_unbound_evidence_blocks_even_a_plausible_tie_failure() {
    let original = axial_first();
    for pointer in ["", "/rows/0", "/waveform"] {
        for key in original
            .pointer(pointer)
            .unwrap()
            .as_object()
            .unwrap()
            .keys()
        {
            let mut bad = original.clone();
            bad.pointer_mut(pointer)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(key);
            check(&bad, 2, "BLOCKED");
        }
    }
    let rows = &original["rows"];
    for (pointer, replacement) in [
        ("/rows", json!([rows[0]])),
        ("/rows", json!([rows[0], rows[0]])),
        ("/rows", json!([rows[1], rows[0]])),
        ("/rows", json!([rows[0], rows[1], rows[1]])),
        ("/rows/0/shape", json!([128, 3])),
        ("/rows/0/path/2", json!([2])),
        ("/rows/1/successors", json!([0.0, 1.0])),
        (
            "/rows/1/reference_sha256",
            rows[0]["reference_sha256"].clone(),
        ),
        ("/waveform/estimate_sha256", json!(PIN)),
        ("/waveform/public_distance", json!(1.01)),
        ("/module_sha256", json!("a".repeat(64))),
        ("/module", json!("checkout/torchzimtohrli/_alignment.py")),
        ("/device", json!("cuda")),
        // `str::trim` keeps a byte order mark, which nobody can see.
        ("/python", json!("\u{feff}")),
        ("/torch", json!("\u{feff}")),
        ("/schema", json!("installed-tie-v0")),
        ("/version", json!("0.9.11")),
        ("/version", json!("0.9.10rc1")),
        ("/version", json!("0.9.9rc1")),
        ("/version", json!("0.9.8")),
        ("/version", json!("0.9.8rc1")),
        ("/version", json!("0.9.7rc1")),
        ("/version", json!("0.9.6rc1")),
        ("/version", json!("0.9.5rc1")),
        ("/version", json!("0.0.0")),
        ("/version", json!("0.9.4rc1")),
        ("/version", json!("0.9.3rc1")),
        ("/version", json!("0.9.2rc1")),
        ("/version", json!("0.9.1rc1")),
    ] {
        let mut bad = original.clone();
        *bad.pointer_mut(pointer).unwrap() = replacement;
        check(&bad, 2, "BLOCKED");
    }
    let encoded = original.to_string();
    check_bytes(&encoded.as_bytes()[1..], 2, "BLOCKED");
    for extra in [r#""device":"cpu""#, r#""expected":"PASS""#] {
        let duplicate_or_unknown = format!("{{{extra},{}", &encoded[1..]);
        check_bytes(duplicate_or_unknown.as_bytes(), 2, "BLOCKED");
    }
}

#[test]
fn installed_wheel_wrong_move_and_restoration() {
    // Pin the public log excerpt separately from the Rust model's predictions.
    let data = include_str!("../fixtures/installed-tie.jsonl");
    assert_eq!(
        to_hex(Sha256::digest(data.as_bytes())),
        "967607b99d34224e638ad11ad50e9ebb1d7f955c4e653907de1a9f4d2753f6c4"
    );
    let records: Vec<Value> = data
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let [original, changed, restored] = records.as_slice() else {
        panic!("expected exactly three runs")
    };
    let mut reports = Vec::new();
    for (record, run, archive, module, code, verdict) in [
        (
            original,
            "original",
            "1dce24da11d7160866fc3a113a036914d10523717c1a7b417d8cfc25b0db2d3f",
            "909fb2a0edb8cb3c1168d70e925fb0448741fbaf3845134546056e8fad0e1f99",
            0,
            "PASS",
        ),
        (
            changed,
            "changed",
            "f52eec0b4b0815f83ad11a4748ff70181e2abaa908c086502db555ac04a5ced0",
            "7d73432e8e457ee1c92a645a9111ca845b28f2b71680f3aaf90270b01399f3ad",
            1,
            "FAIL",
        ),
        (
            restored,
            "restored",
            "1dce24da11d7160866fc3a113a036914d10523717c1a7b417d8cfc25b0db2d3f",
            "909fb2a0edb8cb3c1168d70e925fb0448741fbaf3845134546056e8fad0e1f99",
            0,
            "PASS",
        ),
    ] {
        assert_eq!(record["run"], run);
        assert_eq!(record["archive_sha256"], archive);
        assert_eq!(record["commit"], "28d4adfa007c2724af8b46ee39d71267cd45f1c0");
        assert_eq!(
            record["archive_name"],
            "torchzimtohrli-0.9.0-py3-none-any.whl"
        );
        let obs = &record["observation"];
        assert_eq!(obs["waveform"], original["observation"]["waveform"]);
        assert_eq!(obs["python"], "3.13.18");
        assert_eq!(obs["torch"], "2.14.1+cpu");
        reports.push(check_module(
            &serde_json::to_vec(obs).unwrap(),
            module,
            code,
            verdict,
        ));
    }
    assert_eq!(reports[0], reports[2]);
    let wrong = &reports[1];
    assert_eq!(wrong["only_tie_change"], true);
    assert_eq!(wrong["case"], "zero-features-3x128");
    assert_eq!(wrong["field"], "path");
    assert_eq!(wrong["index"], 2);
    assert_eq!(wrong["expected"], json!([2, 2]));
    assert_eq!(wrong["actual"], json!([2, 1]));
    assert_eq!(wrong["public_distance"], reports[0]["public_distance"]);
}

#[test]
fn accepts_0_9_1_through_0_9_7_and_0_9_9_and_0_9_10_and_rejects_unlisted_versions() {
    for version in [
        "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.9", "0.9.10",
    ] {
        let mut original = observation();
        original["version"] = json!(version);
        let pass = check(&original, 0, "PASS");
        assert_eq!(pass["scope"], "supplied-features");
        assert_eq!(pass["rows"], 2);
        assert_eq!(pass["waveform_consistent"], true);

        let mut changed = axial_first();
        changed["version"] = json!(version);
        let fail = check(&changed, 1, "FAIL");
        assert_eq!(fail["case"], "zero-features-3x128");
        assert_eq!(fail["field"], "path");
        assert_eq!(fail["index"], 2);
        assert_eq!(fail["only_tie_change"], true);

        assert_eq!(check(&original, 0, "PASS"), pass);
    }

    let original = observation();
    for bad_version in [
        "0.9.11", "0.9.10rc1", "0.9.9rc1", "0.9.8", "0.9.8rc1", "0.9.7rc1", "0.9.6rc1", "0.9.5rc1", "0.9.4rc1", "0.0.0", "0.9.3rc1", "0.9.2rc1", "0.9.1rc1", "",
    ] {
        let mut rejected = original.clone();
        rejected["version"] = json!(bad_version);
        check(&rejected, 2, "BLOCKED");
    }
}
