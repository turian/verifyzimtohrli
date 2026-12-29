//! The historical controls use opaque bytes. The current candidate uses
//! small archives containing the two inspected members. We install neither.
#[path = "support/candidate_archives.rs"]
mod candidate_archives;
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::{collections::BTreeMap, fs, path::Path, process::Command};
use support::Scratch;
use verifyzimtohrli::hex::to_hex;

const SOURCE: &str = "torchzimtohrli-0.9.0.tar.gz";
const WHEEL: &str = "torchzimtohrli-0.9.0-py3-none-any.whl";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

const MODULES: [&str; 11] = [
    "__init__",
    "_alignment",
    "_api",
    "_cuda_fused",
    "_filterbank",
    "_inputs",
    "_nsim",
    "_perceptual",
    "_resonator",
    "functional",
    "metric",
];

fn hash(data: &[u8]) -> String {
    to_hex(Sha256::digest(data))
}

fn control(dir: &Path) -> Value {
    let mut hashes = json!({});
    for module in MODULES {
        hashes[format!("{module}.py")] = json!(hash(module.as_bytes()));
    }
    let mut rows = vec![];
    for name in [SOURCE, WHEEL] {
        fs::write(dir.join(name), name).unwrap();
        let (prefix, other) = if name == SOURCE {
            (
                "src/torchzimtohrli",
                vec![
                    "PKG-INFO",
                    "README.md",
                    "LICENSE",
                    "THIRD_PARTY_NOTICES.md",
                    "pyproject.toml",
                    "pyproject.toml.orig",
                ],
            )
        } else {
            (
                "torchzimtohrli",
                vec![
                    "torchzimtohrli-0.9.0.dist-info/METADATA",
                    "torchzimtohrli-0.9.0.dist-info/RECORD",
                    "torchzimtohrli-0.9.0.dist-info/WHEEL",
                    "torchzimtohrli-0.9.0.dist-info/licenses/LICENSE",
                    "torchzimtohrli-0.9.0.dist-info/licenses/THIRD_PARTY_NOTICES.md",
                ],
            )
        };
        let mut files = MODULES.map(|m| format!("{prefix}/{m}.py")).to_vec();
        files.extend(other.into_iter().map(String::from));
        files.sort();
        rows.push(json!({
            "filename": name, "files": files, "sha256": hash(name.as_bytes()),
            "module_sha256": hashes, "installed_tests": {"test_api": 1, "test_metric": 2, "test_wav": 3},
            "metadata": {
                "name": "torchzimtohrli", "version": "0.9.0", "license": "Apache-2.0",
                "licenses_sha256": {"LICENSE": hash(b"license"), "THIRD_PARTY_NOTICES.md": hash(b"notice")},
                "requires_python": "<3.16,>=3.12", "requires_dist": ["torch>=2.14.1", "torchmetrics>=1.9"]
            }
        }));
    }
    json!({
        "schema": "torchzimtohrli-distributions-v1", "commit": COMMIT, "uv_lock_sha256": hash(b"lock"),
        "build": {"python": "3.13.18", "system": "Linux", "machine": "x86_64",
            "packages": {"torch": "2.14.1+cpu", "torchmetrics": "1.9.0", "uv-build": "0.13.8"}},
        "artifacts": rows
    })
}

fn save(dir: &Path, value: &Value) -> String {
    let bytes = format!("{value:#}\n");
    fs::write(dir.join("manifest.json"), &bytes).unwrap();
    hash(bytes.as_bytes())
}

fn check(dir: &Path, pin: &str, failure: Option<&str>) {
    probe(dir, pin, None, failure);
}

fn probe(dir: &Path, pin: &str, source: Option<&Path>, failure: Option<&str>) -> Vec<u8> {
    probe_versioned(dir, pin, source, SOURCE, WHEEL, failure)
}

fn probe_versioned(
    dir: &Path,
    pin: &str,
    source: Option<&Path>,
    sdist_name: &str,
    wheel_name: &str,
    failure: Option<&str>,
) -> Vec<u8> {
    let expected_pin = |name: &str| {
        if ["0.9.5", "0.9.6", "0.9.7", "0.9.9", "0.9.10"]
            .iter()
            .any(|version| name.starts_with(&format!("torchzimtohrli-{version}")))
        {
            hash(&fs::read(dir.join(name)).unwrap())
        } else {
            hash(name.as_bytes())
        }
    };
    let mut command = Command::new(env!("CARGO_BIN_EXE_candidate"));
    if let Some(path) = source {
        command.arg("--source-modules").arg(path);
    }
    let out = command
        .arg(dir)
        .arg(pin)
        .arg(COMMIT)
        .arg(hash(b"lock"))
        .arg(expected_pin(sdist_name))
        .arg(expected_pin(wheel_name))
        .output()
        .unwrap();
    for stream in [&out.stdout, &out.stderr] {
        let text = String::from_utf8_lossy(stream);
        assert!(!text.contains(dir.to_str().unwrap()));
        assert!(!text.contains("private-marker"));
    }
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["qualification"], "UNMEASURED");
    if let Some(reason) = failure {
        for stream in [&out.stdout, &out.stderr] {
            let text = String::from_utf8_lossy(stream);
            assert!(!text.contains(pin));
        }
        assert_eq!(out.status.code(), Some(2), "{report}");
        assert_eq!(report["identity"], "BLOCKED");
        let detail = report["detail"].as_str().unwrap();
        if source.is_some() {
            assert_eq!(detail, reason);
        } else {
            assert!(detail.contains(reason), "{report}");
        }
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            format!("BLOCKED {detail}\n")
        );
    } else {
        assert!(out.status.success(), "{report}");
        assert_eq!(report["identity"], "MATCH");
        assert_eq!(report["manifest_sha256"], pin);
        assert_eq!(report["wheel_sha256"], expected_pin(wheel_name));
        assert_eq!(report["sdist_sha256"], expected_pin(sdist_name));
        if source.is_some() {
            let loops = sdist_name.starts_with("torchzimtohrli-0.9.10");
            assert_eq!(report["source_modules_checked"], if loops { 12 } else { 11 });
        } else {
            assert!(report.get("source_modules_checked").is_none());
        }
    }
    out.stdout
}

#[test]
fn two_matching_declarations_can_still_disagree_with_reviewed_source() {
    let dir = Scratch::new();
    let root = &dir.0;
    let source = root.join("private-marker");
    fs::create_dir(&source).unwrap();
    for name in MODULES {
        fs::write(source.join(format!("{name}.py")), name).unwrap();
    }
    let original = control(root);
    let pin = save(root, &original);
    let run = |digest: &str, reason: Option<&str>| probe(root, digest, Some(&source), reason);
    let clean = run(&pin, None);
    for (wrong, reason) in [
        (false, "torchzimtohrli-0.9.0.tar.gz: invalid module digests"),
        (true, "_cuda_fused.py: SHA-256 mismatch"),
    ] {
        let mut changed = original.clone();
        for row in changed["artifacts"].as_array_mut().unwrap() {
            let hashes = &mut row["module_sha256"];
            if wrong {
                hashes["_cuda_fused.py"] = json!(hash(b"other"));
            } else {
                hashes
                    .as_object_mut()
                    .unwrap()
                    .remove("_cuda_fused.py")
                    .unwrap();
            }
        }
        let replacement = save(root, &changed);
        if wrong {
            // Detached identity alone has no independent source bytes.
            check(root, &replacement, None);
        }
        run(&replacement, Some(reason));
        assert_eq!(save(root, &original), pin);
        assert_eq!(run(&pin, None), clean);
    }

    for name in MODULES {
        let path = source.join(format!("{name}.py"));
        fs::write(&path, b"private-marker").unwrap();
        run(&pin, Some(&format!("{name}.py: SHA-256 mismatch")));
        fs::write(path, name).unwrap();
    }
    let extra = source.join("private-marker.py");
    fs::write(&extra, b"private-marker").unwrap();
    run(&pin, Some("unexpected source module inventory"));
    fs::remove_file(extra).unwrap();
    let module = source.join("_cuda_fused.py");
    fs::write(&module, b"").unwrap();
    let invalid = "_cuda_fused.py: expected a regular nonempty file";
    run(&pin, Some(invalid));
    fs::remove_file(&module).unwrap();
    run(&pin, Some("_cuda_fused.py: missing or inaccessible file"));
    #[cfg(unix)]
    {
        let copy = root.join("copy");
        fs::write(&copy, b"_cuda_fused").unwrap();
        std::os::unix::fs::symlink(copy, &module).unwrap();
        run(&pin, Some(invalid));
        fs::remove_file(&module).unwrap();
    }
    fs::write(module, b"_cuda_fused").unwrap();
    let missing = "expected the reviewed source module directory";
    let absent = root.join("private-marker-absent");
    probe(root, &pin, Some(&absent), Some(missing));
    #[cfg(unix)]
    {
        let link = root.join("private-marker-link");
        std::os::unix::fs::symlink(&source, &link).unwrap();
        probe(root, &pin, Some(&link.join("")), Some(missing));
    }
    assert_eq!(run(&pin, None), clean);
}

#[test]
fn detect_swaps_missing_archives_and_manifest_tampering_then_recover() {
    let dir = Scratch::new();
    let root = &dir.0;
    let manifest = control(root);
    let pin = save(root, &manifest);
    check(root, &pin, None);
    for (name, other) in [(WHEEL, SOURCE), (SOURCE, WHEEL)] {
        let path = root.join(name);
        fs::write(&path, other).unwrap();
        check(root, &pin, Some(&format!("{name}: SHA-256 mismatch")));
        fs::remove_file(&path).unwrap();
        check(root, &pin, Some(name));
        fs::write(path, name).unwrap();
        check(root, &pin, None);
    }
    // Same JSON, different bytes. A replacement checksum beside the files has no authority.
    let bytes = serde_json::to_vec(&manifest).unwrap();
    fs::write(root.join("manifest.json"), &bytes).unwrap();
    fs::write(
        root.join("manifest.json.sha256"),
        format!("{}  manifest.json\n", hash(&bytes)),
    )
    .unwrap();
    check(root, &pin, Some("manifest.json: SHA-256 mismatch"));
    save(root, &manifest);
    check(root, &pin, None);
}

#[test]
fn a_new_manifest_pin_cannot_override_release_pins_or_required_evidence() {
    let dir = Scratch::new();
    let root = &dir.0;
    let original = control(root);
    for (pointer, value, reason) in [
        ("/schema", json!("other"), "schema"),
        ("/commit", json!("a".repeat(40)), "commit"),
        ("/uv_lock_sha256", json!(hash(b"other")), "uv.lock"),
        ("/build/packages/torch", json!("other"), "build"),
        ("/artifacts/0/sha256", json!(hash(b"other")), SOURCE),
        (
            "/artifacts/1/filename",
            json!("../private-marker.whl"),
            WHEEL,
        ),
        (
            "/artifacts/0/files/0",
            json!("private-marker.wav"),
            "inventory mismatch at index 0",
        ),
        (
            "/artifacts/1/files/0",
            json!("torchzimtohrli/metric.py"),
            "inventory",
        ),
        (
            "/artifacts/0/metadata/version",
            json!("0.9.0rc1"),
            "metadata",
        ),
        (
            "/artifacts/0/metadata/licenses_sha256/LICENSE",
            json!(hash(b"other")),
            "disagreement",
        ),
        (
            "/artifacts/1/module_sha256/metric.py",
            json!(hash(b"other")),
            "disagreement",
        ),
        (
            "/artifacts/0/installed_tests/test_wav",
            json!(0),
            "test evidence",
        ),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        check(root, &save(root, &changed), Some(reason));
    }
    // A matching pair of archives must still allow downstream Torch upgrades.
    for (index, cap) in [(0, "torch<2.15,>=2.14.1"), (1, "torchmetrics<1.10,>=1.9")] {
        let mut changed = original.clone();
        for row in changed["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["requires_dist"][index] = json!(cap);
        }
        check(root, &save(root, &changed), Some("unexpected release metadata"));
    }
    // A fresh manifest digest cannot authorize two matching omissions.
    let mut missing = original.clone();
    for row in missing["artifacts"].as_array_mut().unwrap() {
        row["module_sha256"]
            .as_object_mut()
            .unwrap()
            .remove("_cuda_fused.py")
            .unwrap();
    }
    check(root, &save(root, &missing), Some("invalid module digests"));
    check(root, &save(root, &original), None);

    let mut changed = original.clone();
    changed["artifacts"].as_array_mut().unwrap().pop();
    check(root, &save(root, &changed), Some("manifest.json"));
    let duplicate = format!("{original:#}\n").replacen(
        "\"test_wav\": 3",
        "\"test_wav\": 0,\n        \"test_wav\": 3",
        1,
    );
    fs::write(root.join("manifest.json"), &duplicate).unwrap();
    check(root, &hash(duplicate.as_bytes()), Some("unique fields"));
    check(root, &save(root, &original), None);
}

#[test]
fn failure_diagnostics_keep_private_arguments_and_manifest_fields_out_of_both_streams() {
    let dir = Scratch::new();
    let root = &dir.0;
    let original = control(root);
    save(root, &original);
    check(
        root,
        "private-marker",
        Some("manifest.json: SHA-256 mismatch"),
    );
    for key in ["commit", "uv_lock_sha256", "private-marker"] {
        let mut changed = original.clone();
        changed[key] = json!("private-marker");
        let reason = match key {
            "commit" => "source commit",
            "uv_lock_sha256" => "uv.lock",
            _ => "invalid v1 data",
        };
        check(root, &save(root, &changed), Some(reason));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let out = Command::new(env!("CARGO_BIN_EXE_candidate"))
            .arg(std::ffi::OsStr::from_bytes(b"private-marker\xff"))
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert_eq!(
            out.stderr.as_slice(),
            b"BLOCKED invalid argument encoding\n"
        );
        assert!(!String::from_utf8_lossy(&out.stdout).contains("private-marker"));
    }
    check(root, &save(root, &original), None);
}

fn control_with_optional_metrics(dir: &Path, metrics_req: &str) -> Value {
    let mut manifest = control(dir);
    for (index, marker) in [(0, "src/torchzimtohrli/py.typed"), (1, "torchzimtohrli/py.typed")] {
        let row = &mut manifest["artifacts"][index];
        let files = row["files"].as_array_mut().unwrap();
        files.push(json!(marker));
        files.sort_by(|a, b| a.as_str().unwrap().cmp(b.as_str().unwrap()));
        row["metadata"]["provides_extra"] = json!(["metrics"]);
        row["metadata"]["requires_dist"] = json!(["torch>=2.14.1", metrics_req]);
    }
    manifest
}

fn write_source_dir(source: &Path, py_typed: Option<&[u8]>) {
    fs::create_dir(source).unwrap();
    for name in MODULES {
        fs::write(source.join(format!("{name}.py")), name).unwrap();
    }
    if let Some(bytes) = py_typed {
        fs::write(source.join("py.typed"), bytes).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn reject_symlinks_even_when_the_target_bytes_match() {
    let dir = Scratch::new();
    let root = &dir.0;
    let pin = save(root, &control(root));
    fs::rename(root.join(WHEEL), root.join("copy")).unwrap();
    std::os::unix::fs::symlink("copy", root.join(WHEEL)).unwrap();
    check(root, &pin, Some("regular nonempty file"));
}

// A FIFO is as empty as the marker we want, so only the file kind can refuse it.
#[cfg(unix)]
#[test]
fn reject_a_fifo_as_the_empty_py_typed_marker() {
    let dir = Scratch::new();
    let root = &dir.0;
    let source = root.join("private-marker-source");
    write_source_dir(&source, None);
    let marker = source.join("py.typed");
    assert!(
        Command::new("mkfifo")
            .arg(&marker)
            .status()
            .unwrap()
            .success()
    );
    let manifest = control_with_optional_metrics(root, "torchmetrics>=1.9; extra == 'metrics'");
    let pin = save(root, &manifest);
    // A reader that opened the FIFO would see an empty file, not hang: this writer
    // closes at once. Our own read below releases it when nothing else did.
    let path = marker.clone();
    let writer = std::thread::spawn(move || {
        drop(fs::OpenOptions::new().write(true).open(path).unwrap());
    });
    probe(
        root,
        &pin,
        Some(&source),
        Some("py.typed: expected a regular empty file"),
    );
    assert!(fs::read(&marker).unwrap().is_empty());
    writer.join().unwrap();
}

#[test]
fn accept_optional_metrics_extra_and_empty_py_typed_marker() {
    let dir = Scratch::new();
    let root = &dir.0;
    let source = root.join("private-marker-source");
    write_source_dir(&source, Some(b""));

    for req in [
        r#"torchmetrics>=1.9; extra == "metrics""#,
        "torchmetrics>=1.9; extra == 'metrics'",
        r#"torchmetrics>=1.9 ; extra == "metrics""#,
        "torchmetrics>=1.9 ; extra == 'metrics'",
    ] {
        let manifest = control_with_optional_metrics(root, req);
        let pin = save(root, &manifest);
        check(root, &pin, None);
        probe(root, &pin, Some(&source), None);
    }

    // Legacy 0.9.0 manifests without provides_extra or py.typed remain valid for pinned replays.
    let legacy_source = root.join("private-marker-legacy");
    write_source_dir(&legacy_source, None);
    let legacy = control(root);
    let legacy_pin = save(root, &legacy);
    check(root, &legacy_pin, None);
    probe(root, &legacy_pin, Some(&legacy_source), None);
}

#[test]
fn reject_invalid_metrics_extra_and_requires_dist_controls() {
    let dir = Scratch::new();
    let root = &dir.0;
    let original = control_with_optional_metrics(root, r#"torchmetrics>=1.9; extra == "metrics""#);
    let pin = save(root, &original);
    check(root, &pin, None);

    // Unconditional torchmetrics alongside provides_extra: ["metrics"] must fail closed.
    let mut hard_dep = original.clone();
    for row in hard_dep["artifacts"].as_array_mut().unwrap() {
        row["metadata"]["requires_dist"][1] = json!("torchmetrics>=1.9");
    }
    check(
        root,
        &save(root, &hard_dep),
        Some("unexpected release metadata"),
    );

    // Missing provides_extra with a metrics-extra marker must fail closed.
    let mut missing_extra = original.clone();
    for row in missing_extra["artifacts"].as_array_mut().unwrap() {
        row["metadata"]
            .as_object_mut()
            .unwrap()
            .remove("provides_extra")
            .unwrap();
    }
    check(
        root,
        &save(root, &missing_extra),
        Some("unexpected release metadata"),
    );

    // Empty, unknown, duplicate, or null provides_extra values must fail closed without leaking.
    for (extras, reason) in [
        (json!([]), "unexpected release metadata"),
        (json!(["other"]), "unexpected release metadata"),
        (json!(["private-marker"]), "unexpected release metadata"),
        (json!(["metrics", "other"]), "unexpected release metadata"),
        (json!(["metrics", "metrics"]), "unexpected release metadata"),
        (json!(null), "invalid v1 data"),
    ] {
        let mut changed = original.clone();
        for row in changed["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["provides_extra"] = extras.clone();
        }
        check(root, &save(root, &changed), Some(reason));
    }

    // Unknown fields inside metadata must still fail closed without leaking.
    let mut unknown_field = original.clone();
    for row in unknown_field["artifacts"].as_array_mut().unwrap() {
        row["metadata"]["private-marker"] = json!("metrics");
    }
    check(root, &save(root, &unknown_field), Some("invalid v1 data"));

    // Malformed, negated, compound, wrong-extra, mismatched-quote, or capped markers must fail.
    for bad_req in [
        r#"torchmetrics>=1.9; extra == "other""#,
        r#"torchmetrics>=1.9; extra == "private-marker""#,
        r#"torchmetrics>=1.9; extra != "metrics""#,
        r#"torchmetrics>=1.9; not (extra == "metrics")"#,
        r#"torchmetrics>=1.9; extra == "metrics" or python_version >= "3.12""#,
        r#"torchmetrics>=1.9; extra == "metrics" and python_version >= "3.12""#,
        r#"torchmetrics>=1.9; extra == "metrics'"#,
        r##"torchmetrics>=1.9; extra == 'metrics""##,
        r#"torchmetrics>=1.9; extra == "METRICS""#,
        r#"torchmetrics>=1.9; extra in "metrics""#,
        r#"torchmetrics<1.10,>=1.9; extra == "metrics""#,
        r#"torchmetrics>=1.9; (extra == "metrics")"#,
        r#"torchmetrics>=1.9; extra == "metrics"; extra == "other""#,
        r#"torchmetrics>=1.9; extra == "metrics" "#,
    ] {
        let mut changed = original.clone();
        for row in changed["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["requires_dist"][1] = json!(bad_req);
        }
        check(
            root,
            &save(root, &changed),
            Some("unexpected release metadata"),
        );
    }

    // Wrong requires_dist arity, reversed order, or capped torch must fail closed.
    for bad_reqs in [
        json!(["torch>=2.14.1"]),
        json!([
            "torch>=2.14.1",
            r#"torchmetrics>=1.9; extra == "metrics""#,
            "numpy>=2"
        ]),
        json!([r#"torchmetrics>=1.9; extra == "metrics""#, "torch>=2.14.1"]),
        json!([
            "torch<2.15,>=2.14.1",
            r#"torchmetrics>=1.9; extra == "metrics""#
        ]),
    ] {
        let mut changed = original.clone();
        for row in changed["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["requires_dist"] = bad_reqs.clone();
        }
        check(
            root,
            &save(root, &changed),
            Some("unexpected release metadata"),
        );
    }

    // Disagreement between sdist and wheel metadata profiles or marker quoting must fail closed.
    let mut mixed_profile = original.clone();
    mixed_profile["artifacts"][0] = control(root)["artifacts"][0].clone();
    check(root, &save(root, &mixed_profile), Some("disagreement"));

    let mut mixed_quote = original.clone();
    mixed_quote["artifacts"][1]["metadata"]["requires_dist"][1] =
        json!("torchmetrics>=1.9; extra == 'metrics'");
    check(root, &save(root, &mixed_quote), Some("disagreement"));

    // Restoring the valid manifest recovers cleanly.
    assert_eq!(save(root, &original), pin);
    check(root, &pin, None);
}

#[test]
fn py_typed_marker_absent_nonempty_and_unexpected_path_controls() {
    let dir = Scratch::new();
    let root = &dir.0;
    let next = control_with_optional_metrics(root, r#"torchmetrics>=1.9; extra == "metrics""#);
    let next_pin = save(root, &next);
    let source = root.join("private-marker-typed");
    write_source_dir(&source, Some(b""));
    let clean = probe(root, &next_pin, Some(&source), None);

    // Control 1 (py.typed absent):
    // - On the legacy 0.9.0 profile (no provides_extra), absence is expected and accepted;
    //   an unexpected py.typed in either archive or in --source-modules is rejected.
    let legacy = control(root);
    let legacy_source = root.join("private-marker-legacy");
    write_source_dir(&legacy_source, None);
    let legacy_pin = save(root, &legacy);
    probe(root, &legacy_pin, Some(&legacy_source), None);
    // The C source belongs only to the new candidate.
    for extra in ["py.typed", "_cpu_loops.c"] {
        fs::write(legacy_source.join(extra), b"").unwrap();
        probe(
            root,
            &legacy_pin,
            Some(&legacy_source),
            Some("unexpected source module inventory"),
        );
        fs::remove_file(legacy_source.join(extra)).unwrap();
    }
    for (index, marker, expected_name) in [
        (0, "src/torchzimtohrli/py.typed", SOURCE),
        (1, "torchzimtohrli/py.typed", WHEEL),
    ] {
        let mut extra_marker = legacy.clone();
        let files = extra_marker["artifacts"][index]["files"]
            .as_array_mut()
            .unwrap();
        files.push(json!(marker));
        files.sort_by(|a, b| a.as_str().unwrap().cmp(b.as_str().unwrap()));
        check(
            root,
            &save(root, &extra_marker),
            Some(&format!("{expected_name}: inventory mismatch")),
        );
    }

    // - On the next-release profile (provides_extra: ["metrics"]), py.typed is required in both
    //   archives and in --source-modules; absence in either archive, both archives, or source
    //   is rejected.
    let remove_marker = |manifest: &mut Value, index: usize, marker: &str| {
        manifest["artifacts"][index]["files"]
            .as_array_mut()
            .unwrap()
            .retain(|v| v.as_str() != Some(marker));
    };
    let mut missing_both = next.clone();
    remove_marker(&mut missing_both, 0, "src/torchzimtohrli/py.typed");
    remove_marker(&mut missing_both, 1, "torchzimtohrli/py.typed");
    check(
        root,
        &save(root, &missing_both),
        Some(&format!("{SOURCE}: inventory mismatch")),
    );

    let mut wheel_only = next.clone();
    remove_marker(&mut wheel_only, 0, "src/torchzimtohrli/py.typed");
    check(
        root,
        &save(root, &wheel_only),
        Some(&format!("{SOURCE}: inventory mismatch")),
    );

    let mut sdist_only = next.clone();
    remove_marker(&mut sdist_only, 1, "torchzimtohrli/py.typed");
    check(
        root,
        &save(root, &sdist_only),
        Some(&format!("{WHEEL}: inventory mismatch")),
    );

    save(root, &next);
    fs::remove_file(source.join("py.typed")).unwrap();
    probe(
        root,
        &next_pin,
        Some(&source),
        Some("py.typed: missing or inaccessible file"),
    );

    // Control 2 (py.typed non-empty or non-regular):
    // - A non-empty py.typed file in --source-modules must be rejected.
    fs::write(source.join("py.typed"), b"partial\n").unwrap();
    probe(
        root,
        &next_pin,
        Some(&source),
        Some("py.typed: expected a regular empty file"),
    );
    fs::write(source.join("py.typed"), b"private-marker").unwrap();
    probe(
        root,
        &next_pin,
        Some(&source),
        Some("py.typed: expected a regular empty file"),
    );
    fs::remove_file(source.join("py.typed")).unwrap();

    // - A directory or symlink at py.typed (even pointing to an empty file) must be rejected.
    fs::create_dir(source.join("py.typed")).unwrap();
    probe(
        root,
        &next_pin,
        Some(&source),
        Some("py.typed: expected a regular empty file"),
    );
    fs::remove_dir(source.join("py.typed")).unwrap();
    #[cfg(unix)]
    {
        let empty_target = root.join("empty-target");
        fs::write(&empty_target, b"").unwrap();
        std::os::unix::fs::symlink(&empty_target, source.join("py.typed")).unwrap();
        probe(
            root,
            &next_pin,
            Some(&source),
            Some("py.typed: expected a regular empty file"),
        );
        fs::remove_file(source.join("py.typed")).unwrap();
    }
    fs::write(source.join("py.typed"), b"").unwrap();

    // - Declaring py.typed in module_sha256 (empty or non-empty SHA-256) must be rejected.
    for payload in [b"".as_slice(), b"nonempty".as_slice()] {
        let mut in_modules = next.clone();
        for row in in_modules["artifacts"].as_array_mut().unwrap() {
            row["module_sha256"]["py.typed"] = json!(hash(payload));
        }
        check(
            root,
            &save(root, &in_modules),
            Some(&format!("{SOURCE}: invalid module digests")),
        );
    }

    // - py.typed at any unexpected path in either archive must be rejected.
    for (index, old, bad, expected_name) in [
        (0, "src/torchzimtohrli/py.typed", "py.typed", SOURCE),
        (0, "src/torchzimtohrli/py.typed", "src/py.typed", SOURCE),
        (
            0,
            "src/torchzimtohrli/py.typed",
            "src/torchzimtohrli/sub/py.typed",
            SOURCE,
        ),
        (1, "torchzimtohrli/py.typed", "py.typed", WHEEL),
        (
            1,
            "torchzimtohrli/py.typed",
            "torchzimtohrli/sub/py.typed",
            WHEEL,
        ),
    ] {
        let mut wrong_path = next.clone();
        remove_marker(&mut wrong_path, index, old);
        let files = wrong_path["artifacts"][index]["files"]
            .as_array_mut()
            .unwrap();
        files.push(json!(bad));
        files.sort_by(|a, b| a.as_str().unwrap().cmp(b.as_str().unwrap()));
        check(
            root,
            &save(root, &wrong_path),
            Some(&format!("{expected_name}: inventory mismatch")),
        );
    }

    // Restoring the valid manifest and empty marker recovers byte-for-byte.
    assert_eq!(save(root, &next), next_pin);
    assert_eq!(probe(root, &next_pin, Some(&source), None), clean);
}

fn control_version(
    dir: &Path,
    version: &str,
    requires_python: &str,
    torch_req: &str,
    metrics_req: &str,
) -> Value {
    let sdist = format!("torchzimtohrli-{version}.tar.gz");
    let wheel = format!("torchzimtohrli-{version}-py3-none-any.whl");
    let dist_info = format!("torchzimtohrli-{version}.dist-info");
    let mut hashes = json!({});
    for module in MODULES {
        hashes[format!("{module}.py")] = json!(hash(module.as_bytes()));
    }
    let mut rows = vec![];
    for (is_wheel, name) in [(false, sdist.as_str()), (true, wheel.as_str())] {
        fs::write(dir.join(name), name).unwrap();
        let (prefix, other) = if !is_wheel {
            (
                "src/torchzimtohrli",
                vec![
                    "PKG-INFO".to_owned(),
                    "README.md".to_owned(),
                    "LICENSE".to_owned(),
                    "THIRD_PARTY_NOTICES.md".to_owned(),
                    "pyproject.toml".to_owned(),
                    "pyproject.toml.orig".to_owned(),
                ],
            )
        } else {
            (
                "torchzimtohrli",
                vec![
                    format!("{dist_info}/METADATA"),
                    format!("{dist_info}/RECORD"),
                    format!("{dist_info}/WHEEL"),
                    format!("{dist_info}/licenses/LICENSE"),
                    format!("{dist_info}/licenses/THIRD_PARTY_NOTICES.md"),
                ],
            )
        };
        let mut files = MODULES.map(|m| format!("{prefix}/{m}.py")).to_vec();
        files.push(format!("{prefix}/py.typed"));
        files.extend(other);
        files.sort();
        rows.push(json!({
            "filename": name, "files": files, "sha256": hash(name.as_bytes()),
            "module_sha256": hashes, "installed_tests": {"test_api": 1, "test_metric": 2, "test_wav": 3},
            "metadata": {
                "name": "torchzimtohrli", "version": version, "license": "Apache-2.0",
                "provides_extra": ["metrics"],
                "licenses_sha256": {"LICENSE": hash(b"license"), "THIRD_PARTY_NOTICES.md": hash(b"notice")},
                "requires_python": requires_python, "requires_dist": [torch_req, metrics_req]
            }
        }));
    }
    json!({
        "schema": "torchzimtohrli-distributions-v1", "commit": COMMIT, "uv_lock_sha256": hash(b"lock"),
        "build": {"python": "3.13.18", "system": "Linux", "machine": "x86_64",
            "packages": {"torch": "2.14.1+cpu", "torchmetrics": "1.9.0",
                "uv-build": match version {
                    "0.9.6" | "0.9.7" | "0.9.9" | "0.9.10" => "0.13.13",
                    "0.9.4" | "0.9.5" => "0.13.10",
                    _ => "0.13.8",
                }}},
        "artifacts": rows
    })
}

/// Add the C loops of the new candidate to a manifest.
fn declare_loops(document: &mut Value) {
    let digests: BTreeMap<_, _> = candidate_archives::LOOPS[1..]
        .iter()
        .map(|name| (*name, hash(&candidate_archives::stand_in(name))))
        .collect();
    for (row, prefix) in document["artifacts"].as_array_mut().unwrap().iter_mut().zip(["src/", ""]) {
        row["module_sha256"]["_cpu_loops.py"] = json!(hash(b"_cpu_loops"));
        row["library_sha256"] = json!(digests);
        let files = row["files"].as_array_mut().unwrap();
        for name in candidate_archives::LOOPS.iter().chain(&["_cpu_loops.py"]) {
            files.push(json!(format!("{prefix}torchzimtohrli/{name}")));
        }
        files.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    }
}

#[test]
fn candidate_requires_the_reviewed_c_loops_in_both_archives() {
    let dir = Scratch::new();
    let root = &dir.0;
    let names = [
        "torchzimtohrli-0.9.10.tar.gz",
        "torchzimtohrli-0.9.10-py3-none-any.whl",
    ];
    let metrics = r#"torchmetrics>=1.9; extra == "metrics""#;
    let mut current = control_version(root, "0.9.10", ">=3.11,<3.16", "torch>=2.4.0", metrics);
    declare_loops(&mut current);
    for (i, name) in names.iter().enumerate() {
        let row = &mut current["artifacts"][i];
        row["sha256"] = json!(candidate_archives::write(root, name, |_, _| {}));
        row["metadata"]["requires_dist"] = json!([
            r#"torch>=2.15; python_full_version >= "3.15""#,
            r#"torch>=2.4.0; python_full_version < "3.15""#,
            metrics,
        ]);
        let files = row["files"].as_array_mut().unwrap();
        let prefix = if i == 0 { "src/" } else { "" };
        files.push(json!(format!("{prefix}torchzimtohrli/gpu-capabilities.json")));
        files.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    }
    let source = root.join("source");
    fs::create_dir(&source).unwrap();
    for module in MODULES.iter().chain(&["_cpu_loops"]) {
        fs::write(source.join(format!("{module}.py")), module).unwrap();
    }
    fs::write(source.join("_cpu_loops.c"), "_cpu_loops.c").unwrap();
    fs::write(source.join("py.typed"), "").unwrap();
    // The archives' loader is a stand-in, so it needs only the four oldest kernels.
    fs::write(
        source.join("gpu-capabilities.json"),
        include_str!("../scripts/gpu_sweep/manifest-four-kernels.json"),
    )
    .unwrap();
    let run = |doc: &Value, reviewed: Option<&Path>, failure| {
        probe_versioned(root, &save(root, doc), reviewed, names[0], names[1], failure)
    };
    run(&current, Some(&source), None);

    // The reviewed C source must be the one in the archives.
    fs::write(source.join("_cpu_loops.c"), "other").unwrap();
    run(&current, Some(&source), Some("_cpu_loops.c: SHA-256 mismatch"));
    fs::write(source.join("_cpu_loops.c"), "_cpu_loops.c").unwrap();

    let library = candidate_archives::LOOPS[1];
    let mut undeclared = current.clone();
    let mut incomplete = current.clone();
    for i in 0..2 {
        undeclared["artifacts"][i].as_object_mut().unwrap().remove("library_sha256");
        incomplete["artifacts"][i]["library_sha256"].as_object_mut().unwrap().remove(library);
    }
    run(&undeclared, None, Some("invalid library digests"));
    run(&incomplete, None, Some("invalid library digests"));
    let mut one_sided = current.clone();
    one_sided["artifacts"][1]["library_sha256"][library] = json!(hash(b"other"));
    run(&one_sided, None, Some("archive metadata or module digest disagreement"));

    // Replace, drop or add one member and re-pin the archive. The manifest still claims the original.
    for (i, name) in names.iter().enumerate() {
        let original = fs::read(root.join(name)).unwrap();
        let good = candidate_archives::LOOPS.map(|file| (file, file));
        let unexpected = "unexpected C loops in the archive";
        let mut variants = vec![(good[1..].to_vec(), unexpected), (good[..4].to_vec(), unexpected)];
        // Another source, another library for the right system, one for another system or for
        // none, and one that lost its last byte.
        for (changed, bytes, failure) in [
            (0, "other", unexpected),
            (1, "_cpu_loops-linux-aarch64.bin, changed", unexpected),
            (1, good[2].1, "C loops compiled for another system"),
            (2, good[1].1, "C loops compiled for another system"),
            (3, "", "C loops compiled for another system"),
            (4, "", "C loops compiled for another system"),
            (4, good[2].1, "C loops compiled for another system"),
            (1, "_cpu_loops-linux-aarch64.bin, cut short", "C loops cut short"),
            (2, "_cpu_loops-linux-x86_64.bin, cut short", "C loops cut short"),
            (3, "_cpu_loops-macos-arm64.bin, cut short", "C loops cut short"),
            (4, "_cpu_loops-windows-x86_64.bin, cut short", "C loops cut short"),
        ] {
            let mut loops = good.to_vec();
            loops[changed].1 = bytes;
            variants.push((loops, failure));
        }
        // The loader looks only beside itself.
        let mut moved = good.to_vec();
        moved[2].0 = "_cpu_loops/_cpu_loops-linux-x86_64.bin";
        variants.push((moved, unexpected));
        for (index, path) in [(0, "/_cpu_loops.c"), (2, "/_cpu_loops-linux-x86_64.bin")] {
            let mut outside = good.to_vec();
            outside[index].0 = path;
            variants.push((outside, "C loops outside the package"));
        }
        for extra in ["_cpu_loops-other.bin", "other/_cpu_loops-linux-x86_64.bin"] {
            variants.push(([&good[..], &[(extra, good[2].1)]].concat(), unexpected));
        }
        for (loops, failure) in variants {
            let mut wrong = current.clone();
            let loader = "__global__ void bank(";
            let pin = candidate_archives::write_with_loops(root, name, loader, &loops, |_, _| {});
            wrong["artifacts"][i]["sha256"] = json!(pin);
            // A changed source in the sdist shows when we compare the wheel with it.
            run(&wrong, None, Some(failure));
        }
        fs::write(root.join(name), &original).unwrap();
        run(&current, Some(&source), None);
    }

    // Archives that agree with each other but both lack the C source.
    let without: Vec<_> = candidate_archives::LOOPS[1..].iter().map(|file| (*file, *file)).collect();
    for (row, name) in current["artifacts"].as_array_mut().unwrap().iter_mut().zip(names) {
        let loader = "__global__ void bank(";
        let pin = candidate_archives::write_with_loops(root, name, loader, &without, |_, _| {});
        row["sha256"] = json!(pin);
    }
    run(&current, None, Some("unexpected C loops in the archive"));
}

#[test]
fn candidate_requires_both_floors_and_both_embedded_gpu_declarations() {
    let dir = Scratch::new();
    let root = &dir.0;
    let names = [
        "torchzimtohrli-0.9.10.tar.gz",
        "torchzimtohrli-0.9.10-py3-none-any.whl",
    ];
    let run = |doc: &Value, failure| {
        probe_versioned(root, &save(root, doc), None, names[0], names[1], failure)
    };
    let metrics = r#"torchmetrics>=1.9; extra == "metrics""#;
    let mut current = control_version(root, "0.9.10", ">=3.11,<3.16", "torch>=2.4.0", metrics);
    declare_loops(&mut current);
    let mut bytes = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let row = &mut current["artifacts"][i];
        row["sha256"] = json!(candidate_archives::write(root, name, |_, _| {}));
        bytes.push(fs::read(root.join(name)).unwrap());
        row["metadata"]["requires_dist"] = json!([
            r#"torch>=2.15; python_full_version >= "3.15""#,
            r#"torch>=2.4.0; python_full_version < "3.15""#,
            metrics,
        ]);
        let files = row["files"].as_array_mut().unwrap();
        let prefix = if i == 0 { "src/" } else { "" };
        files.push(json!(format!(
            "{prefix}torchzimtohrli/gpu-capabilities.json"
        )));
        files.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    }
    let accepted = run(&current, None);
    let mut latest = current.clone();
    latest["build"]["python"] = json!("3.15.2");
    run(
        &latest,
        Some("expected the reviewed Linux CPU build matrix"),
    );
    latest["build"]["packages"]["torch"] = json!("2.15.0+cpu");
    run(&latest, None);

    // Removing both requirements or both declarations must not switch the
    // new candidate back to a prior development profile.
    for indices in [&[0usize][..], &[1][..], &[0, 1][..]] {
        let mut missing = current.clone();
        let mut unsplit = current.clone();
        for &i in indices {
            missing["artifacts"][i]["files"]
                .as_array_mut()
                .unwrap()
                .retain(|p| !p.as_str().unwrap().ends_with("gpu-capabilities.json"));
            unsplit["artifacts"][i]["metadata"]["requires_dist"] = json!(["torch>=2.4.0", metrics]);
        }
        run(&missing, Some("inventory mismatch"));
        run(&unsplit, Some("unexpected release metadata"));
    }

    // Change just one archive at a time and re-pin both it and the outer
    // manifest. The declarations still claim the original, correct contents.
    for (i, name) in names.iter().enumerate() {
        for (from, to) in [
            ("2.15 ;", "2.14 ;"),
            ("2.4.0 ;", "2.3.0 ;"),
            ("< '3.15'", "<= '3.15'"),
            ("3.11,", "3.12,"),
            ("Version: 0.9.10", "Version: 0.9.9"),
            (
                "Provides-Extra: metrics",
                "Provides-Extra: metrics\nRequires-Dist: torch",
            ),
        ] {
            let mut wrong = current.clone();
            let pin =
                candidate_archives::write(root, name, |info, _| *info = info.replace(from, to));
            wrong["artifacts"][i]["sha256"] = json!(pin);
            run(&wrong, Some("incorrect embedded package requirements"));
        }
        for (replacement, reason) in [
            (None, "missing embedded release evidence"),
            (Some("{}".to_owned()), "incorrect embedded GPU declaration"),
        ] {
            let mut wrong = current.clone();
            let pin = candidate_archives::write(root, name, |_, gpu| *gpu = replacement);
            wrong["artifacts"][i]["sha256"] = json!(pin);
            run(&wrong, Some(reason));
        }
        // A loader with the gradient kernels cannot keep the four-kernel
        // declaration. Each later kernel likewise rules out the declaration before it.
        let gradient = "__global__ void bank_adjoint(";
        let grid = "__global__ void bank_adjoint( names = [\"walk\", \"local_grid\"]";
        let sum = "__global__ void bank_adjoint( names = [\"trailing_sum\"] names = [\"walk\", \"local_grid\"]";
        let repeat = "__global__ void bank_adjoint( names = [\"trailing_sum\", \"repeat_sum\"] names = [\"walk\", \"local_grid\"]";
        let six = include_str!("../scripts/gpu_sweep/manifest-six-kernels.json");
        let seven = include_str!("../scripts/gpu_sweep/manifest-seven-kernels.json");
        let eight = include_str!("../scripts/gpu_sweep/manifest-eight-kernels.json");
        let nine = include_str!("../scripts/gpu_sweep/manifest.json");
        let refused = Some("incorrect embedded GPU declaration");
        for (loader, declared, reason) in [
            (gradient, None, refused),
            (gradient, Some(six), None),
            (grid, Some(six), refused),
            (grid, Some(seven), None),
            (grid, Some(eight), refused),
            (sum, Some(seven), refused),
            (sum, Some(eight), None),
            (sum, Some(nine), refused),
            (repeat, Some(eight), refused),
            (repeat, Some(nine), None),
        ] {
            let mut changed = current.clone();
            let pin = candidate_archives::write_with_loader(root, name, loader, |_, gpu| {
                if let Some(text) = declared {
                    *gpu = Some(text.to_owned());
                }
            });
            changed["artifacts"][i]["sha256"] = json!(pin);
            run(&changed, reason);
        }
        // Correct members do not excuse bytes outside the archive itself.
        let after = [&bytes[i][..], &b"x"[..]].concat();
        let mut padded = vec![after];
        if i == 0 {
            let mut tar = Vec::new();
            flate2::read::GzDecoder::new(&bytes[i][..]).read_to_end(&mut tar).unwrap();
            // A second archive after the end of the first, in the same gzip member.
            let mut changed = vec![tar.repeat(2)];
            // A byte after the first file.
            let mut header = tar::Header::new_old();
            header.as_mut_bytes().copy_from_slice(&tar[..512]);
            let end = 512 + usize::try_from(header.size().unwrap()).unwrap();
            assert_ne!(end % 512, 0);
            let mut after_file = tar.clone();
            after_file[end] = b'x';
            changed.push(after_file);
            // A byte in the unused end of its header.
            header.as_mut_bytes()[511] = b'x';
            header.set_cksum();
            changed.push([header.as_bytes(), &tar[512..]].concat());
            for tar in changed {
                let mut gzip =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
                gzip.write_all(&tar).unwrap();
                padded.push(gzip.finish().unwrap());
            }
        } else {
            padded.push([&b"x"[..], &bytes[i][..]].concat());
        }
        for padded in padded {
            fs::write(root.join(name), &padded).unwrap();
            let mut wrong = current.clone();
            wrong["artifacts"][i]["sha256"] = json!(hash(&padded));
            run(&wrong, Some("invalid candidate archive"));
        }
        fs::write(root.join(name), &bytes[i]).unwrap();
        assert_eq!(run(&current, None), accepted);
    }
}

#[test]
fn published_releases_keep_their_backend_split_torch_and_gpu_declaration() {
    keeps_its_profile(
        "0.9.5",
        "0.13.13",
        "__global__ void bank(",
        include_str!("../scripts/gpu_sweep/manifest-four-kernels.json"),
    );
    keeps_its_profile(
        "0.9.6",
        "0.13.10",
        "names = [\"trailing_sum\"]",
        include_str!("../scripts/gpu_sweep/manifest-eight-kernels.json"),
    );
    // 0.9.7 and 0.9.9 declare the same nine kernels as the candidate.
    for version in ["0.9.7", "0.9.9"] {
        keeps_its_profile(
            version,
            "0.13.10",
            "names = [\"trailing_sum\", \"repeat_sum\"]",
            include_str!("../scripts/gpu_sweep/manifest.json"),
        );
    }
}

/// The published archives declare the kernels that their own loader needs, and pass with
/// neither another backend nor another release's version or declaration.
fn keeps_its_profile(version: &str, other_backend: &str, loader: &str, kernels: &str) {
    let dir = Scratch::new();
    let root = &dir.0;
    let names = [
        format!("torchzimtohrli-{version}.tar.gz"),
        format!("torchzimtohrli-{version}-py3-none-any.whl"),
    ];
    let run = |doc: &Value, failure| {
        probe_versioned(root, &save(root, doc), None, &names[0], &names[1], failure)
    };
    let write = |name: &str, edit: &dyn Fn(&mut String, &mut Option<String>)| {
        candidate_archives::write_with_loader(root, name, loader, |info, gpu| {
            *gpu = Some(kernels.to_owned());
            edit(info, gpu);
        })
    };
    let metrics = r#"torchmetrics>=1.9; extra == "metrics""#;
    let mut plain = control_version(root, version, ">=3.11,<3.16", "torch>=2.4.0", metrics);
    for (i, name) in names.iter().enumerate() {
        plain["artifacts"][i]["sha256"] = json!(write(name, &|_, _| {}));
    }
    let mut undeclared = plain.clone();
    for row in undeclared["artifacts"].as_array_mut().unwrap() {
        row["metadata"]["requires_dist"] = json!([
            r#"torch>=2.15; python_full_version >= "3.15""#,
            r#"torch>=2.4.0; python_full_version < "3.15""#,
            metrics,
        ]);
    }
    let mut published = undeclared.clone();
    for (i, prefix) in ["src/", ""].into_iter().enumerate() {
        let files = published["artifacts"][i]["files"].as_array_mut().unwrap();
        files.push(json!(format!("{prefix}torchzimtohrli/gpu-capabilities.json")));
        files.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    }
    run(&published, None);
    // No published release has C loops.
    let mut compiled = published.clone();
    declare_loops(&mut compiled);
    run(&compiled, Some("inventory mismatch"));
    run(&plain, Some("unexpected release metadata"));
    run(&undeclared, Some("inventory mismatch"));
    let mut wrong_backend = published.clone();
    wrong_backend["build"]["packages"]["uv-build"] = json!(other_backend);
    run(
        &wrong_backend,
        Some("expected the reviewed Linux CPU build matrix"),
    );
    // We open these archives too, so correct declarations outside them are not enough.
    for (i, name) in names.iter().enumerate() {
        let original = fs::read(root.join(name)).unwrap();
        let label = format!("Version: {version}");
        for (from, to) in [("2.4.0 ;", "2.3.0 ;"), (&*label, "Version: 0.9.10")] {
            let mut wrong = published.clone();
            wrong["artifacts"][i]["sha256"] =
                json!(write(name, &|info, _| *info = info.replace(from, to)));
            run(&wrong, Some("incorrect embedded package requirements"));
        }
        // The declaration of another release: the candidate's, or 0.9.6's where they are the same.
        let candidate = include_str!("../scripts/gpu_sweep/manifest.json");
        let eight = include_str!("../scripts/gpu_sweep/manifest-eight-kernels.json");
        let other = if kernels == candidate { eight } else { candidate };
        for (declared, reason) in [
            (None, "missing embedded release evidence"),
            (Some(other), "incorrect embedded GPU declaration"),
            (Some("{}"), "incorrect embedded GPU declaration"),
        ] {
            let mut wrong = published.clone();
            wrong["artifacts"][i]["sha256"] =
                json!(write(name, &|_, gpu| *gpu = declared.map(str::to_owned)));
            run(&wrong, Some(reason));
        }
        fs::write(root.join(name), &original).unwrap();
        run(&published, None);
    }
}

#[test]
fn split_torch_requires_both_floors_and_the_matching_build() {
    let dir = Scratch::new();
    let root = &dir.0;
    let version = "0.9.4";
    let sdist = format!("torchzimtohrli-{version}.tar.gz");
    let wheel = format!("torchzimtohrli-{version}-py3-none-any.whl");
    let run = |doc: &Value, failure| {
        probe_versioned(root, &save(root, doc), None, &sdist, &wheel, failure)
    };
    let metrics = r#"torchmetrics>=1.9; extra == "metrics""#;
    let modern = r#"torch>=2.15; python_full_version >= "3.15""#;
    let earlier = r#"torch>=2.4.0; python_full_version < "3.15""#;
    let original = control_version(root, version, ">=3.11,<3.16", "torch>=2.4.0", metrics);
    let mut split = original.clone();
    for row in split["artifacts"].as_array_mut().unwrap() {
        row["metadata"]["requires_dist"] = json!([modern, earlier, metrics]);
    }
    let accepted = run(&split, None);
    let source = root.join("src");
    fs::create_dir(&source).unwrap();
    for module in MODULES {
        fs::write(source.join(format!("{module}.py")), module).unwrap();
    }
    fs::write(source.join("py.typed"), "").unwrap();
    let mut gpu = split.clone();
    for (index, prefix) in ["src/torchzimtohrli", "torchzimtohrli"]
        .into_iter()
        .enumerate()
    {
        let files = gpu["artifacts"][index]["files"].as_array_mut().unwrap();
        files.push(json!(format!("{prefix}/gpu-capabilities.json")));
        files.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        if index == 0 {
            run(&gpu, Some("inventory mismatch"));
        }
    }
    let check_gpu = |failure| {
        probe_versioned(
            root,
            &save(root, &gpu),
            Some(&source),
            &sdist,
            &wheel,
            failure,
        )
    };
    let manifest = source.join("gpu-capabilities.json");
    check_gpu(Some("gpu-capabilities.json: missing or inaccessible file"));
    fs::write(&manifest, b"{}").unwrap();
    check_gpu(Some("gpu-capabilities.json: SHA-256 mismatch"));
    fs::write(
        &manifest,
        include_bytes!("../scripts/gpu_sweep/manifest-four-kernels.json"),
    )
    .unwrap();
    check_gpu(None);
    let mut old = original.clone();
    for index in [0, 1] {
        old["artifacts"][index]["files"] = gpu["artifacts"][index]["files"].clone();
    }
    run(&old, Some("unexpected release metadata"));
    let matrix = Some("expected the reviewed Linux CPU build matrix");
    let mut latest = split.clone();
    latest["build"]["python"] = json!("3.15.2");
    run(&latest, matrix);
    latest["build"]["packages"]["torch"] = json!("2.15.0+cpu");
    run(&latest, None);
    latest["build"]["python"] = json!("3.13.18");
    run(&latest, matrix);

    for wrong in [
        json!([modern, modern, metrics]),
        json!([modern, earlier, earlier, metrics]),
        json!([modern, metrics]),
        json!([modern, earlier]),
        json!([modern.replace("2.15", "2.14"), earlier, metrics]),
        json!([modern.replace(" >= ", " > "), earlier, metrics]),
        json!([modern, earlier.replace("<", "<="), metrics]),
        json!([
            modern,
            earlier.replace("python_full_version", "python_version"),
            metrics
        ]),
    ] {
        let mut changed = split.clone();
        for row in changed["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["requires_dist"] = wrong.clone();
        }
        run(&changed, Some("unexpected release metadata"));
    }
    let mut mixed = split.clone();
    mixed["artifacts"][1] = original["artifacts"][1].clone();
    run(
        &mixed,
        Some("archive metadata or module digest disagreement"),
    );
    assert_eq!(run(&split, None), accepted);

    let mut prior = control_version(root, "0.9.3", ">=3.11,<3.16", "torch>=2.4.0", metrics);
    for row in prior["artifacts"].as_array_mut().unwrap() {
        row["metadata"]["requires_dist"] = json!([modern, earlier, metrics]);
    }
    probe_versioned(
        root,
        &save(root, &prior),
        None,
        "torchzimtohrli-0.9.3.tar.gz",
        "torchzimtohrli-0.9.3-py3-none-any.whl",
        Some("unexpected release metadata"),
    );
}

#[test]
fn accept_0_9_1_through_0_9_4_optional_metrics_and_reject_legacy_or_mixed_versions() {
    let dir = Scratch::new();
    let root = &dir.0;
    let source = root.join("private-marker-09x");
    write_source_dir(&source, Some(b""));

    for (
        version,
        prior_version,
        requires_python_variants,
        torch_req,
        wrong_requires_python_variants,
        wrong_torch_req,
    ) in [
        (
            "0.9.1",
            "0.9.0",
            ["<3.16,>=3.12", ">=3.12,<3.16"],
            "torch>=2.14.1",
            ["<3.16,>=3.11", ">=3.11,<3.16"],
            "torch>=2.4.0",
        ),
        (
            "0.9.2",
            "0.9.1",
            ["<3.16,>=3.12", ">=3.12,<3.16"],
            "torch>=2.14.1",
            ["<3.16,>=3.11", ">=3.11,<3.16"],
            "torch>=2.4.0",
        ),
        (
            "0.9.3",
            "0.9.2",
            ["<3.16,>=3.11", ">=3.11,<3.16"],
            "torch>=2.4.0",
            ["<3.16,>=3.12", ">=3.12,<3.16"],
            "torch>=2.14.1",
        ),
        (
            "0.9.4",
            "0.9.3",
            ["<3.16,>=3.11", ">=3.11,<3.16"],
            "torch>=2.4.0",
            ["<3.16,>=3.12", ">=3.12,<3.16"],
            "torch>=2.14.1",
        ),
    ] {
        let sdist = format!("torchzimtohrli-{version}.tar.gz");
        let wheel = format!("torchzimtohrli-{version}-py3-none-any.whl");

        for requires_python in requires_python_variants {
            for req in [
                r#"torchmetrics>=1.9; extra == "metrics""#,
                "torchmetrics>=1.9; extra == 'metrics'",
                r#"torchmetrics>=1.9 ; extra == "metrics""#,
                "torchmetrics>=1.9 ; extra == 'metrics'",
            ] {
                let manifest = control_version(root, version, requires_python, torch_req, req);
                let pin = save(root, &manifest);
                probe_versioned(root, &pin, None, &sdist, &wheel, None);
                probe_versioned(root, &pin, Some(&source), &sdist, &wheel, None);
            }
        }

        let original = control_version(
            root,
            version,
            requires_python_variants[1],
            torch_req,
            r#"torchmetrics>=1.9; extra == "metrics""#,
        );
        let pin = save(root, &original);
        let expected = probe_versioned(root, &pin, Some(&source), &sdist, &wheel, None);

        // A fresh manifest digest cannot authorize a different release's backend.
        let mut wrong_backend = original.clone();
        wrong_backend["build"]["packages"]["uv-build"] =
            json!(if version == "0.9.4" { "0.13.8" } else { "0.13.10" });
        probe_versioned(
            root,
            &save(root, &wrong_backend),
            None,
            &sdist,
            &wheel,
            Some("expected the reviewed Linux CPU build matrix"),
        );

        // Cross-release Python/Torch floors (both producer `<3.16,>=X` and
        // `>=X,<3.16` orderings), uncapped Python, and capped Torch must block.
        for bad_python in [
            wrong_requires_python_variants[0],
            wrong_requires_python_variants[1],
            ">=3.11",
        ] {
            let mut wrong_py = original.clone();
            for row in wrong_py["artifacts"].as_array_mut().unwrap() {
                row["metadata"]["requires_python"] = json!(bad_python);
            }
            probe_versioned(
                root,
                &save(root, &wrong_py),
                None,
                &sdist,
                &wheel,
                Some("unexpected release metadata"),
            );
        }
        for bad_torch in [wrong_torch_req, "torch<2.5,>=2.4.0"] {
            let mut wrong_t = original.clone();
            for row in wrong_t["artifacts"].as_array_mut().unwrap() {
                row["metadata"]["requires_dist"][0] = json!(bad_torch);
            }
            probe_versioned(
                root,
                &save(root, &wrong_t),
                None,
                &sdist,
                &wheel,
                Some("unexpected release metadata"),
            );
        }

        // Optional-metrics releases must reject the legacy profile (omitting provides_extra and py.typed)
        // as well as both partial profiles (py.typed omitted from both archives, or metrics extra omitted
        // with py.typed kept).
        let mut legacy = original.clone();
        for (index, marker) in [
            (0, "src/torchzimtohrli/py.typed"),
            (1, "torchzimtohrli/py.typed"),
        ] {
            let row = &mut legacy["artifacts"][index];
            row["metadata"]
                .as_object_mut()
                .unwrap()
                .remove("provides_extra")
                .unwrap();
            row["metadata"]["requires_dist"][1] = json!("torchmetrics>=1.9");
            row["files"]
                .as_array_mut()
                .unwrap()
                .retain(|v| v.as_str() != Some(marker));
        }
        probe_versioned(
            root,
            &save(root, &legacy),
            None,
            &sdist,
            &wheel,
            Some("unexpected release metadata"),
        );

        let mut missing_typed_both = original.clone();
        for (index, marker) in [
            (0, "src/torchzimtohrli/py.typed"),
            (1, "torchzimtohrli/py.typed"),
        ] {
            missing_typed_both["artifacts"][index]["files"]
                .as_array_mut()
                .unwrap()
                .retain(|v| v.as_str() != Some(marker));
        }
        let expected_sdist_inventory_err = format!("{sdist}: inventory mismatch");
        probe_versioned(
            root,
            &save(root, &missing_typed_both),
            None,
            &sdist,
            &wheel,
            Some(&expected_sdist_inventory_err),
        );

        let mut missing_extra_kept_typed = original.clone();
        for row in missing_extra_kept_typed["artifacts"]
            .as_array_mut()
            .unwrap()
        {
            row["metadata"]
                .as_object_mut()
                .unwrap()
                .remove("provides_extra")
                .unwrap();
            row["metadata"]["requires_dist"][1] = json!("torchmetrics>=1.9");
        }
        probe_versioned(
            root,
            &save(root, &missing_extra_kept_typed),
            None,
            &sdist,
            &wheel,
            Some("unexpected release metadata"),
        );

        // Missing py.typed in either archive or non-empty py.typed in source must block.
        let mut missing_typed = original.clone();
        missing_typed["artifacts"][1]["files"]
            .as_array_mut()
            .unwrap()
            .retain(|v| v.as_str() != Some("torchzimtohrli/py.typed"));
        let expected_inventory_err = format!("{wheel}: inventory mismatch");
        probe_versioned(
            root,
            &save(root, &missing_typed),
            None,
            &sdist,
            &wheel,
            Some(&expected_inventory_err),
        );
        save(root, &original);
        fs::write(source.join("py.typed"), b"private-marker").unwrap();
        probe_versioned(
            root,
            &pin,
            Some(&source),
            &sdist,
            &wheel,
            Some("py.typed: expected a regular empty file"),
        );
        fs::write(source.join("py.typed"), b"").unwrap();

        // Mixed archives (both forward and reverse directions) and metadata version mismatches must block.
        let prior = if prior_version == "0.9.0" {
            control(root)
        } else {
            let (python, torch) = match prior_version {
                "0.9.1" | "0.9.2" => (">=3.12,<3.16", "torch>=2.14.1"),
                "0.9.3" => (">=3.11,<3.16", "torch>=2.4.0"),
                _ => unreachable!(),
            };
            control_version(
                root,
                prior_version,
                python,
                torch,
                r#"torchmetrics>=1.9; extra == "metrics""#,
            )
        };
        let prior_sdist = format!("torchzimtohrli-{prior_version}.tar.gz");
        let prior_wheel = format!("torchzimtohrli-{prior_version}-py3-none-any.whl");
        probe_versioned(root, &save(root, &prior), None, &prior_sdist, &prior_wheel, None);
        let mut mixed_wheel = original.clone();
        mixed_wheel["artifacts"][1] = prior["artifacts"][1].clone();
        let expected_mixed_err = format!("{wheel}: unexpected archive name or order");
        probe_versioned(
            root,
            &save(root, &mixed_wheel),
            None,
            &sdist,
            &prior_wheel,
            Some(&expected_mixed_err),
        );

        let mut reverse_mixed = prior.clone();
        reverse_mixed["artifacts"][1] = original["artifacts"][1].clone();
        let expected_reverse_mixed_err = format!("{prior_wheel}: unexpected archive name or order");
        probe_versioned(
            root,
            &save(root, &reverse_mixed),
            None,
            &prior_sdist,
            &wheel,
            Some(&expected_reverse_mixed_err),
        );

        let mut wrong_meta_version = original.clone();
        for row in wrong_meta_version["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["version"] = json!(prior_version);
        }
        let expected_meta_err = format!("{sdist}: unexpected release metadata");
        probe_versioned(
            root,
            &save(root, &wrong_meta_version),
            None,
            &sdist,
            &wheel,
            Some(&expected_meta_err),
        );

        // Restoring the valid manifest recovers byte-for-byte.
        assert_eq!(save(root, &original), pin);
        assert_eq!(
            probe_versioned(root, &pin, Some(&source), &sdist, &wheel, None),
            expected
        );
    }

    // Legacy 0.9.0 cross-release floor negative control: a 0.9.0 manifest carrying
    // 0.9.3 Python or Torch floors (in either Python specifier order) must block.
    let legacy_090 = control(root);
    let legacy_090_pin = save(root, &legacy_090);
    check(root, &legacy_090_pin, None);
    for bad_python in ["<3.16,>=3.11", ">=3.11,<3.16"] {
        let mut wrong_py = legacy_090.clone();
        for row in wrong_py["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["requires_python"] = json!(bad_python);
        }
        check(
            root,
            &save(root, &wrong_py),
            Some("unexpected release metadata"),
        );
    }
    let mut wrong_torch_090 = legacy_090.clone();
    for row in wrong_torch_090["artifacts"].as_array_mut().unwrap() {
        row["metadata"]["requires_dist"][0] = json!("torch>=2.4.0");
    }
    check(
        root,
        &save(root, &wrong_torch_090),
        Some("unexpected release metadata"),
    );
    assert_eq!(save(root, &legacy_090), legacy_090_pin);
    check(root, &legacy_090_pin, None);

    // Unlisted, prerelease, and sentinel versions must block.
    for bad_version in [
        "0.9.11", "0.9.10rc1", "0.9.9rc1", "0.9.8", "0.9.8rc1", "0.9.7rc1", "0.9.6rc1", "0.9.5rc1", "0.9.4rc1", "0.9.3rc1", "0.9.2rc1", "0.0.0",
    ] {
        let unlisted = control_version(
            root,
            bad_version,
            ">=3.11,<3.16",
            "torch>=2.4.0",
            r#"torchmetrics>=1.9; extra == "metrics""#,
        );
        probe_versioned(
            root,
            &save(root, &unlisted),
            None,
            &format!("torchzimtohrli-{bad_version}.tar.gz"),
            &format!("torchzimtohrli-{bad_version}-py3-none-any.whl"),
            Some("unexpected archive name or order"),
        );
    }
}

#[test]
fn reject_malformed_hex_digests_metadata_and_build_matrix_fields() {
    let dir = Scratch::new();
    let root = &dir.0;
    let original = control(root);
    let pin = save(root, &original);
    check(root, &pin, None);

    // Malformed commit and uv_lock_sha256 even when manifest and CLI pin agree.
    for bad_commit in ["a".repeat(39), "A".repeat(40), "g".repeat(40)] {
        let mut changed = original.clone();
        changed["commit"] = json!(bad_commit);
        let new_pin = save(root, &changed);
        let out = Command::new(env!("CARGO_BIN_EXE_candidate"))
            .arg(root)
            .arg(&new_pin)
            .arg(&bad_commit)
            .arg(hash(b"lock"))
            .arg(hash(SOURCE.as_bytes()))
            .arg(hash(WHEEL.as_bytes()))
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert!(
            report["detail"]
                .as_str()
                .unwrap()
                .contains("source commit"),
            "{report}"
        );
    }
    for bad_lock in ["a".repeat(63), "A".repeat(64), "g".repeat(64)] {
        let mut changed = original.clone();
        changed["uv_lock_sha256"] = json!(bad_lock);
        let new_pin = save(root, &changed);
        let out = Command::new(env!("CARGO_BIN_EXE_candidate"))
            .arg(root)
            .arg(&new_pin)
            .arg(COMMIT)
            .arg(&bad_lock)
            .arg(hash(SOURCE.as_bytes()))
            .arg(hash(WHEEL.as_bytes()))
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert!(
            report["detail"].as_str().unwrap().contains("uv.lock"),
            "{report}"
        );
    }

    // One file under both names satisfies every other check, but it is not a pair of archives.
    let mut one_file = original.clone();
    let shared = hash(SOURCE.as_bytes());
    one_file["artifacts"][1]["sha256"] = json!(shared);
    fs::write(root.join(WHEEL), SOURCE).unwrap();
    let new_pin = save(root, &one_file);
    let out = Command::new(env!("CARGO_BIN_EXE_candidate"))
        .arg(root)
        .arg(&new_pin)
        .arg(COMMIT)
        .arg(hash(b"lock"))
        .arg(&shared)
        .arg(&shared)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "BLOCKED wheel and source archive must have distinct digests\n"
    );
    fs::write(root.join(WHEEL), WHEEL).unwrap();

    // Malformed module_sha256 and licenses_sha256 digests (matching across both archives).
    for bad_digest in ["a".repeat(63), "A".repeat(64), "g".repeat(64)] {
        let mut bad_mod = original.clone();
        for row in bad_mod["artifacts"].as_array_mut().unwrap() {
            row["module_sha256"]["metric.py"] = json!(bad_digest);
        }
        check(root, &save(root, &bad_mod), Some("invalid module digests"));

        let mut bad_lic = original.clone();
        for row in bad_lic["artifacts"].as_array_mut().unwrap() {
            row["metadata"]["licenses_sha256"]["LICENSE"] = json!(bad_digest);
        }
        check(root, &save(root, &bad_lic), Some("invalid license digests"));
    }

    // Single-field metadata and build matrix tampering.
    for (field, value) in [
        ("name", json!("other")),
        ("license", json!("MIT")),
        ("requires_python", json!(">=3.11")),
    ] {
        let mut changed = original.clone();
        for row in changed["artifacts"].as_array_mut().unwrap() {
            row["metadata"][field] = value.clone();
        }
        check(
            root,
            &save(root, &changed),
            Some("unexpected release metadata"),
        );
    }
    for (pointer, value) in [
        ("/build/python", json!("3.11.0")),
        ("/build/system", json!("Darwin")),
        ("/build/machine", json!("aarch64")),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        check(
            root,
            &save(root, &changed),
            Some("expected the reviewed Linux CPU build matrix"),
        );
    }

    assert_eq!(save(root, &original), pin);
    check(root, &pin, None);
}
