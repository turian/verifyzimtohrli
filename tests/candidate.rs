//! The files are opaque byte controls. These tests never install a package.
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};
use support::Scratch;

const SOURCE: &str = "torchzimtohrli-0.9.0.tar.gz";
const WHEEL: &str = "torchzimtohrli-0.9.0-py3-none-any.whl";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn control(dir: &Path) -> Value {
    let modules = [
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
    let mut hashes = json!({});
    for module in modules {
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
        let mut files = modules.map(|m| format!("{prefix}/{m}.py")).to_vec();
        files.extend(other.into_iter().map(String::from));
        files.sort();
        rows.push(json!({
            "filename": name, "files": files, "sha256": hash(name.as_bytes()),
            "module_sha256": hashes, "installed_tests": {"test_api": 1, "test_metric": 2, "test_wav": 3},
            "metadata": {
                "name": "torchzimtohrli", "version": "0.9.0", "license": "Apache-2.0",
                "licenses_sha256": {"LICENSE": hash(b"license"), "THIRD_PARTY_NOTICES.md": hash(b"notice")},
                "requires_python": "<3.16,>=3.12", "requires_dist": ["torch<2.15,>=2.14.1", "torchmetrics<1.10,>=1.9"]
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
    let out = Command::new(env!("CARGO_BIN_EXE_candidate"))
        .arg(dir)
        .arg(pin)
        .arg(COMMIT)
        .arg(hash(b"lock"))
        .arg(hash(SOURCE.as_bytes()))
        .arg(hash(WHEEL.as_bytes()))
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["qualification"], "UNMEASURED");
    if let Some(reason) = failure {
        for stream in [&out.stdout, &out.stderr] {
            let text = String::from_utf8_lossy(stream);
            assert!(!text.contains(dir.to_str().unwrap()));
            assert!(!text.contains("private-marker"));
            assert!(!text.contains(pin));
        }
        assert_eq!(out.status.code(), Some(2), "{report}");
        assert_eq!(report["identity"], "BLOCKED");
        let detail = report["detail"].as_str().unwrap();
        assert!(detail.contains(reason), "{report}");
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            format!("BLOCKED {detail}\n")
        );
    } else {
        assert!(out.status.success(), "{report}");
        assert_eq!(report["identity"], "MATCH");
        assert_eq!(report["manifest_sha256"], pin);
        assert_eq!(report["wheel_sha256"], hash(WHEEL.as_bytes()));
        assert_eq!(report["sdist_sha256"], hash(SOURCE.as_bytes()));
    }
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
