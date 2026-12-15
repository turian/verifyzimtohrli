//! Check a private distribution handoff without installing or importing the candidate.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, path::Path, process::ExitCode};

const SDIST: &str = "torchzimtohrli-0.9.0.tar.gz";
const WHEEL: &str = "torchzimtohrli-0.9.0-py3-none-any.whl";
const MODULES: [&str; 11] = [
    "__init__.py",
    "_alignment.py",
    "_api.py",
    "_cuda_fused.py",
    "_filterbank.py",
    "_inputs.py",
    "_nsim.py",
    "_perceptual.py",
    "_resonator.py",
    "functional.py",
    "metric.py",
];
const LICENSES: [&str; 2] = ["LICENSE", "THIRD_PARTY_NOTICES.md"];

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    commit: String,
    uv_lock_sha256: String,
    build: Build,
    artifacts: [Archive; 2],
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Build {
    python: String,
    system: String,
    machine: String,
    packages: BTreeMap<String, String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    filename: String,
    sha256: String,
    files: Vec<String>,
    module_sha256: BTreeMap<String, String>,
    metadata: Metadata,
    installed_tests: BTreeMap<String, u64>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Metadata {
    name: String,
    version: String,
    requires_python: String,
    requires_dist: [String; 2],
    license: String,
    licenses_sha256: BTreeMap<String, String>,
}

fn hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

// Only fixed names may reach diagnostics. Paths, pins and manifest values are private.
fn pinned(root: &Path, name: &'static str, pin: &str) -> Result<Vec<u8>, String> {
    let path = root.join(name);
    let info = path
        .symlink_metadata()
        .map_err(|_| format!("{name}: missing or inaccessible file"))?;
    if !info.is_file() || info.len() == 0 {
        return Err(format!("{name}: expected a regular nonempty file"));
    }
    let bytes = fs::read(path).map_err(|_| format!("{name}: cannot read file"))?;
    if format!("{:x}", Sha256::digest(&bytes)) != pin {
        return Err(format!("{name}: SHA-256 mismatch"));
    }
    Ok(bytes)
}

fn files(wheel: bool) -> Vec<String> {
    let package = if wheel {
        "torchzimtohrli"
    } else {
        "src/torchzimtohrli"
    };
    let mut files = MODULES.map(|name| format!("{package}/{name}")).to_vec();
    if wheel {
        let info = "torchzimtohrli-0.9.0.dist-info";
        files.extend(["METADATA", "RECORD", "WHEEL"].map(|f| format!("{info}/{f}")));
        files.extend(LICENSES.map(|f| format!("{info}/licenses/{f}")));
    } else {
        files.extend(
            [
                "PKG-INFO",
                "README.md",
                "pyproject.toml",
                "pyproject.toml.orig",
            ]
            .map(String::from),
        );
        files.extend(LICENSES.map(String::from));
    }
    files.sort();
    files
}

fn validate(row: &Archive, name: &'static str, pin: &str) -> Result<(), String> {
    if row.filename != name {
        return Err(format!("{name}: unexpected archive name or order"));
    }
    if row.sha256 != pin {
        return Err(format!(
            "{name}: manifest digest disagrees with archive pin"
        ));
    }
    let expected = files(name == WHEEL);
    if expected != row.files {
        let i = expected
            .iter()
            .zip(&row.files)
            .take_while(|(a, b)| a == b)
            .count();
        return Err(format!("{name}: inventory mismatch at index {i}"));
    }
    let tests = &row.installed_tests;
    if !tests
        .keys()
        .map(String::as_str)
        .eq(["test_api", "test_metric", "test_wav"])
        || tests.values().any(|&n| n == 0)
    {
        return Err(format!("{name}: missing installed test evidence"));
    }
    let metadata = &row.metadata;
    for (kind, digests, names) in [
        ("module", &row.module_sha256, MODULES.as_slice()),
        ("license", &metadata.licenses_sha256, LICENSES.as_slice()),
    ] {
        if !digests.keys().map(String::as_str).eq(names.iter().copied())
            || digests.values().any(|d| !hex(d, 64))
        {
            return Err(format!("{name}: invalid {kind} digests"));
        }
    }
    if metadata.name != "torchzimtohrli"
        || metadata.version != "0.9.0"
        || metadata.license != "Apache-2.0"
        || !matches!(
            metadata.requires_python.as_str(),
            "<3.16,>=3.12" | ">=3.12,<3.16"
        )
        || metadata.requires_dist[0] != "torch>=2.14.1"
        || metadata.requires_dist[1] != "torchmetrics>=1.9"
    {
        return Err(format!("{name}: unexpected release metadata"));
    }
    Ok(())
}

// The workflow supplies a separate, immutable source snapshot. Never join a manifest key.
fn check_source(dir: &Path, declarations: &BTreeMap<String, String>) -> Result<(), String> {
    let dir = dir.components().as_path();
    let invalid = "expected the reviewed source module directory";
    if !dir.symlink_metadata().map_err(|_| invalid)?.is_dir() {
        return Err(invalid.into());
    }
    for entry in fs::read_dir(dir).map_err(|_| invalid)? {
        let name = entry.map_err(|_| invalid)?.file_name();
        if !name.to_str().is_some_and(|n| MODULES.contains(&n)) {
            return Err("unexpected source module inventory".into());
        }
    }
    for name in MODULES {
        let digest = declarations.get(name).ok_or("missing module digest")?;
        pinned(dir, name, digest)?;
    }
    Ok(())
}

fn run() -> Result<Value, String> {
    let args = env::args_os()
        .skip(1)
        .map(|arg| arg.into_string().map_err(|_| "invalid argument encoding"))
        .collect::<Result<Vec<_>, _>>()?;
    let (source, pins) = match args.as_slice() {
        [flag, dir, rest @ ..] if flag == "--source-modules" => (Some(Path::new(dir)), rest),
        pins => (None, pins),
    };
    let [root, manifest_pin, commit, lock, sdist_pin, wheel_pin] = pins else {
        return Err(concat!(
            "usage: candidate [--source-modules DIR] DIR MANIFEST_SHA256 COMMIT ",
            "UV_LOCK_SHA256 SDIST_SHA256 WHEEL_SHA256"
        )
        .into());
    };
    let root = Path::new(root);
    let raw = pinned(root, "manifest.json", manifest_pin)?;
    let report: Manifest =
        serde_json::from_slice(&raw).map_err(|_| "manifest.json: invalid v1 data")?;
    // The v1 producer writes sorted, indented ASCII JSON with a final newline.
    // A round trip after checking the raw digest also rejects duplicate map keys.
    if format!("{:#}\n", json!(report)).as_bytes() != raw.as_slice() {
        return Err("manifest.json: expected the exact v1 encoding and unique fields".into());
    }
    if report.schema != "torchzimtohrli-distributions-v1" {
        return Err("unexpected distribution schema".into());
    }
    if !hex(commit, 40) || &report.commit != commit {
        return Err("manifest.json: invalid or mismatched source commit".into());
    }
    if !hex(lock, 64) || &report.uv_lock_sha256 != lock {
        return Err("manifest.json: invalid or mismatched uv.lock digest".into());
    }
    let build = &report.build;
    if !matches!(
        build.python.as_str(),
        "3.12.16" | "3.13.18" | "3.14.10" | "3.15.2"
    ) || build.system != "Linux"
        || build.machine != "x86_64"
        || json!(build.packages)
            != json!({"torch": "2.14.1+cpu", "torchmetrics": "1.9.0", "uv-build": "0.13.8"})
    {
        return Err("expected the reviewed Linux CPU build matrix".into());
    }
    let [sdist, wheel] = &report.artifacts;
    validate(sdist, SDIST, sdist_pin)?;
    validate(wheel, WHEEL, wheel_pin)?;
    if sdist.metadata != wheel.metadata || sdist.module_sha256 != wheel.module_sha256 {
        return Err("archive metadata or module digest disagreement".into());
    }
    if sdist_pin == wheel_pin {
        return Err("wheel and source archive must have distinct digests".into());
    }
    pinned(root, SDIST, sdist_pin)?;
    pinned(root, WHEEL, wheel_pin)?;
    let mut result = json!({
        "schema": "candidate-identity-v1", "identity": "MATCH", "qualification": "UNMEASURED",
        "manifest_sha256": manifest_pin, "commit": commit, "uv_lock_sha256": lock,
        "sdist_sha256": sdist_pin, "wheel_sha256": wheel_pin
    });
    if let Some(dir) = source {
        // validate() has checked both complete maps and we already required equality.
        check_source(dir, &sdist.module_sha256)?;
        result["source_modules_checked"] = json!(MODULES.len());
    }
    Ok(result)
}

fn main() -> ExitCode {
    match run() {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(detail) => {
            eprintln!("BLOCKED {detail}");
            println!(
                "{}",
                json!({"schema": "candidate-identity-v1", "identity": "BLOCKED",
                "qualification": "UNMEASURED", "detail": detail})
            );
            ExitCode::from(2)
        }
    }
}
