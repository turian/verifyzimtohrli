//! Check a private distribution handoff without installing or importing the candidate.
#![forbid(unsafe_code)]

#[path = "../../scripts/archive_requirements.rs"]
mod archive_requirements;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, path::Path, process::ExitCode};
use verifyzimtohrli::hex::to_hex;

#[derive(Clone, Copy)]
struct Release {
    version: &'static str,
    uv_build: &'static str,
    sdist: &'static str,
    wheel: &'static str,
    dist_info: &'static str,
    require_optional_metrics: bool,
    torch_requirement: &'static str,
    requires_python: [&'static str; 2],
}

const RELEASES: [Release; 10] = [
    Release {
        version: "0.9.0",
        uv_build: "0.13.8",
        sdist: "torchzimtohrli-0.9.0.tar.gz",
        wheel: "torchzimtohrli-0.9.0-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.0.dist-info",
        require_optional_metrics: false,
        torch_requirement: "torch>=2.14.1",
        requires_python: ["<3.16,>=3.12", ">=3.12,<3.16"],
    },
    Release {
        version: "0.9.1",
        uv_build: "0.13.8",
        sdist: "torchzimtohrli-0.9.1.tar.gz",
        wheel: "torchzimtohrli-0.9.1-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.1.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.14.1",
        requires_python: ["<3.16,>=3.12", ">=3.12,<3.16"],
    },
    Release {
        version: "0.9.2",
        uv_build: "0.13.8",
        sdist: "torchzimtohrli-0.9.2.tar.gz",
        wheel: "torchzimtohrli-0.9.2-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.2.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.14.1",
        requires_python: ["<3.16,>=3.12", ">=3.12,<3.16"],
    },
    Release {
        version: "0.9.3",
        uv_build: "0.13.8",
        sdist: "torchzimtohrli-0.9.3.tar.gz",
        wheel: "torchzimtohrli-0.9.3-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.3.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.4.0",
        requires_python: ["<3.16,>=3.11", ">=3.11,<3.16"],
    },
    Release {
        version: "0.9.4",
        uv_build: "0.13.10",
        sdist: "torchzimtohrli-0.9.4.tar.gz",
        wheel: "torchzimtohrli-0.9.4-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.4.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.4.0",
        requires_python: ["<3.16,>=3.11", ">=3.11,<3.16"],
    },
    Release {
        version: "0.9.5",
        uv_build: "0.13.10",
        sdist: "torchzimtohrli-0.9.5.tar.gz",
        wheel: "torchzimtohrli-0.9.5-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.5.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.4.0",
        requires_python: ["<3.16,>=3.11", ">=3.11,<3.16"],
    },
    Release {
        version: "0.9.6",
        uv_build: "0.13.13",
        sdist: "torchzimtohrli-0.9.6.tar.gz",
        wheel: "torchzimtohrli-0.9.6-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.6.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.4.0",
        requires_python: ["<3.16,>=3.11", ">=3.11,<3.16"],
    },
    Release {
        version: "0.9.7",
        uv_build: "0.13.13",
        sdist: "torchzimtohrli-0.9.7.tar.gz",
        wheel: "torchzimtohrli-0.9.7-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.7.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.4.0",
        requires_python: ["<3.16,>=3.11", ">=3.11,<3.16"],
    },
    Release {
        version: "0.9.9",
        uv_build: "0.13.13",
        sdist: "torchzimtohrli-0.9.9.tar.gz",
        wheel: "torchzimtohrli-0.9.9-py3-none-any.whl",
        dist_info: "torchzimtohrli-0.9.9.dist-info",
        require_optional_metrics: true,
        torch_requirement: "torch>=2.4.0",
        requires_python: ["<3.16,>=3.11", ">=3.11,<3.16"],
    },
    Release {
        version: env!("CARGO_PKG_VERSION"),
        uv_build: "0.13.13",
        sdist: concat!("torchzimtohrli-", env!("CARGO_PKG_VERSION"), ".tar.gz"),
        wheel: concat!(
            "torchzimtohrli-",
            env!("CARGO_PKG_VERSION"),
            "-py3-none-any.whl"
        ),
        dist_info: concat!("torchzimtohrli-", env!("CARGO_PKG_VERSION"), ".dist-info"),
        require_optional_metrics: true,
        torch_requirement: "torch>=2.4.0",
        requires_python: ["<3.16,>=3.11", ">=3.11,<3.16"],
    },
];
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
// From 0.9.10 on: the C sample loops, their loader and one compiled file per system.
const LOOPS: &str = "_cpu_loops.py";
const LOOPS_SOURCE: &str = "_cpu_loops.c";
const LIBRARIES: [&str; 4] = [
    "_cpu_loops-linux-aarch64.bin",
    "_cpu_loops-linux-x86_64.bin",
    "_cpu_loops-macos-arm64.bin",
    "_cpu_loops-windows-x86_64.bin",
];
const LICENSES: [&str; 2] = ["LICENSE", "THIRD_PARTY_NOTICES.md"];
const PY_TYPED: &str = "py.typed";
const CAPABILITIES: &str = "gpu-capabilities.json";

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    library_sha256: Option<BTreeMap<String, String>>,
    module_sha256: BTreeMap<String, String>,
    metadata: Metadata,
    installed_tests: BTreeMap<String, u64>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Metadata {
    name: String,
    version: String,
    #[serde(
        default,
        deserialize_with = "deserialize_present_extras",
        skip_serializing_if = "Option::is_none"
    )]
    provides_extra: Option<Vec<String>>,
    requires_python: String,
    requires_dist: Vec<String>,
    license: String,
    licenses_sha256: BTreeMap<String, String>,
}

/// The checked modules in sorted order.
fn modules(compiled: bool) -> Vec<&'static str> {
    let mut names = MODULES.to_vec();
    if compiled {
        names.push(LOOPS);
        names.sort_unstable();
    }
    names
}

fn deserialize_present_extras<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Vec::<String>::deserialize(deserializer).map(Some)
}

fn is_metrics_extra_requirement(req: &str) -> bool {
    matches!(
        req,
        r#"torchmetrics>=1.9; extra == "metrics""#
            | "torchmetrics>=1.9; extra == 'metrics'"
            | r#"torchmetrics>=1.9 ; extra == "metrics""#
            | "torchmetrics>=1.9 ; extra == 'metrics'"
    )
}

// The producer writes sorted strings from packaging.Requirement, so 2.15
// precedes 2.4.0 in the manifest even though it applies to newer interpreters.
fn split_torch(release: Release, metadata: &Metadata) -> bool {
    matches!(
        release.version,
        "0.9.4" | "0.9.5" | "0.9.6" | "0.9.7" | "0.9.9" | env!("CARGO_PKG_VERSION")
    )
        && metadata.requires_dist
            == [
                r#"torch>=2.15; python_full_version >= "3.15""#,
                r#"torch>=2.4.0; python_full_version < "3.15""#,
                r#"torchmetrics>=1.9; extra == "metrics""#,
            ]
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
    if to_hex(Sha256::digest(&bytes)) != pin {
        return Err(format!("{name}: SHA-256 mismatch"));
    }
    Ok(bytes)
}

fn empty_marker(root: &Path, name: &'static str) -> Result<(), String> {
    let path = root.join(name);
    let info = path
        .symlink_metadata()
        .map_err(|_| format!("{name}: missing or inaccessible file"))?;
    if !info.is_file() {
        return Err(format!("{name}: expected a regular empty file"));
    }
    if info.len() != 0 {
        return Err(format!("{name}: expected a regular empty file"));
    }
    let bytes = fs::read(path).map_err(|_| format!("{name}: cannot read file"))?;
    if !bytes.is_empty() {
        return Err(format!("{name}: expected a regular empty file"));
    }
    Ok(())
}

fn select_release(sdist: &Archive) -> Result<Release, String> {
    RELEASES
        .into_iter()
        .find(|release| sdist.filename == release.sdist)
        .ok_or_else(|| "unexpected archive name or order".into())
}

fn files(
    release: Release,
    wheel: bool,
    typed_marker: bool,
    capabilities: bool,
    compiled: bool,
) -> Vec<String> {
    let package = if wheel {
        "torchzimtohrli"
    } else {
        "src/torchzimtohrli"
    };
    let mut names = modules(compiled);
    if compiled {
        names.push(LOOPS_SOURCE);
        names.extend(LIBRARIES);
    }
    let mut files: Vec<_> = names.iter().map(|name| format!("{package}/{name}")).collect();
    if typed_marker {
        files.push(format!("{package}/{PY_TYPED}"));
    }
    if capabilities {
        files.push(format!("{package}/{CAPABILITIES}"));
    }
    if wheel {
        let info = release.dist_info;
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

fn validate(
    row: &Archive,
    release: Release,
    is_wheel: bool,
    pin: &str,
    capabilities: bool,
    compiled: bool,
) -> Result<bool, String> {
    let name = if is_wheel {
        release.wheel
    } else {
        release.sdist
    };
    if row.filename != name {
        return Err(format!("{name}: unexpected archive name or order"));
    }
    if row.sha256 != pin {
        return Err(format!(
            "{name}: manifest digest disagrees with archive pin"
        ));
    }
    let metadata = &row.metadata;
    let optional_metrics = match metadata.provides_extra.as_deref() {
        None if !release.require_optional_metrics => false,
        Some([extra]) if extra.as_str() == "metrics" => true,
        _ => return Err(format!("{name}: unexpected release metadata")),
    };
    let valid_requirements = match metadata.requires_dist.as_slice() {
        [torch, metrics] if torch.as_str() == release.torch_requirement => {
            if optional_metrics {
                is_metrics_extra_requirement(metrics.as_str())
            } else {
                metrics.as_str() == "torchmetrics>=1.9"
            }
        }
        _ => optional_metrics && split_torch(release, metadata),
    };
    if metadata.name != "torchzimtohrli"
        || metadata.version != release.version
        || metadata.license != "Apache-2.0"
        || !release
            .requires_python
            .contains(&metadata.requires_python.as_str())
        || !valid_requirements
        || (capabilities && !split_torch(release, metadata))
    {
        return Err(format!("{name}: unexpected release metadata"));
    }
    let expected = files(release, is_wheel, optional_metrics, capabilities, compiled);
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
    if row.library_sha256.is_some() != compiled {
        return Err(format!("{name}: invalid library digests"));
    }
    let libraries = row.library_sha256.iter().map(|digests| ("library", digests, LIBRARIES.to_vec()));
    for (kind, digests, names) in [
        ("module", &row.module_sha256, modules(compiled)),
        ("license", &metadata.licenses_sha256, LICENSES.to_vec()),
    ]
    .into_iter()
    .chain(libraries)
    {
        if !digests.keys().map(String::as_str).eq(names.iter().copied())
            || digests.values().any(|d| !hex(d, 64))
        {
            return Err(format!("{name}: invalid {kind} digests"));
        }
    }
    Ok(optional_metrics)
}

// The workflow supplies a separate, immutable source snapshot. Never join a manifest key.
fn check_source(
    dir: &Path,
    declarations: &BTreeMap<String, String>,
    typed_marker: bool,
    capabilities: bool,
    loops_source: Option<&str>,
) -> Result<(), String> {
    let modules = modules(loops_source.is_some());
    let dir = dir.components().as_path();
    let invalid = "expected the reviewed source module directory";
    if !dir.symlink_metadata().map_err(|_| invalid)?.is_dir() {
        return Err(invalid.into());
    }
    for entry in fs::read_dir(dir).map_err(|_| invalid)? {
        let name = entry.map_err(|_| invalid)?.file_name();
        let allowed = name.to_str().is_some_and(|n| {
            modules.contains(&n)
                || (loops_source.is_some() && n == LOOPS_SOURCE)
                || (typed_marker && n == PY_TYPED)
                || (capabilities && n == CAPABILITIES)
        });
        if !allowed {
            return Err("unexpected source module inventory".into());
        }
    }
    for name in modules {
        let digest = declarations.get(name).ok_or("missing module digest")?;
        pinned(dir, name, digest)?;
    }
    if let Some(digest) = loops_source {
        pinned(dir, LOOPS_SOURCE, digest)?;
    }
    if typed_marker {
        empty_marker(dir, PY_TYPED)?;
    }
    if capabilities {
        // The loader matched its declared digest in the loop above.
        let loader = fs::read(dir.join("_cuda_fused.py")).map_err(|_| "unreadable loader")?;
        let manifest = archive_requirements::declaration(&loader);
        pinned(
            dir,
            CAPABILITIES,
            &to_hex(Sha256::digest(manifest)),
        )?;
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
    let [sdist, wheel] = &report.artifacts;
    let release = select_release(sdist)?;
    let build = &report.build;
    let torch = if build.python == "3.15.2" && split_torch(release, &sdist.metadata) {
        "2.15.0+cpu"
    } else {
        "2.14.1+cpu"
    };
    if !matches!(
        build.python.as_str(),
        "3.12.16" | "3.13.18" | "3.14.10" | "3.15.2"
    ) || build.system != "Linux"
        || build.machine != "x86_64"
        || json!(build.packages)
            != json!({"torch": torch, "torchmetrics": "1.9.0", "uv-build": release.uv_build})
    {
        return Err("expected the reviewed Linux CPU build matrix".into());
    }
    // Only 0.9.4 has rehearsals with and without the capability file.
    // A missing declaration in the new candidate cannot select an older profile.
    // We open the archives of every release that must declare its kernels.
    let embedded = matches!(
        release.version,
        "0.9.5" | "0.9.6" | "0.9.7" | "0.9.9" | env!("CARGO_PKG_VERSION")
    );
    let capabilities = embedded
        || (release.version == "0.9.4"
            && wheel
                .files
                .iter()
                .any(|p| p == "torchzimtohrli/gpu-capabilities.json"));
    // Only the new candidate has C loops. Leaving them out cannot select an older profile.
    let compiled = release.version == env!("CARGO_PKG_VERSION");
    let sdist_typed = validate(sdist, release, false, sdist_pin, capabilities, compiled)?;
    let wheel_typed = validate(wheel, release, true, wheel_pin, capabilities, compiled)?;
    if sdist.metadata != wheel.metadata
        || sdist.module_sha256 != wheel.module_sha256
        || sdist.library_sha256 != wheel.library_sha256
        || sdist_typed != wheel_typed
    {
        return Err("archive metadata or module digest disagreement".into());
    }
    if sdist_pin == wheel_pin {
        return Err("wheel and source archive must have distinct digests".into());
    }
    let mut loops_source: Option<String> = None;
    for (name, pin, wheel) in [
        (release.sdist, sdist_pin, false),
        (release.wheel, wheel_pin, true),
    ] {
        let bytes = pinned(root, name, pin)?;
        if embedded {
            let mut embedded = archive_requirements::check(&bytes, wheel, release.version)
                .map_err(|error| format!("{name}: {error}"))?;
            let source = embedded.remove(LOOPS_SOURCE);
            if embedded != sdist.library_sha256.clone().unwrap_or_default()
                || source.is_some() != compiled
                || (wheel && source != loops_source)
            {
                return Err(format!("{name}: unexpected C loops in the archive"));
            }
            loops_source = source;
        }
    }
    let mut result = json!({
        "schema": "candidate-identity-v1", "identity": "MATCH", "qualification": "UNMEASURED",
        "manifest_sha256": manifest_pin, "commit": commit, "uv_lock_sha256": lock,
        "sdist_sha256": sdist_pin, "wheel_sha256": wheel_pin
    });
    if let Some(dir) = source {
        // validate() has checked both complete maps and we already required equality.
        check_source(
            dir,
            &sdist.module_sha256,
            sdist_typed,
            capabilities,
            loops_source.as_deref(),
        )?;
        result["source_modules_checked"] = json!(sdist.module_sha256.len());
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

#[cfg(test)]
mod tests {
    // The last entry follows this crate's version. A version bump must add the
    // previous one as a literal, or this fails.
    #[test]
    fn accepted_versions_are_pinned() {
        assert_eq!(
            super::RELEASES.map(|release| release.version),
            [
                "0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.9", "0.9.10"
            ]
        );
    }
}
