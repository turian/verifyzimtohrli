//! Check Lake package metadata, suite versions, manifest drift and a minimal consumer import.
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

const PACKAGE: &str = "verifyzimtohrli";
const EXPECTED_TARGETS: [&str; 2] = ["VerifyZimtohrli", "PaperChannels"];
const CONSUMER_SOURCE: &str = "\
import VerifyZimtohrli

#check (VerifyZimtohrli.choose : Nat → Nat → Nat → VerifyZimtohrli.Move)
#check @VerifyZimtohrli.mutual_zero_substitution

example : VerifyZimtohrli.choose 1 2 3 = .diagonal := by decide
";
const BROKEN_DECLARATION_SOURCE: &str = "\
import VerifyZimtohrli

#check VerifyZimtohrli.missing_public_declaration
";
const BROKEN_MODULE_SOURCE: &str = "\
import VerifyZimtohrliMissing
";

#[derive(Deserialize)]
struct CargoManifest {
    package: CargoPackage,
}

#[derive(Deserialize)]
struct CargoPackage {
    name: String,
    version: String,
}

#[derive(Deserialize)]
struct CargoLock {
    package: Vec<CargoPackage>,
}

#[derive(Deserialize)]
struct Lakefile {
    name: String,
    version: String,
    #[serde(rename = "defaultTargets")]
    default_targets: Vec<String>,
    #[serde(rename = "licenseFiles", default)]
    license_files: Vec<String>,
    #[serde(rename = "leanOptions")]
    lean_options: LeanOptions,
    lean_lib: Vec<LeanLib>,
}

#[derive(Deserialize)]
struct LeanOptions {
    #[serde(rename = "autoImplicit")]
    auto_implicit: bool,
    #[serde(rename = "relaxedAutoImplicit")]
    relaxed_auto_implicit: bool,
}

#[derive(Deserialize)]
struct LeanLib {
    name: String,
}

#[derive(Deserialize)]
struct ExtractionPins {
    lean: LeanPin,
}

#[derive(Deserialize)]
struct LeanPin {
    version: String,
}

struct MetadataInputs {
    lakefile: String,
    cargo_toml: String,
    cargo_lock: String,
    citation_cff: String,
    lake_manifest: String,
    lean_toolchain: String,
    extraction_toml: String,
}

#[derive(Debug, PartialEq, Eq)]
struct MetadataSummary {
    suite_version: String,
    lean_version: String,
    license_files: Vec<String>,
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Result<Self> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = env::temp_dir().join(format!("{prefix}-{}-{nonce}", process::id()));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}

fn is_sha(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn valid_version(version: &str) -> bool {
    let (core, pre) = match version.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (version, None),
    };
    let mut parts = core.split('.');
    let core_ok = matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(maj), Some(min), Some(pat), None) if digits(maj) && digits(min) && digits(pat)
    );
    let pre_ok = pre.is_none_or(|p| {
        !p.is_empty()
            && p.split('.').all(|seg| {
                !seg.is_empty()
                    && seg
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
    });
    core_ok && pre_ok
}

fn parse_yaml(text: &str) -> Result<Value> {
    let mut doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(text)?;
    doc.apply_merge()?;
    Ok(serde_json::to_value(doc)?)
}

fn check_root_manifest(text: &str) -> Result {
    let manifest: Value = serde_json::from_str(text)?;
    if manifest["name"].as_str() != Some(PACKAGE) {
        return Err(format!("lake-manifest.json package name must be {PACKAGE}").into());
    }
    let version = manifest["version"]
        .as_str()
        .ok_or("lake-manifest.json missing version string")?;
    let parts: Vec<_> = version.split('.').collect();
    if parts.len() != 3 || !parts.into_iter().all(digits) {
        return Err("lake-manifest.json version must be a semantic version".into());
    }
    if manifest["packagesDir"].as_str() != Some(".lake/packages")
        || manifest["lakeDir"].as_str() != Some(".lake")
    {
        return Err("lake-manifest.json must use standard .lake directories".into());
    }
    let packages = manifest["packages"]
        .as_array()
        .ok_or("lake-manifest.json missing packages array")?;
    if !packages.is_empty() {
        return Err("root lake-manifest.json must not declare external packages".into());
    }
    Ok(())
}

fn check_toolchain(toolchain: &str, extraction_toml: &str) -> Result<String> {
    let pins: ExtractionPins = toml::from_str(extraction_toml)?;
    let parts: Vec<_> = pins.lean.version.split('.').collect();
    if !matches!(parts.as_slice(), ["4", minor, patch] if digits(minor) && digits(patch)) {
        return Err("invalid Lean version in extraction.toml".into());
    }
    let expected = format!("leanprover/lean4:v{}", pins.lean.version);
    if toolchain.strip_suffix('\n').unwrap_or(toolchain) != expected {
        return Err(format!("lean-toolchain must pin {expected}").into());
    }
    Ok(pins.lean.version)
}

fn check_metadata(inputs: &MetadataInputs) -> Result<MetadataSummary> {
    let cargo: CargoManifest = toml::from_str(&inputs.cargo_toml)?;
    if cargo.package.name != PACKAGE {
        return Err(format!("Cargo.toml package name must be {PACKAGE}").into());
    }
    let version = cargo.package.version;
    if !valid_version(&version) {
        return Err(format!("invalid suite version {version:?} in Cargo.toml").into());
    }

    let lock: CargoLock = toml::from_str(&inputs.cargo_lock)?;
    let locked_versions: Vec<_> = lock
        .package
        .iter()
        .filter(|pkg| pkg.name == PACKAGE)
        .map(|pkg| pkg.version.as_str())
        .collect();
    if locked_versions != [version.as_str()] {
        return Err(format!(
            "Cargo.lock {PACKAGE} version mismatch: expected [{version:?}], got {locked_versions:?}"
        )
        .into());
    }

    let cff = parse_yaml(&inputs.citation_cff)?;
    if cff["title"].as_str() != Some(PACKAGE) {
        return Err(format!("CITATION.cff title must be {PACKAGE}").into());
    }
    if cff["version"].as_str() != Some(version.as_str()) {
        return Err(format!(
            "CITATION.cff version mismatch: expected {version:?}, got {:?}",
            cff["version"]
        )
        .into());
    }

    let lake: Lakefile = toml::from_str(&inputs.lakefile)?;
    if lake.name != PACKAGE {
        return Err(format!("lakefile.toml package name must be {PACKAGE}").into());
    }
    if lake.version != version {
        return Err(format!(
            "lakefile.toml version mismatch: expected {version:?}, got {:?}",
            lake.version
        )
        .into());
    }
    let expected_targets: Vec<String> = EXPECTED_TARGETS.iter().map(|s| (*s).into()).collect();
    if lake.default_targets != expected_targets {
        return Err(format!(
            "lakefile.toml defaultTargets must be {expected_targets:?}, got {:?}",
            lake.default_targets
        )
        .into());
    }
    if lake.lean_options.auto_implicit || lake.lean_options.relaxed_auto_implicit {
        return Err("lakefile.toml must disable autoImplicit and relaxedAutoImplicit".into());
    }
    let mut libs = BTreeSet::new();
    for lib in &lake.lean_lib {
        if !libs.insert(lib.name.as_str()) {
            return Err(format!("duplicate lean_lib {:?} in lakefile.toml", lib.name).into());
        }
    }
    for target in EXPECTED_TARGETS {
        if !libs.contains(target) {
            return Err(format!("defaultTarget {target:?} missing from [[lean_lib]]").into());
        }
    }

    check_root_manifest(&inputs.lake_manifest)?;
    let lean_version = check_toolchain(&inputs.lean_toolchain, &inputs.extraction_toml)?;

    Ok(MetadataSummary {
        suite_version: version,
        lean_version,
        license_files: lake.license_files,
    })
}

fn check_metadata_dir(dir: &Path) -> Result<MetadataSummary> {
    let inputs = MetadataInputs {
        lakefile: fs::read_to_string(dir.join("lakefile.toml"))?,
        cargo_toml: fs::read_to_string(dir.join("Cargo.toml"))?,
        cargo_lock: fs::read_to_string(dir.join("Cargo.lock"))?,
        citation_cff: fs::read_to_string(dir.join("CITATION.cff"))?,
        lake_manifest: fs::read_to_string(dir.join("lake-manifest.json"))?,
        lean_toolchain: fs::read_to_string(dir.join("lean-toolchain"))?,
        extraction_toml: fs::read_to_string(dir.join("extraction.toml"))?,
    };
    let summary = check_metadata(&inputs)?;
    for file in &summary.license_files {
        if !dir.join(file).is_file() {
            return Err(format!("lakefile.toml license file {file:?} is missing").into());
        }
    }
    Ok(summary)
}

fn mutate_lake_version(lakefile: &str, version: &str) -> Result<String> {
    let old = format!("version = \"{version}\"");
    let new = format!("version = \"{version}-mismatch\"");
    let (before, after) = lakefile
        .split_once(&old)
        .ok_or_else(|| format!("missing {old:?} in lakefile.toml"))?;
    if after.contains(&old) {
        return Err(format!("ambiguous {old:?} in lakefile.toml").into());
    }
    Ok(format!("{before}{new}{after}"))
}

fn consumer_lakefile(repo_path: &str, rev: &str) -> Result<String> {
    let git = serde_json::to_string(repo_path)?;
    let rev = serde_json::to_string(rev)?;
    Ok(format!(
        "name = \"consumer\"\n\
defaultTargets = [\"Consumer\"]\n\
\n\
[leanOptions]\n\
autoImplicit = false\n\
relaxedAutoImplicit = false\n\
\n\
[[require]]\n\
name = \"{PACKAGE}\"\n\
git = {git}\n\
rev = {rev}\n\
\n\
[[lean_lib]]\n\
name = \"Consumer\"\n"
    ))
}

fn check_consumer_manifest(text: &str, expected_rev: &str) -> Result {
    let manifest: Value = serde_json::from_str(text)?;
    let packages = manifest["packages"]
        .as_array()
        .ok_or("consumer lake-manifest.json missing packages array")?;
    let [pkg] = packages.as_slice() else {
        return Err(format!(
            "expected exactly one consumer Lake dependency, got {}",
            packages.len()
        )
        .into());
    };
    if pkg["name"].as_str() != Some(PACKAGE)
        || pkg["type"].as_str() != Some("git")
        || pkg["rev"].as_str() != Some(expected_rev)
    {
        return Err(format!(
            "consumer lake-manifest.json did not resolve {PACKAGE} at {expected_rev}: {pkg}"
        )
        .into());
    }
    Ok(())
}

fn require_broken_import_rejection(output: &Output, token: &str) -> Result {
    if output.status.success() {
        return Err(format!("expected lake build failure for broken import {token:?}").into());
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if !combined.contains(token) {
        return Err(format!("broken import failure did not mention {token:?}:\n{combined}").into());
    }
    Ok(())
}

fn capture(cmd: &mut Command) -> Result<String> {
    let output = cmd.stderr(Stdio::inherit()).output()?;
    if !output.status.success() {
        return Err(format!("{cmd:?} failed with {}", output.status).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn run_checked(cmd: &mut Command) -> Result {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn clear_consumer_artifacts(consumer: &Path) -> Result {
    let lib_dir = consumer.join(".lake/build/lib/lean");
    if !lib_dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(lib_dir)? {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("Consumer."))
        {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn check(root: &Path, work: &Path) -> Result {
    let summary = check_metadata_dir(root)?;

    let actual_lean = capture(Command::new("lean").arg("--version"))?;
    if !actual_lean.contains(&format!("version {},", summary.lean_version)) {
        return Err(format!(
            "active lean binary does not match pinned {}: {actual_lean}",
            summary.lean_version
        )
        .into());
    }

    let head = capture(Command::new("git").current_dir(root).args([
        "rev-parse",
        "--verify",
        "HEAD",
    ]))?;
    if !is_sha(&head) {
        return Err(format!("expected 40-character HEAD commit SHA, got {head:?}").into());
    }
    let shallow = capture(
        Command::new("git")
            .current_dir(root)
            .args(["rev-parse", "--is-shallow-repository"]),
    )?;
    if shallow == "true" {
        return Err(
            "shallow checkout cannot serve Lake git fetch; checkout with fetch-depth: 0".into(),
        );
    }

    // Build the root package in a clean scratch copy and confirm zero manifest drift.
    let clean_root = work.join("root");
    fs::create_dir(&clean_root)?;
    for file in [
        "lakefile.toml",
        "Cargo.toml",
        "Cargo.lock",
        "CITATION.cff",
        "lake-manifest.json",
        "lean-toolchain",
        "extraction.toml",
        "VerifyZimtohrli.lean",
        "PaperChannels.lean",
        "Challenge.lean",
        "Stress.lean",
    ] {
        fs::copy(root.join(file), clean_root.join(file))?;
    }
    for file in &summary.license_files {
        fs::copy(root.join(file), clean_root.join(file))?;
    }
    let committed_manifest = fs::read(clean_root.join("lake-manifest.json"))?;
    run_checked(Command::new("lake").current_dir(&clean_root).arg("build"))?;
    if fs::read(clean_root.join("lake-manifest.json"))? != committed_manifest {
        return Err("lake build mutated lake-manifest.json".into());
    }
    for target in EXPECTED_TARGETS {
        let olean = clean_root.join(format!(".lake/build/lib/lean/{target}.olean"));
        if !olean.is_file() {
            return Err(format!("default target did not produce {}", olean.display()).into());
        }
    }
    if clean_root
        .join(".lake/build/lib/lean/Stress.olean")
        .exists()
    {
        return Err("Stress.olean must not be built by defaultTargets".into());
    }

    // Negative control: reject a mismatched Lake version, then restore and pass.
    let lakefile_path = clean_root.join("lakefile.toml");
    let original_lakefile = fs::read_to_string(&lakefile_path)?;
    fs::write(
        &lakefile_path,
        mutate_lake_version(&original_lakefile, &summary.suite_version)?,
    )?;
    let Err(err) = check_metadata_dir(&clean_root) else {
        return Err("mismatched Lake version unexpectedly passed".into());
    };
    if !err.to_string().contains("lakefile.toml version mismatch") {
        return Err(format!("unexpected error for mismatched Lake version: {err}").into());
    }
    fs::write(&lakefile_path, &original_lakefile)?;
    if check_metadata_dir(&clean_root)? != summary {
        return Err("restored lakefile.toml did not recover the expected metadata".into());
    }

    // Minimal independent Lake consumer pinned to the checked-out commit revision.
    let consumer = work.join("consumer");
    fs::create_dir(&consumer)?;
    fs::copy(root.join("lean-toolchain"), consumer.join("lean-toolchain"))?;
    let canonical_root = fs::canonicalize(root)?;
    let repo_path = canonical_root
        .to_str()
        .ok_or("repository path is not valid UTF-8")?;
    fs::write(
        consumer.join("lakefile.toml"),
        consumer_lakefile(repo_path, &head)?,
    )?;
    let consumer_lean = consumer.join("Consumer.lean");
    fs::write(&consumer_lean, CONSUMER_SOURCE)?;

    run_checked(Command::new("lake").current_dir(&consumer).arg("update"))?;
    let resolved = capture(
        Command::new("git")
            .current_dir(consumer.join(format!(".lake/packages/{PACKAGE}")))
            .args(["rev-parse", "HEAD"]),
    )?;
    if resolved != head {
        return Err(format!("consumer resolved {resolved}, expected {head}").into());
    }
    check_consumer_manifest(
        &fs::read_to_string(consumer.join("lake-manifest.json"))?,
        &head,
    )?;
    run_checked(
        Command::new("lake")
            .current_dir(&consumer)
            .args(["build", "Consumer"]),
    )?;

    // Negative controls: reject a broken public declaration and missing module, then restore.
    for (source, token) in [
        (BROKEN_DECLARATION_SOURCE, "missing_public_declaration"),
        (BROKEN_MODULE_SOURCE, "VerifyZimtohrliMissing"),
    ] {
        fs::write(&consumer_lean, source)?;
        let output = Command::new("lake")
            .current_dir(&consumer)
            .args(["build", "Consumer"])
            .output()?;
        require_broken_import_rejection(&output, token)?;
    }

    fs::write(&consumer_lean, CONSUMER_SOURCE)?;
    clear_consumer_artifacts(&consumer)?;
    run_checked(
        Command::new("lake")
            .current_dir(&consumer)
            .args(["build", "Consumer"]),
    )?;

    // Confirm the tracked root manifest has no drift.
    run_checked(Command::new("git").current_dir(root).args([
        "diff",
        "--exit-code",
        "--",
        "lake-manifest.json",
    ]))?;

    println!(
        "Verified {PACKAGE} {} (Lean {}), zero manifest drift, independent consumer at {head}, and rejected mismatched Lake version and broken public imports before restoring.",
        summary.suite_version, summary.lean_version
    );
    Ok(())
}

fn main() -> ExitCode {
    let run = || -> Result {
        let root = env::current_dir()?;
        let scratch = ScratchDir::new("check-lake")?;
        check(&root, scratch.path())
    };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("check_lake failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    fn repo_inputs() -> MetadataInputs {
        MetadataInputs {
            lakefile: include_str!("../lakefile.toml").into(),
            cargo_toml: include_str!("../Cargo.toml").into(),
            cargo_lock: include_str!("../Cargo.lock").into(),
            citation_cff: include_str!("../CITATION.cff").into(),
            lake_manifest: include_str!("../lake-manifest.json").into(),
            lean_toolchain: include_str!("../lean-toolchain").into(),
            extraction_toml: include_str!("../extraction.toml").into(),
        }
    }

    #[test]
    fn checked_in_metadata_passes_and_rejects_mismatched_lake_version() {
        let inputs = repo_inputs();
        let summary = check_metadata(&inputs).unwrap();
        assert_eq!(summary.suite_version, env!("CARGO_PKG_VERSION"));
        assert!(!summary.lean_version.is_empty());

        let mut bad_lake = repo_inputs();
        bad_lake.lakefile = mutate_lake_version(&bad_lake.lakefile, &summary.suite_version).unwrap();
        let err = check_metadata(&bad_lake).unwrap_err();
        assert!(err.to_string().contains("lakefile.toml version mismatch"));

        // Restoring the original lakefile recovers the passing summary.
        bad_lake.lakefile = inputs.lakefile;
        assert_eq!(check_metadata(&bad_lake).unwrap(), summary);
    }

    #[test]
    fn reject_cross_file_metadata_and_manifest_mutations() {
        let summary = check_metadata(&repo_inputs()).unwrap();
        let version = &summary.suite_version;

        let mut bad_name = repo_inputs();
        bad_name.lakefile = bad_name.lakefile.replace(
            "name = \"verifyzimtohrli\"",
            "name = \"other\"",
        );
        assert!(check_metadata(&bad_name).is_err());

        let mut bad_targets = repo_inputs();
        bad_targets.lakefile = bad_targets.lakefile.replace(
            "defaultTargets = [\"VerifyZimtohrli\", \"PaperChannels\"]",
            "defaultTargets = [\"VerifyZimtohrli\", \"Stress\"]",
        );
        assert!(check_metadata(&bad_targets).is_err());

        let mut auto_implicit = repo_inputs();
        auto_implicit.lakefile = auto_implicit
            .lakefile
            .replace("autoImplicit = false", "autoImplicit = true");
        assert!(check_metadata(&auto_implicit).is_err());

        let mut bad_lock = repo_inputs();
        bad_lock.cargo_lock = bad_lock.cargo_lock.replace(
            &format!("name = \"{PACKAGE}\"\nversion = \"{version}\""),
            &format!("name = \"{PACKAGE}\"\nversion = \"0.0.0\""),
        );
        assert!(check_metadata(&bad_lock).is_err());

        let mut bad_cff = repo_inputs();
        bad_cff.citation_cff = bad_cff
            .citation_cff
            .replace(&format!("version: \"{version}\""), "version: \"0.0.0\"");
        assert!(check_metadata(&bad_cff).is_err());

        let mut bad_manifest = repo_inputs();
        bad_manifest.lake_manifest = bad_manifest
            .lake_manifest
            .replace("\"packages\": []", "\"packages\": [{\"name\": \"extra\"}]");
        assert!(check_metadata(&bad_manifest).is_err());

        let mut bad_toolchain = repo_inputs();
        bad_toolchain.lean_toolchain = "leanprover/lean4:v4.0.0\n".into();
        assert!(check_metadata(&bad_toolchain).is_err());

        let mut trailing_junk = repo_inputs();
        trailing_junk.lean_toolchain.push_str("extra\n");
        assert!(check_metadata(&trailing_junk).is_err());
    }

    #[test]
    fn consumer_config_manifest_and_broken_import_rejection() {
        let rev = "0123456789abcdef0123456789abcdef01234567";
        let toml_text = consumer_lakefile("/tmp/repo", rev).unwrap();
        let parsed: Value = toml::from_str(&toml_text).unwrap();
        assert_eq!(parsed["require"][0]["name"], PACKAGE);
        assert_eq!(parsed["require"][0]["git"], "/tmp/repo");
        assert_eq!(parsed["require"][0]["rev"], rev);

        let good_manifest = format!(
            r#"{{"version":"1.3.0","packages":[{{"type":"git","name":"{PACKAGE}","rev":"{rev}"}}]}}"#
        );
        check_consumer_manifest(&good_manifest, rev).unwrap();
        assert!(check_consumer_manifest(&good_manifest, &"f".repeat(40)).is_err());
        assert!(
            check_consumer_manifest(r#"{"version":"1.3.0","packages":[]}"#, rev).is_err()
        );

        let rejected = Output {
            status: ExitStatus::from_raw(1 << 8),
            stdout: Vec::new(),
            stderr: b"error: Unknown identifier `VerifyZimtohrli.missing_public_declaration`\n"
                .to_vec(),
        };
        require_broken_import_rejection(&rejected, "missing_public_declaration").unwrap();

        let passed_unexpectedly = Output {
            status: ExitStatus::from_raw(0),
            stdout: b"missing_public_declaration".to_vec(),
            stderr: Vec::new(),
        };
        assert!(
            require_broken_import_rejection(&passed_unexpectedly, "missing_public_declaration")
                .is_err()
        );

        let unrelated_failure = Output {
            status: ExitStatus::from_raw(1 << 8),
            stdout: Vec::new(),
            stderr: b"error: unrelated failure\n".to_vec(),
        };
        assert!(
            require_broken_import_rejection(&unrelated_failure, "missing_public_declaration")
                .is_err()
        );
    }
}
