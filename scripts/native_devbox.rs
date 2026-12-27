//! Native release checks on the Debian devbox. The hosted comparison image
//! remains a recipe pin. This run uses the box's own GCC and bubblewrap.
#[path = "../adapters/reference/bubblewrap.rs"]
mod bubblewrap;

use super::{StepFailure, capture_stdout, prepend_path, run_status, verify_file_digest};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

type Check<T = ()> = Result<T, StepFailure>;

fn blocked(reason: impl ToString) -> StepFailure {
    StepFailure::from_exit(2, reason.to_string())
}

fn unpack(archive: &Path, target: &Path) -> Check {
    fs::create_dir_all(target).map_err(blocked)?;
    run_status(
        Command::new("tar")
            .arg("-xzf")
            .arg(archive)
            .arg("-C")
            .arg(target)
            .args(["--strip-components=1", "--no-same-owner"]),
    )
}

/// Validate and exercise the same pinned matrix without asking uv to install
/// interpreters. `make check-deps` checks uv against all workflow pins.
pub fn tools(archives: &Path, scratch: &Path, deps: &mut Command, adapters: &mut Command) -> Check {
    let uv = scratch.join("native-uv");
    unpack(&archives.join("uv-x86_64-unknown-linux-gnu.tar.gz"), &uv)?;
    if !super::is_executable(&uv.join("uv")) {
        return Err(blocked("missing staged uv executable"));
    }
    deps.env("PATH", prepend_path(&[&uv]).map_err(blocked)?);
    adapters.arg("--staged").arg(archives);
    for tool in ["/usr/bin/gcc", "/usr/bin/g++"] {
        let version = capture_stdout(Command::new(tool).arg("-dumpfullversion"))
            .map_err(|e| blocked(format!("Debian compiler required: {}", e.message)))?;
        if version.trim() != "14.2.0" {
            return Err(blocked(format!("expected {tool} 14.2.0, got {version}")));
        }
        super::output::note(format_args!(
            "Native devbox compiler: {}",
            capture_stdout(Command::new(tool).arg("--version"))?
                .lines()
                .next()
                .unwrap_or("")
        ));
    }
    super::output::note(format_args!(
        "Native isolation: bubblewrap on Debian, hosted image and historical baseline inapplicable"
    ));
    if !super::is_executable(Path::new("/usr/bin/ffmpeg")) {
        super::output::note(format_args!(
            "System FFmpeg absent. Python will report a skip if the two-pass decoder is unavailable on PATH."
        ));
    }
    Ok(())
}

fn pins() -> Check<Value> {
    verifyzimtohrli::json::parse_unique_str(include_str!("../adapters/reference/pins.json"))
        .map_err(blocked)
}

// Bind by URL and hash rather than assuming that a URL basename is a
// manifest key. The CPython URL encodes '+', and codeload ends in a SHA.
fn staged_archive(input: &Path, manifest: &Value, pin: &Value) -> Check<PathBuf> {
    let entries = manifest["entries"]
        .as_array()
        .ok_or_else(|| blocked("missing staged files"))?;
    let mut matches = entries
        .iter()
        .filter(|e| e["kind"] == "file" && e["url"] == pin["url"]);
    let (Some(entry), None) = (matches.next(), matches.next()) else {
        return Err(blocked(format!(
            "expected one staged pin for {}",
            pin["url"]
        )));
    };
    if entry["sha256"] != pin["sha256"] {
        return Err(blocked("staged native pin differs from reference download"));
    }
    Ok(input.join(
        entry["name"]
            .as_str()
            .ok_or_else(|| blocked("missing archive name"))?,
    ))
}

fn wheel_name(url: &str) -> Check<&str> {
    let file = url
        .strip_prefix("https://files.pythonhosted.org/packages/")
        .and_then(|tail| tail.rsplit('/').next())
        .filter(|name| name.ends_with(".whl") && name.is_ascii() && !name.starts_with('.'))
        .ok_or_else(|| blocked("expected a pinned PyPI wheel"))?;
    Ok(file)
}

pub fn build(archives: &Path, binary: &Path, stage: &Path) -> Check {
    let pins = pins()?;
    let manifest: Value =
        verifyzimtohrli::json::parse_unique_str(include_str!("../.devbox/pinned-archives.json"))
            .map_err(blocked)?;
    fs::create_dir(stage).map_err(blocked)?;
    // Unpack Google before populating its third_party/highway directory.
    for (name, subdir) in [
        ("python", "python"),
        ("google", "source"),
        ("highway", "source/third_party/highway"),
    ] {
        let pin = &pins["downloads"][name];
        let path = staged_archive(archives, &manifest, pin)?;
        verify_file_digest(
            &path,
            pin["sha256"].as_str().ok_or_else(|| blocked(name))?,
            name,
        )
        .map_err(blocked)?;
        unpack(&path, &stage.join(subdir))?;
    }
    for name in ["numpy", "scipy", "setuptools", "challenge_era"] {
        let pin = &pins["downloads"][name];
        let url = pin["url"].as_str().ok_or_else(|| blocked(name))?;
        let wheel = stage.join(wheel_name(url)?);
        run_status(
            Command::new("curl")
                .args(["--disable", "-fsS", "--proto", "=https"])
                .args(["--retry", "7", "--retry-max-time", "180", "--output"])
                .arg(&wheel)
                .arg(url),
        )?;
        verify_file_digest(
            &wheel,
            pin["sha256"].as_str().ok_or_else(|| blocked(name))?,
            name,
        )
        .map_err(blocked)?;
    }
    let flags = pins["cxxflags"]
        .as_str()
        .ok_or_else(|| blocked("missing compiler flags"))?;
    run_status(bubblewrap::sandbox(binary, stage, true).args([
        "--ro-bind",
        "target/debug/build_reference",
        "/build_reference",
        "--ro-bind",
        "provenance/source.json",
        "/source.json",
        "--ro-bind",
        "fixtures/alignment",
        "/alignment",
        "--ro-bind",
        "fixtures/filter",
        "/filter",
        "--setenv",
        "CXXFLAGS",
        flags,
        "--chdir",
        "/stage",
        "--",
        "/build_reference",
    ]))?;
    observe(binary, stage, None)
}

pub fn observe(binary: &Path, stage: &Path, fixtures: Option<&Path>) -> Check {
    run_status(
        Command::new("python3")
            .args(["-I", "-B", "adapters/reference/dispatch.py", "--check"])
            .arg(stage),
    )?;
    let mut cmd = bubblewrap::sandbox(binary, stage, false);
    if let Some(dir) = fixtures {
        cmd.args([
            "--ro-bind",
            "fixtures/synthetic/v1.json",
            "/inventory.json",
            "--ro-bind",
        ])
        .arg(dir)
        .arg("/fixtures");
    }
    cmd.args([
        "--chdir",
        "/stage",
        "--",
        "/stage/python/bin/python3.13",
        "-I",
        "-B",
        "/adapter/observe.py",
    ]);
    if fixtures.is_some() {
        cmd.arg("/fixtures");
    }
    let target = if fixtures.is_some() {
        "fixtures.json"
    } else {
        "smoke.json"
    };
    let out = fs::File::create_new(stage.join(target)).map_err(blocked)?;
    run_status(cmd.stdout(Stdio::from(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_inputs_are_bound_to_their_staged_sources() {
        let pins = pins().unwrap();
        let manifest: Value =
            serde_json::from_str(include_str!("../.devbox/pinned-archives.json")).unwrap();
        for name in ["python", "google", "highway"] {
            let mut pin = pins["downloads"][name].clone();
            let input = Path::new("inputs");
            assert!(
                staged_archive(input, &manifest, &pin)
                    .unwrap()
                    .starts_with(input)
            );
            pin["sha256"] = Value::String("f".repeat(64));
            assert!(staged_archive(input, &manifest, &pin).is_err());
        }
        assert!(
            staged_archive(Path::new("inputs"), &manifest, &pins["downloads"]["numpy"]).is_err()
        );
    }

    #[test]
    fn only_the_four_wheels_come_from_pypi() {
        let pins = pins().unwrap();
        for name in ["numpy", "scipy", "setuptools", "challenge_era"] {
            assert!(wheel_name(pins["downloads"][name]["url"].as_str().unwrap()).is_ok());
        }
        for url in [
            "http://files.pythonhosted.org/packages/a.whl",
            "https://other.invalid/a.whl",
            "https://files.pythonhosted.org/packages/a.tar.gz",
        ] {
            assert!(wheel_name(url).is_err());
        }
    }
}
