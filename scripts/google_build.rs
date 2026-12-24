//! Fetch pinned Google and Highway and compile them with the reference flags.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The downloads and compiler flags of the reference build.
const PINS: &str = include_str!("../adapters/reference/pins.json");

fn pin(name: &str) -> Result<(&'static str, &'static str)> {
    let start = PINS.find(&format!("\"{name}\": {{")).ok_or("missing pin")?;
    let field = |key: &str| -> Result<&'static str> {
        let rest = &PINS[start..];
        let at = rest.find(&format!("\"{key}\": \"")).ok_or("missing pin field")?;
        let value = &rest[at + key.len() + 5..];
        Ok(&value[..value.find('"').ok_or("unterminated pin")?])
    };
    Ok((field("url")?, field("sha256")?))
}

pub fn run(command: &mut Command) -> Result<String> {
    let output = command.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{command:?} failed with {}: {stderr}", output.status).into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

fn fetch(name: &str, into: &Path) -> Result {
    let (url, sha256) = pin(name)?;
    // A worker without access to GitHub can hold NAME.tar.gz in ZIMT_ARCHIVES.
    let archive = match std::env::var_os("ZIMT_ARCHIVES").filter(|dir| !dir.is_empty()) {
        Some(dir) => Path::new(&dir).join(format!("{name}.tar.gz")),
        None => {
            let archive = into.with_extension("tar.gz");
            run(Command::new("curl")
                .args(["-q", "--proto", "=https", "--proto-redir", "=https", "--tlsv1.2"])
                .args(["-fsSL", "--retry", "2", "-o"])
                .arg(&archive)
                .arg(url))?;
            archive
        }
    };
    let digest = run(Command::new("sha256sum").arg(&archive))?;
    if digest.split_whitespace().next() != Some(sha256) {
        return Err(format!("SHA-256 mismatch for {url}: {digest}").into());
    }
    fs::create_dir(into)?;
    run(Command::new("tar")
        .arg("-xzf")
        .arg(&archive)
        .args(["--no-same-owner", "--strip-components=1", "-C"])
        .arg(into))?;
    Ok(())
}

pub struct Build {
    pub work: PathBuf,
    /// Highway objects, without Google's library.
    highway: Vec<PathBuf>,
}

impl Build {
    /// Unpack both pinned sources under a fresh `work` and compile Highway.
    pub fn new(name: &str) -> Result<Build> {
        fs::create_dir_all("target")?;
        let work = Path::new("target")
            .canonicalize()?
            .join(format!("{name}-{}", std::process::id()));
        fs::create_dir(&work)?;
        fetch("google", &work.join("google"))?;
        fetch("highway", &work.join("highway"))?;
        let mut build = Build { work, highway: Vec::new() };
        for name in [
            "abort", "aligned_allocator", "nanobenchmark", "per_target", "perf_counters", "print",
            "profiler", "stats", "targets", "timer",
        ] {
            let source = build.work.join(format!("highway/hwy/{name}.cc"));
            let object = build.object(&source, name)?;
            build.highway.push(object);
        }
        Ok(build)
    }

    fn compiler(&self) -> Result<Command> {
        let at = PINS.find("\"cxxflags\": \"").ok_or("missing cxxflags")? + 13;
        let flags = &PINS[at..at + PINS[at..].find('"').ok_or("unterminated flags")?];
        let mut command = Command::new("g++");
        command.arg("-std=c++20").args(flags.split_whitespace());
        command
            .arg("-I")
            .arg(Path::new("adapters/reference/cli/include").canonicalize()?);
        command.arg("-I").arg(self.work.join("google/cpp"));
        command.arg("-I").arg(self.work.join("highway"));
        Ok(command)
    }

    pub fn object(&self, source: &Path, name: &str) -> Result<PathBuf> {
        let object = self.work.join(format!("{name}.o"));
        run(self.compiler()?.arg("-c").arg(source).arg("-o").arg(&object))?;
        Ok(object)
    }

    /// Link `source` with Highway and `library`, an object of Google's zimtohrli.cc.
    pub fn program(&self, source: &Path, library: &Path, name: &str) -> Result<PathBuf> {
        let program = self.work.join(name);
        run(self
            .compiler()?
            .arg(source)
            .arg(library)
            .args(&self.highway)
            .arg("-o")
            .arg(&program))?;
        Ok(program)
    }
}
