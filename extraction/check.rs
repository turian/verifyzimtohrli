//! Run from the root package on the staged extraction worker.
//! Only the translation and direct Lean checks inherit the Lake environment.

#[allow(dead_code)]
#[path = "../scripts/check_axioms.rs"]
mod check_axioms;
mod check_step;
mod compare_step;
mod controls;

use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use verifyzimtohrli::hex::to_hex;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run(command: &mut Command) -> Result {
    let status = command.status()?;
    if !status.success() {
        return Err(format!("{command:?} exited with {status}").into());
    }
    Ok(())
}

fn output(command: &mut Command) -> Result<String> {
    let result = command.stderr(std::process::Stdio::inherit()).output()?;
    if !result.status.success() {
        return Err(format!("{command:?} exited with {}", result.status).into());
    }
    Ok(String::from_utf8(result.stdout)?
        .trim_end_matches('\n')
        .to_owned())
}

fn hash(path: &Path) -> Result<String> {
    let digest = to_hex(Sha256::digest(fs::read(path)?));
    println!("{digest}  {}", path.display());
    Ok(digest)
}

fn main() -> Result {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let temp = PathBuf::from(env::var("RUNNER_TEMP")?);
    let backend = PathBuf::from(env::var("AENEAS_BACKEND")?);
    if !temp.is_absolute()
        || backend != temp.join("aeneas-release/backends/lean")
        || backend.canonicalize()? != temp.canonicalize()?.join("aeneas-release/backends/lean")
    {
        return Err("expected the disposable Aeneas release backend".into());
    }
    env::set_current_dir(&backend)?;

    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => {
            let work = PathBuf::from(output(
                Command::new("mktemp")
                    .arg("-d")
                    .arg(temp.join("walk-step.XXXXXX")),
            )?);
            run(Command::new("lake")
                .arg("env")
                .arg(env::current_exe()?)
                .arg("--steps")
                .arg(&work))?;
            compare_step::compare(root, &work, &temp)
        }
        [flag, work] if flag == "--steps" => check_step::check(root, Path::new(work)),
        _ => Err("usage: check_extraction".into()),
    }
}
