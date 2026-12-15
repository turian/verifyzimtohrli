use std::env;
use std::path::Path;
use std::process::ExitCode;
use verifyzimtohrli::holdout::{check_bundle, check_stage, read_pinned};

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    match &args[..] {
        [mode, dir, plan, plan_hash, grants, grants_hash] if mode == "stage" => {
            let plan = read_pinned(Path::new(plan), plan_hash)?;
            let grants = read_pinned(Path::new(grants), grants_hash)?;
            let counts = check_stage(Path::new(dir), &plan, &grants)?;
            println!("Staged input inventory only: {counts:?}");
        }
        [mode, destination, dir, allowlist, hash] if mode == "bundle" => {
            let allowlist = read_pinned(Path::new(allowlist), hash)?;
            let count = check_bundle(Path::new(dir), destination, &allowlist)?;
            println!("Matched {count} files in private {destination} inventory");
        }
        _ => {
            return Err("usage: holdout stage DIR PLAN SHA256 GRANTS SHA256\n       holdout bundle DESTINATION DIR ALLOWLIST SHA256".into());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Holdout preflight failed: {e}");
            ExitCode::FAILURE
        }
    }
}
