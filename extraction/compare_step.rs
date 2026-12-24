//! Extend only the disposable backend, after the Rust mutation and restoration.

use crate::{Result, controls, hash, run};
use serde_json::Value;
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use std::{env, fs, io};

const WALK_SHA256: &str = "cd3858fa21be8fb187164ba5277a719bad36b44b1a0e8db1a697f13faf85519e";
const SOLUTION: &str = "StepRefinement.lean";
const CONFIG: &str = "comparator.json";

fn register_modules() -> Result {
    let modules = [
        "VerifyZimtohrli",
        "WalkStep",
        "StepRules",
        "StepChallenge",
        "StepSquare",
        "StepRefinement",
    ];
    if Path::new("lakefile.lean").is_file() {
        let mut file = fs::read_to_string("lakefile.lean")?.replace("@[default_target]", "");
        file.push('\n');
        for module in modules {
            if module == "StepRefinement" {
                file.push_str("@[default_target] ");
            }
            file.push_str(&format!("lean_lib {module}\n"));
        }
        fs::write("lakefile.lean", file)?;
    } else {
        let mut file = String::from("defaultTargets = [\"StepRefinement\"]\n");
        for line in fs::read_to_string("lakefile.toml")?.lines() {
            if !line
                .strip_prefix("defaultTargets")
                .is_some_and(|s| s.trim_start().starts_with('='))
            {
                file.push_str(line);
                file.push('\n');
            }
        }
        for module in modules {
            file.push_str(&format!("\n[[lean_lib]]\nname = \"{module}\"\n"));
        }
        fs::write("lakefile.toml", file)?;
    }
    Ok(())
}

fn check_config(path: &str) -> Result {
    run(
        Command::new(env::current_exe()?.with_file_name("check_axioms"))
            .arg("--check-config")
            .arg(path),
    )
}

// Merge streams before tee, and check both processes even for expected failures.
fn comparator(log: &Path, args: &[&str], expected: i32) -> Result<String> {
    let (reader, writer) = io::pipe()?;
    let mut lake = Command::new("lake")
        .arg("comparator")
        .args(args)
        .stdout(writer.try_clone()?)
        .stderr(writer)
        .spawn()?;
    let tee = run(Command::new("tee").arg(log).stdin(reader));
    let status = lake.wait()?;
    tee?;
    if status.code() != Some(expected) {
        return Err(format!(
            "{}: expected Comparator exit {expected}, got {status}",
            log.display()
        )
        .into());
    }
    Ok(fs::read_to_string(log)?)
}

fn replay(here: &Path, log: &Path) -> Result {
    let start = Instant::now();
    fs::copy(here.join(SOLUTION), SOLUTION)?;
    hash(Path::new(SOLUTION))?;
    comparator(log, &["--paranoid"], 0)?;
    run(Command::new(env::current_exe()?.with_file_name("check_kernels")).arg(log))?;
    println!("{} verified in {:.1?}", log.display(), start.elapsed());
    Ok(())
}

pub fn compare(root: &Path, work: &Path, temp: &Path) -> Result {
    let here = root.join("extraction");
    run(Command::new(env::var("COMPARATOR_BWRAP")?).args([
        "--unshare-user",
        "--ro-bind",
        "/",
        "/",
        "/usr/bin/true",
    ]))?;
    fs::copy(root.join("VerifyZimtohrli.lean"), "VerifyZimtohrli.lean")?;
    for name in ["StepRules.lean", "StepChallenge.lean", CONFIG] {
        fs::copy(here.join(name), name)?;
    }
    check_config(CONFIG)?;
    fs::copy(work.join("restored/WalkStep.lean"), "WalkStep.lean")?;
    if hash(Path::new("WalkStep.lean"))? != WALK_SHA256 {
        return Err("restored translation differs from the frozen WalkStep.lean".into());
    }
    for name in [
        "StepRules.lean",
        "StepChallenge.lean",
        "VerifyZimtohrli.lean",
        CONFIG,
        "lake-manifest.json",
    ] {
        hash(Path::new(name))?;
    }
    register_modules()?;
    replay(&here, &work.join("baseline.log"))?;

    // Establish that each weakened proof works against its own independent challenge.
    let solution = fs::read_to_string(here.join(SOLUTION))?;
    let challenge = fs::read_to_string(here.join("StepChallenge.lean"))?;
    let mut square: Value = serde_json::from_slice(&fs::read(CONFIG)?)?;
    square["challenge_module"] = Value::from("StepSquare");
    fs::write("square.json", serde_json::to_vec_pretty(&square)?)?;
    check_config("square.json")?;
    for (theorem, header) in controls::WEAKENED {
        fs::write(SOLUTION, controls::square(&solution, header)?)?;
        fs::write("StepSquare.lean", controls::square(&challenge, header)?)?;
        let log = work.join(format!("square-{theorem}.log"));
        let log = comparator(&log, &["--config=square.json"], 0)?;
        for receipt in [
            "Lean default kernel accepts the solution",
            "Your solution is okay!",
        ] {
            if !log.split('\n').any(|line| line == receipt) {
                return Err(format!("square comparison missing {receipt:?}").into());
            }
        }
        if fs::read(CONFIG)? != fs::read(here.join(CONFIG))? {
            return Err("original Comparator configuration changed".into());
        }
        let weaker = comparator(&work.join(format!("weaker-{theorem}.log")), &[], 1)?;
        let mismatch =
            format!("theorem statement do not match: 'VerifyZimtohrli.Extracted.{theorem}'");
        if !weaker.contains(&mismatch) {
            return Err(format!("expected rejection of the weaker {theorem} statement").into());
        }
    }
    fs::write(SOLUTION, controls::fourth_axiom(&solution)?)?;
    let axiom = comparator(&work.join("axiom.log"), &[], 1)?;
    if !axiom.lines().any(|line| {
        line.contains("VerifyZimtohrli.Extracted.fourth")
            && line.to_ascii_lowercase().contains("axiom")
    }) {
        return Err("expected rejection naming the fourth axiom".into());
    }

    replay(&here, &work.join("restored.log"))?;
    run(Command::new("sha256sum")
        .arg("--check")
        .arg(temp.join("backend.sha256")))
}
