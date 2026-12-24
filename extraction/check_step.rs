//! Regenerate and run each translation against the same Lean model.

use crate::{Result, check_axioms, controls, hash, output, run};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::{env, fs};
use verifyzimtohrli::json::parse_unique_str;

const CLAIMS: &[&str] = &[
    "VerifyZimtohrli.Extracted.step_interior",
    "VerifyZimtohrli.Extracted.step_boundary",
];
const MUTANT: &[&str] = &["VerifyZimtohrli.Extracted.step_mutant"];

fn find_module(dir: &Path, module: &mut Option<PathBuf>) -> Result {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            find_module(&path, module)?;
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "lean") {
            if module.is_some() || entry.metadata()?.len() == 0 {
                return Err("expected exactly one nonempty generated Lean module".into());
            }
            *module = Some(path);
        }
    }
    Ok(())
}

fn extract(staged: &Path, out: &Path) -> Result<PathBuf> {
    fs::create_dir(out)?;
    let generated = out.join("generated");
    fs::create_dir(&generated)?;
    for file in ["Cargo.toml", "Cargo.lock", "../src/alignment_step.rs"] {
        hash(&staged.join(file))?;
    }
    let llbc = out.join("walk_step.llbc");
    let sysroot = output(
        Command::new("rustc")
            .current_dir(staged)
            .args(["--print", "sysroot"]),
    )?;
    run(Command::new("charon")
        .current_dir(staged)
        .env("CARGO_TARGET_DIR", out.join("target"))
        .args(["cargo", "--preset=aeneas"])
        .arg(format!("--sysroot={sysroot}"))
        .args(["--start-from=crate::step", "--dest-file"])
        .arg(&llbc)
        .args(["--", "--lib", "--locked", "--offline"]))?;
    if fs::metadata(&llbc)?.len() == 0 {
        return Err("empty Charon output".into());
    }
    run(Command::new("aeneas")
        .current_dir(staged)
        .env("CARGO_TARGET_DIR", out.join("target"))
        .args(["-backend", "lean", "-abort-on-error", "-dest"])
        .arg(&generated)
        .arg(&llbc))?;

    let mut module = None;
    find_module(&generated, &mut module)?;
    let translation = out.join("WalkStep.lean");
    fs::copy(module.ok_or("missing generated Lean module")?, &translation)?;
    hash(&llbc)?;
    hash(&translation)?;
    print!("{}", fs::read_to_string(&translation)?);
    Ok(translation)
}

fn require_interior_failure(source: &Path, code: &str, messages: &[Value]) -> Result {
    let proof = controls::interior_lines(code)?;
    let source = source.canonicalize()?;
    let mut failed = false;
    for message in messages {
        if message["severity"]
            .as_str()
            .ok_or("missing Lean severity")?
            != "error"
        {
            continue;
        }
        let file = message["fileName"].as_str().ok_or("missing Lean file")?;
        let line = message["pos"]["line"].as_u64().ok_or("missing Lean line")?;
        if fs::canonicalize(file)? != source
            || !proof.contains(&line)
            || !message["data"]
                .as_str()
                .is_some_and(controls::proof_failure)
        {
            return Err(format!("unexpected Lean failure: {message}").into());
        }
        failed = true;
    }
    if !failed {
        return Err("no Lean errors for the changed branch".into());
    }
    Ok(())
}

enum Expect {
    Module,
    Proof(&'static [&'static str]),
    InteriorFailure,
}

fn messages(stdout: &str) -> serde_json::Result<Vec<Value>> {
    stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(parse_unique_str)
        .collect()
}

fn lean(source: &Path, out: &Path, expect: Expect) -> Result {
    println!("Checking {}", source.display());
    let code = check_axioms::code_only(&fs::read_to_string(source)?)?;
    if controls::has_placeholder(&code) {
        return Err(format!("placeholder or extra assumption in {}", source.display()).into());
    }
    let lake_path = env::var_os("LEAN_PATH").ok_or("lake env did not set LEAN_PATH")?;
    let paths = std::iter::once(out.to_owned()).chain(env::split_paths(&lake_path));
    let mut cmd = Command::new("lean");
    cmd.args(["--json", "-DwarningAsError=true", "-Dpp.fullNames=true"])
        .args(check_axioms::STRICT)
        .arg(format!("--root={}", source.parent().unwrap().display()))
        .env("LEAN_PATH", env::join_paths(paths)?)
        .stderr(Stdio::inherit());
    if matches!(expect, Expect::Module) {
        cmd.arg("-o").arg(
            out.join(source.file_name().unwrap())
                .with_extension("olean"),
        );
    }
    let result = cmd.arg(source).output()?;
    let stdout = String::from_utf8(result.stdout)?;
    if !result.status.success() {
        eprint!("{stdout}");
    }
    let expected = i32::from(matches!(expect, Expect::InteriorFailure));
    if result.status.code() != Some(expected) {
        return Err(format!("expected Lean exit {expected}, got {}", result.status).into());
    }
    let messages = messages(&stdout)?;
    match expect {
        Expect::Module => {}
        Expect::Proof(claims) => {
            check_axioms::check(source, &messages, claims)?;
            for message in messages {
                println!("{}", message["data"].as_str().unwrap());
            }
        }
        Expect::InteriorFailure => {
            require_interior_failure(source, &code, &messages)?;
            println!("The regenerated mutant failed inside step_interior.");
        }
    }
    Ok(())
}

pub fn check(root: &Path, work: &Path) -> Result {
    // Lean would silently add a parameter for B under its default options.
    // Run the guard through the same command as the extracted modules.
    fs::write(
        work.join("ImplicitControl.lean"),
        "import Std\n\
         /-- `autoImplicit` option is set to -/\n\
         #guard_msgs (error, substring := true) in\n\
         example (f : Nat → Nat) (_ : f B = 0) : True := trivial\n",
    )?;
    lean(&work.join("ImplicitControl.lean"), work, Expect::Module)?;
    println!("Lean rejected the auto-bound name in the extraction control.");

    let here = root.join("extraction");
    let staged = work.join("extraction");
    let src = work.join("src");
    fs::create_dir(&staged)?;
    fs::create_dir(&src)?;
    for name in ["Cargo.toml", "Cargo.lock"] {
        fs::copy(here.join(name), staged.join(name))?;
    }
    let probe = src.join("replay_step.rs");
    fs::copy(here.join("replay_step.rs"), &probe)?;
    let original = fs::read_to_string(root.join("src/alignment_step.rs"))?;
    let mutant = controls::mutant(&original)?;
    for (label, source) in [
        ("original", &original),
        ("mutant", &mutant),
        ("restored", &original),
    ] {
        println!("Extracting the {label} Rust step");
        let changed = label == "mutant";
        fs::write(src.join("alignment_step.rs"), source)?;
        let out = work.join(label);
        let generated = extract(&staged, &out)?;
        if label != "original" {
            let same = fs::read(&generated)? == fs::read(work.join("original/WalkStep.lean"))?;
            if changed && same {
                return Err("Rust mutation left the generated Lean unchanged".into());
            }
            if !changed && !same {
                return Err("restoring the Rust did not restore its Lean translation".into());
            }
        }

        let binary = out.join("replay_step");
        run(Command::new("rustc")
            .arg("--edition=2024")
            .arg(&probe)
            .arg("-o")
            .arg(&binary))?;
        run(Command::new(binary).arg(if changed { "mutant" } else { "pristine" }))?;
        println!("Native tie replay passed for {label}");
        lean(&root.join("VerifyZimtohrli.lean"), &out, Expect::Module)?;
        lean(&generated, &out, Expect::Module)?;
        let expected = if changed {
            lean(&here.join("StepMutant.lean"), &out, Expect::Proof(MUTANT))?;
            Expect::InteriorFailure
        } else {
            Expect::Proof(CLAIMS)
        };
        lean(&here.join("StepRefinement.lean"), &out, expected)?;
    }
    println!("Regenerated identical Lean and verified the restored Rust step.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_repeated_severity_cannot_hide_an_error() {
        let information = json!({"severity": "information"});
        assert_eq!(
            messages("\n{\"severity\":\"information\"}\n").unwrap(),
            [information]
        );
        assert!(messages(r#"{"severity":"error","severity":"information"}"#).is_err());
    }

    #[test]
    fn reject_unrelated_errors_even_alongside_a_real_proof_failure() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("extraction");
        let source = here.join("StepRefinement.lean");
        let code = check_axioms::code_only(include_str!("StepRefinement.lean")).unwrap();
        let line = code
            .lines()
            .position(|s| s.contains("intro d r e"))
            .unwrap()
            + 1;
        let error = json!({
            "severity": "error", "fileName": source, "pos": {"line": line},
            "data": "unsolved goals"
        });
        let check = |messages: &[Value]| require_interior_failure(&source, &code, messages);
        check(std::slice::from_ref(&error)).unwrap();
        assert!(check(&[]).is_err());
        for (field, value) in [
            ("fileName", json!(here.join("StepMutant.lean"))),
            ("pos", json!({"line": 1})),
            ("data", json!("unknown identifier")),
        ] {
            let mut unrelated = error.clone();
            unrelated[field] = value;
            assert!(check(&[error.clone(), unrelated]).is_err());
        }
    }
}
