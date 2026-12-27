//! A checker whose `main` forgot to check would pass everything, and its unit tests would
//! not notice. We run the built programs where they must fail.
use std::process::Command;

#[test]
fn the_axiom_check_refuses_a_bad_config_and_a_missing_lean() {
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_check_axioms"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .env("PATH", "/no/such/tools")
            .args(args)
            .output()
            .unwrap();
        let text = |bytes| String::from_utf8(bytes).unwrap();
        (output.status.code(), text(output.stderr), text(output.stdout))
    };
    let config = "extraction/comparator.json";
    let (code, error, _) = run(&["--check-config", config]);
    assert_eq!((code, error.as_str()), (Some(0), ""));
    assert_eq!(run(&["--check-config", "Cargo.toml"]).0, Some(1));
    let (code, error, _) = run(&["--check", config]);
    assert!(code == Some(1) && error.starts_with("usage: "), "{error}");
    // The config self-test and the source scan need no Lean, so both have run by now.
    let (code, error, printed) = run(&[]);
    assert!(code == Some(1) && error.starts_with("lake env lean: "), "{error}");
    assert!(printed.contains("comparator.json: rejected 9 policy and schema changes"), "{printed}");
    assert!(printed.contains("Inventoried and scanned "), "{printed}");
}

/// This `lake` accepts every proof, so the check must stop at the first mistake we plant.
#[test]
#[cfg(target_os = "linux")]
fn the_statement_check_fails_when_lean_accepts_a_fourth_axiom() {
    use std::{env, fs, os::unix::fs::PermissionsExt};
    let tools = env::temp_dir().join(format!("accepting-lake-{}", std::process::id()));
    fs::create_dir(&tools).unwrap();
    let lake = tools.join("lake");
    fs::write(&lake, "#!/bin/sh\necho 'Lean default kernel accepts the solution'\n").unwrap();
    fs::set_permissions(&lake, fs::Permissions::from_mode(0o755)).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_check_statement"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("PATH", format!("{}:{}", tools.display(), env::var("PATH").unwrap()))
        .env("COMPARATOR_BWRAP", "/usr/bin/true")
        .env("CHECK_STATEMENT_JOBS", "1")
        .output()
        .unwrap();
    fs::remove_dir_all(tools).unwrap();
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{errors}");
    assert!(errors.contains("lake check: expected exit 1"), "{errors}");
}

/// This `lake` behaves as real Lean does on the fourth axiom and on the restored model, except
/// for the kernel verdicts that we choose. Without all six, the restored model must not pass.
#[test]
#[cfg(target_os = "linux")]
fn the_statement_check_needs_every_kernel_verdict() {
    use std::{env, fs, os::unix::fs::PermissionsExt};
    let kernels = ["Lean default", "Lean paranoid", "lean4lean", "nanoda", "con-leche", "con-ron"];
    let run = |name: &str, kernels: &[&str]| {
        let tools = env::temp_dir().join(format!("{name}-lake-{}", std::process::id()));
        fs::create_dir(&tools).unwrap();
        let verdicts: String = kernels.iter().map(|k| format!("echo '{k} kernel accepts the solution'\n")).collect();
        let lake = tools.join("lake");
        let script = format!(
            "#!/bin/sh\nif grep -q '^axiom fourth' VerifyZimtohrli.lean; then\n\
             echo 'Lean default kernel accepts the solution'\n\
             echo \"Axiom 'VerifyZimtohrli.fourth' is not permitted\"\nexit 1\nfi\n\
             {verdicts}echo 'Your solution is okay!'\n"
        );
        fs::write(&lake, script).unwrap();
        fs::set_permissions(&lake, fs::Permissions::from_mode(0o755)).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_check_statement"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .env("PATH", format!("{}:{}", tools.display(), env::var("PATH").unwrap()))
            .env("COMPARATOR_BWRAP", "/usr/bin/true")
            .env("CHECK_STATEMENT_JOBS", "1")
            .output()
            .unwrap();
        fs::remove_dir_all(tools).unwrap();
        assert_eq!(output.status.code(), Some(1));
        String::from_utf8(output.stderr).unwrap()
    };
    let errors = run("silent-kernel", &kernels[..5]);
    assert!(errors.contains("extra-axiom-restore: check_kernels: exit status: 1"), "{errors}");
    // With all six, the same model passes, and the check stops at a later mistake.
    let errors = run("agreeing-kernels", &kernels);
    assert!(errors.contains("| restore and recheck |"), "{errors}");
    assert!(errors.contains("changed-selector: lake comparator: expected exit 1"), "{errors}");
}

/// This `lake` answers as real Lean does in every sandbox, so the whole check passes. We record
/// each call, because a skipped replay or config check would pass too.
#[test]
#[cfg(target_os = "linux")]
fn the_statement_check_replays_the_original_and_checks_every_narrowed_config() {
    use std::{collections::BTreeSet, fs, os::unix::fs::PermissionsExt, path::Path};
    let run = |name: &str, tamper: &str| {
        let tools = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()));
        fs::create_dir(&tools).unwrap();
        // The check runs the two programs beside it. Hard links also keep its own name.
        fs::hard_link(env!("CARGO_BIN_EXE_check_statement"), tools.join("check_statement")).unwrap();
        fs::hard_link(env!("CARGO_BIN_EXE_check_kernels"), tools.join("check_kernels")).unwrap();
        let check_axioms = env!("CARGO_BIN_EXE_check_axioms");
        for (program, script) in [
            ("check_axioms", format!("echo \"$(basename \"$(dirname \"$2\")\") $1\" >> \"$CALLS\"\nexec '{check_axioms}' \"$@\"\n")),
            ("lake", r#"here=$(basename "$PWD")
echo "$here $*" >> "$CALLS"
refuse() { echo 'Lean default kernel accepts the solution'; echo "$1"; exit 1; }
if grep -q '^axiom fourth' VerifyZimtohrli.lean; then refuse "Axiom 'VerifyZimtohrli.fourth' is not permitted"; fi
case "$here $1" in
weaker-*' comparator')
    if [ -e accepted ]; then refuse "theorem statement do not match: 'VerifyZimtohrli.${here#weaker-}'"; fi
    touch accepted
    eval "$TAMPER" ;;
'changed-selector comparator') refuse "Const does not match between challenge and target 'VerifyZimtohrli.choose'" ;;
esac
for kernel in 'Lean default' 'Lean paranoid' lean4lean nanoda con-leche con-ron; do echo "$kernel kernel accepts the solution"; done
echo 'Your solution is okay!'
"#.to_owned()),
        ] {
            fs::write(tools.join(program), format!("#!/bin/sh\n{script}")).unwrap();
            fs::set_permissions(tools.join(program), fs::Permissions::from_mode(0o755)).unwrap();
        }
        let output = Command::new(tools.join("check_statement"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .env("PATH", format!("{}:{}", tools.display(), std::env::var("PATH").unwrap()))
            .env("COMPARATOR_BWRAP", "/usr/bin/true")
            .env("CALLS", tools.join("calls"))
            .env("TAMPER", tamper)
            .output()
            .unwrap();
        let calls = fs::read_to_string(tools.join("calls")).unwrap();
        fs::remove_dir_all(tools).unwrap();
        (output.status.code(), String::from_utf8(output.stderr).unwrap(), calls)
    };
    let (code, errors, calls) = run("honest-lake", "");
    assert_eq!(code, Some(0), "{errors}");
    let ran = |command: &str| -> BTreeSet<_> { calls.lines().filter_map(|call| call.strip_suffix(command)).collect() };
    let replayed = ran(" comparator --paranoid");
    for sandbox in ["original", "extra-axiom-restore"] {
        assert!(ran(" check").contains(sandbox) && replayed.contains(sandbox), "{sandbox}: {calls}");
    }
    let mut narrowed = ran(" comparator");
    narrowed.remove("extra-axiom-restore");
    assert!(narrowed.len() > 30 && narrowed.contains("changed-selector"), "{calls}");
    narrowed.insert("original");
    assert_eq!(ran(" --check-config"), narrowed);

    // A proof run that changes either file would make the rejection meaningless.
    for (name, tamper) in [
        ("changed-solution", "echo >> VerifyZimtohrli.lean"),
        ("changed-challenge", "ln -sf /dev/null Challenge.lean"),
    ] {
        let (code, errors, _) = run(name, tamper);
        assert!(code == Some(1) && errors.contains("control sources changed before comparison"), "{name}: {errors}");
    }
}

/// Both steps come before any proof, so without them the check would stop at the missing `lake`.
#[test]
#[cfg(target_os = "linux")]
fn the_statement_check_needs_a_sandbox_and_a_sound_staged_config() {
    use std::{env, fs};
    let root = env::temp_dir().join(format!("bad-comparator-config-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for file in [
        "lean-toolchain", "lakefile.toml", "lake-manifest.json", "comparator.json",
        "Challenge.lean", "PaperChannels.lean", "VerifyZimtohrli.lean",
    ] {
        fs::copy(format!("{}/{file}", env!("CARGO_MANIFEST_DIR")), root.join(file)).unwrap();
    }
    let run = |bwrap: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_check_statement"))
            .current_dir(&root)
            .env("PATH", "/no/such/tools")
            .env("COMPARATOR_BWRAP", bwrap)
            .output()
            .unwrap();
        (output.status.code(), String::from_utf8(output.stderr).unwrap())
    };
    let (code, error) = run("/usr/bin/true");
    assert!(code == Some(127) && error.contains("\"lake\""), "{error}");
    let (code, error) = run("/usr/bin/false");
    assert!(code == Some(1) && error.starts_with("\"/usr/bin/false\""), "{error}");
    fs::write(root.join("comparator.json"), "{}").unwrap();
    let (code, error) = run("/usr/bin/true");
    fs::remove_dir_all(&root).unwrap();
    assert!(code == Some(1) && error.contains("\"--check-config\""), "{error}");
}

#[test]
fn the_mutation_audit_fails_without_a_run_to_read() {
    let output = Command::new(env!("CARGO_BIN_EXE_mutation-audit"))
        .arg("/no/such/outcomes.json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8(output.stdout).unwrap().contains("::error::/no/such/outcomes.json"));
}
