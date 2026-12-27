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
        (output.status.code(), String::from_utf8(output.stderr).unwrap())
    };
    let config = "extraction/comparator.json";
    assert_eq!(run(&["--check-config", config]), (Some(0), String::new()));
    assert_eq!(run(&["--check-config", "Cargo.toml"]).0, Some(1));
    let (code, error) = run(&["--check", config]);
    assert!(code == Some(1) && error.starts_with("usage: "), "{error}");
    let (code, error) = run(&[]);
    assert!(code == Some(1) && error.starts_with("lake env lean: "), "{error}");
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

#[test]
fn the_mutation_audit_fails_without_a_run_to_read() {
    let output = Command::new(env!("CARGO_BIN_EXE_mutation-audit"))
        .arg("/no/such/outcomes.json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8(output.stdout).unwrap().contains("::error::/no/such/outcomes.json"));
}
