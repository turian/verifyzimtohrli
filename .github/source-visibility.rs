//! Review all branches, history, issues, Actions logs and attachments before applying.
//! This manual operation publishes no package, recording or release asset.
use std::env;
use std::io;
use std::process::{self, Command, ExitStatus, Stdio};

fn require_success(status: ExitStatus) {
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
}

fn read(program: &str, args: &[&str]) -> io::Result<String> {
    let result = Command::new(program)
        .args(args)
        .stderr(Stdio::inherit())
        .output()?;
    require_success(result.status);
    let text = String::from_utf8(result.stdout).map_err(io::Error::other)?;
    Ok(text.trim_end_matches('\n').to_owned())
}

const REPO: &str = "turian/verifyzimtohrli";

fn visibility() -> io::Result<String> {
    read(
        "gh",
        &["api", &format!("repos/{REPO}"), "--jq", ".visibility"],
    )
}

fn full_sha(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn require(holds: bool, message: &str) {
    if !holds {
        eprintln!("FAIL {message}");
        process::exit(1);
    }
}

fn reviewed_commit(args: &[String]) -> Result<Option<&str>, i32> {
    match args.first().map(String::as_str).unwrap_or("") {
        "" | "check" => Ok(None),
        "apply" if args.len() == 2 && full_sha(&args[1]) => Ok(Some(&args[1])),
        "apply" => {
            eprintln!("Supply the full 40-character reviewed main commit after apply");
            Err(2)
        }
        _ => Err(2),
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let Some(commit) = reviewed_commit(&args).unwrap_or_else(|code| process::exit(code)) {
        // Check the checkout that built the Cargo binary, even when invoked elsewhere.
        if let Some(root) = option_env!("CARGO_MANIFEST_DIR") {
            env::set_current_dir(root)?;
        }
        let main = format!("repos/{REPO}/commits/main");
        require(
            read("git", &["rev-parse", "HEAD"])? == commit,
            "this checkout is not at the reviewed commit",
        );
        require(
            read("gh", &["api", &main, "--jq", ".sha"])? == commit,
            "main on GitHub is not at the reviewed commit",
        );
        require(
            read("git", &["status", "--porcelain"])?.is_empty(),
            "this checkout has uncommitted files",
        );
        if visibility()? == "private" {
            require_success(
                Command::new("gh")
                    .args([
                        "repo",
                        "edit",
                        REPO,
                        "--visibility",
                        "public",
                        "--accept-visibility-change-consequences",
                    ])
                    .status()?,
            );
        }
    }
    let actual = visibility()?;
    println!("{REPO} visibility is {actual}");
    if actual != "public" {
        process::exit(1);
    }
    Ok(())
}

#[test]
fn only_explicit_apply_with_one_commit_requests_a_change() {
    assert_eq!(reviewed_commit(&[]), Ok(None));
    assert_eq!(reviewed_commit(&["check".into()]), Ok(None));
    assert_eq!(reviewed_commit(&["other".into()]), Err(2));
    assert_eq!(reviewed_commit(&["apply".into()]), Err(2));
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let args = ["apply".into(), sha.into(), "extra".into()];
    assert_eq!(reviewed_commit(&args), Err(2));
    assert_eq!(reviewed_commit(&args[..2]), Ok(Some(sha)));
    for short in ["sha", &sha[..12], &sha.to_uppercase()] {
        assert_eq!(reviewed_commit(&["apply".into(), short.into()]), Err(2));
    }
}
