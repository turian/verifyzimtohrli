//! reference_ssse3 STAGE ODAQ MANIFEST_SHA256 OUTPUT, from the repository root.
//! Only the host opens the private score. Print digests only after a complete replay.
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Seek, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

fn digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn private_path(stage: &Path, odaq: &Path, path: &Path) -> Option<PathBuf> {
    if path.as_os_str().as_encoded_bytes().ends_with(b"/") || path.is_symlink() {
        return None;
    }
    let absolute = std::path::absolute(path).ok()?;
    let out = absolute
        .parent()?
        .canonicalize()
        .ok()?
        .join(absolute.file_name()?);
    if out.starts_with(stage) || out.starts_with(odaq) || out.try_exists().ok()? {
        return None;
    }
    Some(out)
}

fn score(result: &[u8]) -> Option<([&str; 3], &[u8])> {
    let split = result.iter().position(|&b| b == b'\n')?;
    let header = std::str::from_utf8(&result[..split]).ok()?;
    let fields: Vec<_> = header.split(' ').collect();
    let hashes: [&str; 3] = fields.try_into().ok()?;
    if !hashes.iter().all(|h| digest(h)) {
        return None;
    }
    // The shell command substitution stripped trailing newlines. Restore exactly one.
    let end = result.iter().rposition(|&b| b != b'\n')?;
    if end <= split {
        return None;
    }
    Some((hashes, &result[split + 1..=end]))
}

fn output(cmd: &mut Command) -> Option<String> {
    let result = cmd.output().ok()?;
    if !result.status.success() {
        return None;
    }
    Some(
        String::from_utf8(result.stdout)
            .ok()?
            .trim_end_matches('\n')
            .into(),
    )
}

fn save(path: &Path, body: &[u8]) -> Option<String> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .ok()?;
    file.write_all(body).ok()?;
    file.write_all(b"\n").ok()?;
    file.rewind().ok()?;
    let sum = output(Command::new("sha256sum").stdin(file))?;
    let hash = sum.split_ascii_whitespace().next()?;
    digest(hash).then(|| hash.to_owned())
}

fn run() -> Option<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [stage, odaq, pin, path] = args.as_slice() else {
        return None;
    };
    let uid = output(Command::new("id").arg("-u"))?;
    if !digest(pin.to_str()?) || uid == "0" {
        return None;
    }
    let gid = output(Command::new("id").arg("-g"))?;
    let stage = fs::canonicalize(stage).ok()?;
    let odaq = fs::canonicalize(odaq).ok()?;
    let path = private_path(&stage, &odaq, Path::new(path))?;
    let image = output(Command::new("jq").args([
        "-er",
        r#".image | select(test("@sha256:[0-9a-f]{64}$"))"#,
        "adapters/reference/pins.json",
    ]))?;
    let root = env::current_dir().ok()?;
    let mut docker = Command::new("docker");
    docker.args([
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--log-driver=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        &format!("{uid}:{gid}"),
        "--tmpfs",
        "/tmp:rw,exec,nosuid,nodev,mode=1777",
        "-w",
        "/tmp",
        "-e",
        "HOME=/tmp",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "OMP_NUM_THREADS=1",
    ]);
    for (source, dest) in [
        (stage, "/stage"),
        (odaq, "/odaq"),
        (root.join("adapters/reference"), "/adapter"),
        (root.join("provenance/source.json"), "/source.json"),
    ] {
        docker.arg("--mount").arg(format!(
            "type=bind,src={},dst={dest},readonly",
            source.to_str()?
        ));
    }
    // Keep the adapter's private result on the container tmpfs and its stdout out of the receipt.
    let replay = r#"/stage/python/bin/python3.13 -I -B /adapter/ssse3.py "$1" >/dev/null && cat /tmp/result"#;
    let result = docker
        .args([&image, "bash", "-euc", replay, "replay"])
        .arg(pin)
        .stderr(Stdio::null())
        .output();
    let result = match result {
        Ok(result) if result.status.success() => result.stdout,
        _ => {
            eprintln!("BLOCKED Google SSSE3 replay");
            return None;
        }
    };
    let ([object, wrapper, extension], body) = score(&result)?;
    let hash = save(&path, body)?;
    println!(
        "Google static SSSE3 (-mssse3) SHA-256 object={object} wrapper={wrapper} extension={extension}"
    );
    println!("Google SSSE3 score SHA-256 {hash}");
    Some(())
}

fn main() -> ExitCode {
    if run().is_some() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    #[test]
    fn require_three_exact_lowercase_digests_and_a_score() {
        let h = "a".repeat(64);
        let header = format!("{h} {h} {h}");
        let valid = format!("{header}\n{{}}\n\n");
        assert_eq!(
            score(valid.as_bytes()),
            Some(([h.as_str(); 3], b"{}".as_slice()))
        );
        for bad in [
            header.clone(),
            format!("{header}\n\n"),
            valid.to_uppercase(),
            valid[1..].to_string(),
            valid.replace(' ', "  "),
            format!("{h} {valid}"),
            format!("private\n{valid}"),
        ] {
            assert!(score(bad.as_bytes()).is_none());
        }
    }

    #[test]
    fn only_create_a_private_new_file_outside_both_inputs() {
        let root = env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("ssse3-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let stage = root.join("stage");
        let odaq = root.join("odaq");
        fs::create_dir(&stage).unwrap();
        fs::create_dir(&odaq).unwrap();
        symlink(&stage, root.join("alias")).unwrap();
        symlink(root.join("missing"), root.join("broken")).unwrap();
        for path in ["stage/new", "odaq/new", "alias/new", "broken"] {
            assert!(private_path(&stage, &odaq, &root.join(path)).is_none());
        }
        let path = private_path(&stage, &odaq, &root.join("score")).unwrap();
        assert_eq!(
            save(&path, b"abc").unwrap(),
            "edeaaff3f1774ad2888673770c6d64097e391bc362d7d6fb34982ddf0efd18cb"
        );
        assert_eq!(fs::read(&path).unwrap(), b"abc\n");
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        assert!(private_path(&stage, &odaq, &path).is_none());
        assert!(save(&path, b"changed").is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
