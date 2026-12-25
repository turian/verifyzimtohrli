//! Run the native adapter on Debian with only its inputs and the system tools.
//! Use a fresh offline namespace per invocation, including each replay.
use std::path::Path;
use std::process::Command;

/// Append the isolation, a clean environment and the system tools to a `bwrap` command.
/// Nothing else is visible until the caller mounts it.
pub fn isolate(cmd: &mut Command) {
    cmd.args([
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
    ]);
}

#[allow(dead_code)] // The comparisons on fresh inputs choose their own mounts.
pub fn sandbox(binary: &Path, stage: &Path, writable: bool) -> Command {
    let mut cmd = Command::new(binary);
    isolate(&mut cmd);
    cmd.args(["--ro-bind", "adapters/reference", "/adapter"])
        .arg(if writable { "--bind" } else { "--ro-bind" })
        .arg(stage)
        .arg("/stage");
    cmd
}

/// Fail unless a command keeps every isolation option, and unless this check notices the
/// loss of any one of them.
#[cfg(test)]
pub fn assert_isolated(cmd: &Command) {
    fn missing(args: &[&str]) -> Vec<&'static str> {
        // Later words set up the environment and mounts or belong to the sandboxed program.
        let end = args.iter().position(|a| *a == "--setenv").unwrap_or(args.len());
        let options = &args[..end];
        let mut missing: Vec<_> = ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
            .into_iter()
            .filter(|flag| !options.contains(flag))
            .collect();
        if !options.windows(2).any(|w| w == ["--cap-drop", "ALL"]) {
            missing.push("--cap-drop ALL");
        }
        missing
    }
    let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
    assert_eq!(missing(&args), Vec::<&str>::new());
    assert!(!args.contains(&"--share-net") && !args.contains(&"--cap-add"));
    // Planted mistake: leave out one option at a time.
    for flag in ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--cap-drop"] {
        let planted: Vec<_> = args.iter().copied().filter(|a| *a != flag).collect();
        let missing = missing(&planted);
        assert!(matches!(missing[..], [one] if one.starts_with(flag)), "{flag}: {missing:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_build_can_write_the_stage() {
        for build in [false, true] {
            let cmd = sandbox(
                Path::new("/usr/bin/bwrap"),
                Path::new("/scratch/zimt"),
                build,
            );
            assert_isolated(&cmd);
            let args: Vec<_> = cmd.get_args().map(|s| s.to_str().unwrap()).collect();
            let mode = if build { "--bind" } else { "--ro-bind" };
            assert!(
                args.windows(3)
                    .any(|w| w == [mode, "/scratch/zimt", "/stage"])
            );
            assert_eq!(
                args.iter().filter(|a| **a == "--bind").count(),
                usize::from(build)
            );
            assert!(
                args.windows(3)
                    .any(|w| w == ["--ro-bind", "adapters/reference", "/adapter"])
            );
        }
    }
}
