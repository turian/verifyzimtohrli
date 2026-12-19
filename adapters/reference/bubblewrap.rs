//! Run the native adapter on Debian with only its inputs and the system tools.
//! Use a fresh offline namespace per invocation, including each replay.
use std::path::Path;
use std::process::Command;

pub fn sandbox(binary: &Path, stage: &Path, writable: bool) -> Command {
    let mut cmd = Command::new(binary);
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
        "--ro-bind",
        "adapters/reference",
        "/adapter",
    ])
    .arg(if writable { "--bind" } else { "--ro-bind" })
    .arg(stage)
    .arg("/stage");
    cmd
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
            let args: Vec<_> = cmd.get_args().map(|s| s.to_str().unwrap()).collect();
            assert!(args.contains(&"--unshare-all") && !args.contains(&"--share-net"));
            assert!(args.contains(&"--clearenv"));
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
