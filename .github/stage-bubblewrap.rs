//! Stage only on an ephemeral hosted worker. Follow Lean Eval's install_bwrap.sh.
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const APT_ETC: &str = "/etc/apt";
const DEV_NULL: &str = "/dev/null";
const SOURCES_LIST: &str = "sources.list";
const SOURCES_LIST_D: &str = "sources.list.d";
const UBUNTU_SOURCES: &str = "ubuntu.sources";
const BWRAP: &str = "/opt/lean-check/bin/bwrap";
const SOURCE: &str =
    "https://github.com/containers/bubblewrap/releases/download/v0.13.1/bubblewrap-0.13.1.tar.xz";
const CHECKSUM: &str =
    "0e85c8702248b8dd64144f594147553650cdd0e4c951690345faace79c217c4d  source.tar.xz\n";
const PROFILE: &str = "abi <abi/4.0>,
include <tunables/global>
profile lean-check-bwrap /opt/lean-check/bin/bwrap flags=(unconfined) {
  userns,
}
";

fn report(error: io::Error) -> ExitCode {
    eprintln!("{error}");
    ExitCode::FAILURE
}

fn run(args: &[&str], input: Option<&str>) -> Result<(), ExitCode> {
    let mut cmd = Command::new(args[0]);
    cmd.args(&args[1..]);
    let status = if let Some(text) = input {
        let mut child = cmd.stdin(Stdio::piped()).spawn().map_err(report)?;
        let written = child.stdin.take().unwrap().write_all(text.as_bytes());
        let status = child.wait().map_err(report)?;
        written.map_err(report)?;
        status
    } else {
        cmd.status().map_err(report)?
    };
    if !status.success() {
        return Err(ExitCode::from(status.code().unwrap_or(1) as u8));
    }
    Ok(())
}

fn create_temp_dir(prefix: &str) -> io::Result<PathBuf> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let base = env::temp_dir();
    let pid = std::process::id();
    for _ in 0..1000 {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("{prefix}-{pid}-{seq}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "unable to allocate unique temporary directory",
    ))
}

/// Temporary APT source configuration restricted to signed Ubuntu sources.
struct UbuntuAptSources {
    temp_dir: PathBuf,
    source_parts: PathBuf,
    source_list: PathBuf,
}

impl UbuntuAptSources {
    fn stage_from(etc_apt: &Path) -> io::Result<Self> {
        let ubuntu_src = etc_apt.join(SOURCES_LIST_D).join(UBUNTU_SOURCES);
        let legacy_list = etc_apt.join(SOURCES_LIST);
        let has_ubuntu_sources = ubuntu_src.is_file();
        let has_legacy_list = legacy_list.is_file();
        if !has_ubuntu_sources && !has_legacy_list {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "no Ubuntu APT source found under {} (expected {SOURCES_LIST_D}/{UBUNTU_SOURCES} or {SOURCES_LIST})",
                    etc_apt.display()
                ),
            ));
        }

        let temp_dir = create_temp_dir("stage-bubblewrap-apt")?;
        let source_parts = temp_dir.join(SOURCES_LIST_D);
        let stage_result = (|| -> io::Result<()> {
            fs::create_dir(&source_parts)?;
            if has_ubuntu_sources {
                fs::copy(&ubuntu_src, source_parts.join(UBUNTU_SOURCES))?;
            }
            Ok(())
        })();
        if let Err(error) = stage_result {
            let _ = fs::remove_dir_all(&temp_dir);
            return Err(error);
        }

        let source_list = if has_legacy_list {
            legacy_list
        } else {
            PathBuf::from(DEV_NULL)
        };
        Ok(Self {
            temp_dir,
            source_parts,
            source_list,
        })
    }

    fn apt_args(&self) -> Vec<String> {
        vec![
            "-o".to_owned(),
            format!("Dir::Etc::sourcelist={}", self.source_list.display()),
            "-o".to_owned(),
            format!("Dir::Etc::sourceparts={}", self.source_parts.display()),
            "-o".to_owned(),
            "APT::Get::List-Cleanup=0".to_owned(),
        ]
    }
}

impl Drop for UbuntuAptSources {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.temp_dir);
    }
}

fn run_apt(sources: &UbuntuAptSources, subargs: &[&str]) -> Result<(), ExitCode> {
    let opts = sources.apt_args();
    let mut args = vec!["sudo", "apt-get"];
    args.extend(opts.iter().map(String::as_str));
    args.extend_from_slice(subargs);
    run(&args, None)
}

fn stage(github_env: &std::ffi::OsStr) -> Result<(), ExitCode> {
    let apt = UbuntuAptSources::stage_from(Path::new(APT_ETC)).map_err(report)?;
    run_apt(&apt, &["-qq", "update"])?;
    run_apt(
        &apt,
        &[
            "-qy",
            "install",
            "--no-install-recommends",
            "meson",
            "ninja-build",
            "libcap-dev",
        ],
    )?;
    run(
        &[
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--retry",
            "7",
            "--retry-max-time",
            "180",
            "-o",
            "source.tar.xz",
            SOURCE,
        ],
        None,
    )?;
    run(&["sha256sum", "-c", "-"], Some(CHECKSUM))?;
    run(&["tar", "-xf", "source.tar.xz"], None)?;
    run(
        &[
            "meson",
            "setup",
            "build",
            "bubblewrap-0.13.1",
            "-Dselinux=disabled",
            "-Dman=disabled",
            "-Dbash_completion=disabled",
            "-Dzsh_completion=disabled",
            "-Dtests=false",
        ],
        None,
    )?;
    run(&["ninja", "-C", "build"], None)?;
    run(
        &[
            "sudo",
            "install",
            "-D",
            "-o",
            "root",
            "-g",
            "root",
            "-m",
            "0755",
            "build/bwrap",
            BWRAP,
        ],
        None,
    )?;

    // Grant userns only to this binary when Ubuntu restricts namespace creation.
    let restriction = Command::new("sysctl")
        .args(["-n", "kernel.apparmor_restrict_unprivileged_userns"])
        .stderr(Stdio::inherit())
        .output()
        .map_err(report)?;
    if String::from_utf8_lossy(&restriction.stdout).trim_end_matches('\n') == "1" {
        run(&["sudo", "apparmor_parser", "-r"], Some(PROFILE))?;
    }
    run(&[BWRAP, "--version"], None)?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(github_env)
        .map_err(report)?;
    writeln!(file, "COMPARATOR_BWRAP={BWRAP}").map_err(report)
}

fn main() -> io::Result<ExitCode> {
    // Reject accidental local or help invocations before any privileged command.
    if env::args_os().len() != 1 {
        return Err(io::Error::other("stage-bubblewrap takes no arguments"));
    }
    let github_env = env::var_os("GITHUB_ENV")
        .filter(|path| !path.is_empty())
        .ok_or_else(|| io::Error::other("GITHUB_ENV is unset or empty"))?;
    let temp = Command::new("mktemp")
        .arg("-d")
        .stderr(Stdio::inherit())
        .output()?;
    if !temp.status.success() {
        return Ok(ExitCode::from(temp.status.code().unwrap_or(1) as u8));
    }
    let work = String::from_utf8(temp.stdout).map_err(io::Error::other)?;
    let work = work.trim_end_matches('\n');
    let root = env::current_dir()?;
    let result = env::set_current_dir(work)
        .map_err(report)
        .and_then(|()| stage(&github_env));
    env::set_current_dir(root)?;
    fs::remove_dir_all(work)?;
    Ok(result.err().unwrap_or(ExitCode::SUCCESS))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            Self(create_temp_dir(prefix).unwrap())
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn piped_input_and_failure_status() {
        assert!(run(&["grep", "-Fxq", "  userns,"], Some(PROFILE)).is_ok());
        assert_eq!(
            run(&["grep", "-Fxq", "  userns,"], Some("")).unwrap_err(),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn ubuntu_sources_exclude_third_party() {
        let etc_apt = TempDir::new("stage-bubblewrap-etc");
        let parts = etc_apt.0.join(SOURCES_LIST_D);
        fs::create_dir(&parts).unwrap();
        let legacy = etc_apt.0.join(SOURCES_LIST);
        fs::write(
            &legacy,
            "# Ubuntu sources have moved to /etc/apt/sources.list.d/ubuntu.sources\n",
        )
        .unwrap();
        let ubuntu_body = "Types: deb\nURIs: http://archive.ubuntu.com/ubuntu/\nSuites: noble\nComponents: main universe\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n";
        fs::write(parts.join(UBUNTU_SOURCES), ubuntu_body).unwrap();
        fs::write(
            parts.join("microsoft-prod.list"),
            "deb https://packages.microsoft.com/ubuntu/24.04/prod noble main\n",
        )
        .unwrap();
        fs::write(
            parts.join("broken-third-party.sources"),
            "Types: deb\nURIs: https://broken.invalid/repo\nSuites: noble\nComponents: main\n",
        )
        .unwrap();

        let staged_root;
        {
            let apt = UbuntuAptSources::stage_from(&etc_apt.0).unwrap();
            staged_root = apt.temp_dir.clone();
            let mut entries: Vec<_> = fs::read_dir(&apt.source_parts)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            entries.sort();
            assert_eq!(entries, vec![UBUNTU_SOURCES.to_owned()]);
            assert_eq!(
                fs::read_to_string(apt.source_parts.join(UBUNTU_SOURCES)).unwrap(),
                ubuntu_body
            );
            assert_eq!(
                apt.apt_args(),
                vec![
                    "-o".to_owned(),
                    format!("Dir::Etc::sourcelist={}", legacy.display()),
                    "-o".to_owned(),
                    format!("Dir::Etc::sourceparts={}", apt.source_parts.display()),
                    "-o".to_owned(),
                    "APT::Get::List-Cleanup=0".to_owned(),
                ]
            );
        }
        assert!(!staged_root.exists());
    }

    #[test]
    fn ubuntu_sources_without_legacy_sources_list() {
        let etc_apt = TempDir::new("stage-bubblewrap-deb822");
        let parts = etc_apt.0.join(SOURCES_LIST_D);
        fs::create_dir(&parts).unwrap();
        fs::write(parts.join(UBUNTU_SOURCES), "Types: deb\n").unwrap();
        fs::write(
            parts.join("microsoft-prod.list"),
            "deb https://packages.microsoft.com/ubuntu/24.04/prod noble main\n",
        )
        .unwrap();

        let staged_root;
        {
            let apt = UbuntuAptSources::stage_from(&etc_apt.0).unwrap();
            staged_root = apt.temp_dir.clone();
            assert_eq!(apt.source_list, Path::new(DEV_NULL));
            assert!(apt.source_parts.join(UBUNTU_SOURCES).is_file());
            assert!(!apt.source_parts.join("microsoft-prod.list").exists());
            assert_eq!(apt.apt_args()[1], "Dir::Etc::sourcelist=/dev/null");
        }
        assert!(!staged_root.exists());
    }

    #[test]
    fn legacy_sources_list_excludes_source_parts() {
        let etc_apt = TempDir::new("stage-bubblewrap-legacy");
        let parts = etc_apt.0.join(SOURCES_LIST_D);
        fs::create_dir(&parts).unwrap();
        let legacy = etc_apt.0.join(SOURCES_LIST);
        fs::write(&legacy, "deb http://archive.ubuntu.com/ubuntu noble main\n").unwrap();
        fs::write(
            parts.join("microsoft-prod.list"),
            "deb https://packages.microsoft.com/ubuntu/24.04/prod noble main\n",
        )
        .unwrap();

        let staged_root;
        {
            let apt = UbuntuAptSources::stage_from(&etc_apt.0).unwrap();
            staged_root = apt.temp_dir.clone();
            assert_eq!(apt.source_list, legacy);
            assert_eq!(fs::read_dir(&apt.source_parts).unwrap().count(), 0);
        }
        assert!(!staged_root.exists());
    }

    #[test]
    fn missing_ubuntu_sources_fails() {
        let etc_apt = TempDir::new("stage-bubblewrap-empty");
        let parts = etc_apt.0.join(SOURCES_LIST_D);
        fs::create_dir(&parts).unwrap();
        fs::write(
            parts.join("microsoft-prod.list"),
            "deb https://packages.microsoft.com/ubuntu/24.04/prod noble main\n",
        )
        .unwrap();

        let error = UbuntuAptSources::stage_from(&etc_apt.0).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
    }
}
