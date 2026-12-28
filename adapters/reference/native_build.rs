//! How a build of pinned Google is laid out, shared by the release check and the
//! comparisons on fresh inputs.
use std::path::{Path, PathBuf};
use std::process::Command;

/// Each pinned download and the folder it unpacks into.
/// Unpack Google before populating its third_party/highway directory.
pub const ARCHIVES: [(&str, &str); 3] = [
    ("python", "python"),
    ("google", "source"),
    ("highway", "source/third_party/highway"),
];

/// Unpack a pinned archive into a folder that exists.
pub fn unpack(archive: &Path, target: &Path) -> Command {
    let mut cmd = Command::new("/usr/bin/tar");
    cmd.arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(target)
        .args(["--strip-components=1", "--no-same-owner"]);
    cmd
}

/// What the builder reads besides its stage and `/adapter`, as (target, source).
/// `root` is this repository.
pub fn inputs(root: &Path) -> [(&'static str, PathBuf); 3] {
    [
        ("/source.json", root.join("provenance/source.json")),
        ("/alignment", root.join("fixtures/alignment")),
        ("/filter", root.join("fixtures/filter")),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archives_never_keep_their_recorded_owner() {
        let cmd = unpack(Path::new("/in/google.tar.gz"), Path::new("/stage/source"));
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert!(args.contains(&"--no-same-owner"), "{args:?}");
    }

    #[test]
    fn an_archive_never_unpacks_over_an_earlier_one_inside_it() {
        // Unpacking a folder after one inside it could replace what we just put there.
        for (i, (name, target)) in ARCHIVES.iter().enumerate() {
            for (earlier, inside) in &ARCHIVES[..i] {
                assert!(!Path::new(inside).starts_with(target), "{earlier} before {name}");
            }
        }
        assert!(ARCHIVES.iter().any(|(_, target)| *target == "source/third_party/highway"));
    }

    #[test]
    fn the_builder_finds_every_file_it_reads_under_its_mounts() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let builder = [include_str!("build.rs"), include_str!("observe.py")].concat();
        for (target, source) in inputs(root) {
            // Read the names such as "/filter/trace.py" from the builder itself.
            let quoted = format!("\"{target}");
            let names: Vec<_> = builder
                .split(quoted.as_str())
                .skip(1)
                .map(|rest| rest.split('"').next().unwrap().trim_start_matches('/'))
                .collect();
            assert!(!names.is_empty(), "the builder reads nothing under {target}");
            for name in names {
                let file = if name.is_empty() { source.clone() } else { source.join(name) };
                assert!(file.exists(), "{target}/{name} is not at {}", file.display());
            }
        }
    }
}
