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
