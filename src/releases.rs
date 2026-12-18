//! Pinned torchzimtohrli releases, shared by the controls and the application recount.
//!
//! Each entry names a published tag's commit and the SHA-256 of its compact
//! sorted `module_sha256` map. See docs/controls.md and docs/application.md.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedRelease {
    pub version: &'static str,
    pub commit: &'static str,
    pub modules_sha256: &'static str,
    pub require_py_typed: bool,
}

pub const PINNED_RELEASES: [PinnedRelease; 2] = [
    // Tag v0.9.0.
    PinnedRelease {
        version: "0.9.0",
        commit: "330367e8c072aeb00b1a2e993ad3c383202dcaff",
        modules_sha256: "058f1813edfe5716ac368c0f132490ffdb80a4b28bf8f4a94b7c3e516019b2b8",
        require_py_typed: false,
    },
    // Tag v0.9.1.
    PinnedRelease {
        version: "0.9.1",
        commit: "e999da870998b0576674b627dc90584c67b4eaef",
        modules_sha256: "bb5d300d9dce239735b89fba48518dd1e583a1ef9e4aa23391a768e33c87673c",
        require_py_typed: true,
    },
];

/// The release whose worker blocks the application recount accepts.
///
/// We pin it here, apart from this crate's own version, so a verifier release
/// does not move the label that audio-factors' pinned worker emits. Changing it
/// is a reviewed re-pin. It must equal one entry of [`PINNED_RELEASES`].
pub const RECOUNT_RELEASE: PinnedRelease = PinnedRelease {
    version: "0.9.1",
    commit: "e999da870998b0576674b627dc90584c67b4eaef",
    modules_sha256: "bb5d300d9dce239735b89fba48518dd1e583a1ef9e4aa23391a768e33c87673c",
    require_py_typed: true,
};

/// Return `release` only when it is one of `pinned`, field for field.
pub fn pinned_release(
    release: PinnedRelease,
    pinned: &[PinnedRelease],
) -> Result<PinnedRelease, &'static str> {
    if pinned.contains(&release) {
        Ok(release)
    } else {
        Err("recount release is not a pinned release")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recount_release_is_the_pinned_v0_9_1_entry() {
        assert_eq!(pinned_release(RECOUNT_RELEASE, &PINNED_RELEASES), Ok(PINNED_RELEASES[1]));
        assert_eq!(RECOUNT_RELEASE.version, "0.9.1");
    }

    #[test]
    fn a_changed_controls_pin_without_the_recount_constant_is_refused() {
        let edits: [fn(&mut PinnedRelease); 4] = [
            |r| r.version = "0.9.2",
            |r| r.commit = "330367e8c072aeb00b1a2e993ad3c383202dcaff",
            |r| r.modules_sha256 = "058f1813edfe5716ac368c0f132490ffdb80a4b28bf8f4a94b7c3e516019b2b8",
            |r| r.require_py_typed = false,
        ];
        for edit in edits {
            let mut pinned = PINNED_RELEASES;
            edit(&mut pinned[1]);
            assert_eq!(
                pinned_release(RECOUNT_RELEASE, &pinned),
                Err("recount release is not a pinned release")
            );
        }
    }
}
