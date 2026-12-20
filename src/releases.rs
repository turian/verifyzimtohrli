//! Pinned torchzimtohrli releases, shared by the controls and the application recount.
//!
//! Each entry names a published tag's commit, archive and manifest digests
//! and the SHA-256 of its compact sorted `module_sha256` map.
//! We retain the historical in-tree worker digests. The application pins
//! its own worker separately for new releases.
//! See docs/controls.md and docs/application.md.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedRelease {
    pub version: &'static str,
    pub commit: &'static str,
    pub modules_sha256: &'static str,
    pub wheel_sha256: &'static str,
    pub sdist_sha256: &'static str,
    pub manifest_sha256: &'static str,
    pub adapter_sha256: Option<&'static str>,
    pub require_py_typed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecountRelease {
    pub release: PinnedRelease,
    pub require_levels: bool,
}

pub const PINNED_RELEASES: [PinnedRelease; 4] = [
    // Tag v0.9.0.
    PinnedRelease {
        version: "0.9.0",
        commit: "330367e8c072aeb00b1a2e993ad3c383202dcaff",
        modules_sha256: "058f1813edfe5716ac368c0f132490ffdb80a4b28bf8f4a94b7c3e516019b2b8",
        wheel_sha256: "efde5e8f745114c87e0b1cac0feef7811a4aae9c9913e1d225b62e9276262527",
        sdist_sha256: "d8f90943444d48c061da764fe1d013c60c63d29b033115e2de4f757676f1ccfa",
        manifest_sha256: "257e786dc6bf439bcea41534decf98dbcd06aae3b7717d3a327c87f5a7292f83",
        adapter_sha256: Some("022a9e019c76167296f16af82e9f910f5cbcb0dedffb5003023ad3957e75bb61"),
        require_py_typed: false,
    },
    // Tag v0.9.1.
    PinnedRelease {
        version: "0.9.1",
        commit: "e999da870998b0576674b627dc90584c67b4eaef",
        modules_sha256: "bb5d300d9dce239735b89fba48518dd1e583a1ef9e4aa23391a768e33c87673c",
        wheel_sha256: "64df59061702a06a3a64958f1ac89577e0aaa817cf04b812ae7aa88e0ee68993",
        sdist_sha256: "e1f9ed3e6170def2c0a8b42887d83e62ffd81a278baadb8e2447ffd16ede463b",
        manifest_sha256: "00eed03202357ec4d98059e6dba2061a3575412b0181866cd305ae30666df748",
        adapter_sha256: Some("464eb3e4d430721912ab9f2c3b06dbaa98a6f6a1bf9e9a0c58ab9af9c2eac721"),
        require_py_typed: true,
    },
    // Tag v0.9.2.
    PinnedRelease {
        version: "0.9.2",
        commit: "85ff927f13d797a63d37494a423dae598982b97d",
        modules_sha256: "6b9f8493b7c31ffaf17e514e9b083b257f669e19165db97e2339fd7e70e4b9f3",
        wheel_sha256: "001829b4b979b8059f30a4bb66e75b916024b0be64ad6b8dc3f045471c431f07",
        sdist_sha256: "64451ddbd1a8fc75f03ebe3d0486f7ac82d0696e3668376e275df7bbdf48e0b0",
        manifest_sha256: "69bc5e3a10cb6a3623cadc3cfaebc41c648695b0e7039b3063c7b7f9de712dcc",
        adapter_sha256: Some("d7bd22caa7b950415017b898be1a80a1b851db266bd90a6ba0a86c84baae9077"),
        require_py_typed: true,
    },
    // Tag v0.9.3.
    PinnedRelease {
        version: "0.9.3",
        commit: "3bfe4d3f4282052256942e57eb884c85b37d80ca",
        modules_sha256: "dba70f6caedbfd8be232e187724a3b58d77d13a2be2e54bea2620e3f3a47010f",
        wheel_sha256: "534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c",
        sdist_sha256: "516493ef2d17f83cebe5b7bf5b4c3ae21e6866b4d7842e677815f6af4ceb08b2",
        manifest_sha256: "ea1613c9568a5b96d992cd64649ae409f7d104f5be3fc531ac17f6643a09f5c4",
        adapter_sha256: Some("68808673e64383f6bd7e0d9a5e93bb66b4fc3b9edd702220153974afbb44626d"),
        require_py_typed: true,
    },
];

/// The releases whose worker blocks the application recount accepts.
///
/// We pin them here, apart from this crate's own version, so a verifier release
/// does not move the labels that audio-factors' pinned worker emits. Changing
/// this list is a reviewed re-pin. Each entry's `release` must equal one entry
/// of [`PINNED_RELEASES`], field for field (including `adapter_sha256`).
///
/// The 0.9.1 adapter emits no level outputs (`require_levels: false`). The
/// 0.9.2 and 0.9.3 adapters (turian/torchzimtohrli#330) emit all four raw
/// excursion outputs (`require_levels: true`), which the recount requires for
/// 0.9.2 and 0.9.3.
pub const RECOUNT_RELEASES: [RecountRelease; 3] = [
    RecountRelease {
        release: PinnedRelease {
            version: "0.9.1",
            commit: "e999da870998b0576674b627dc90584c67b4eaef",
            modules_sha256: "bb5d300d9dce239735b89fba48518dd1e583a1ef9e4aa23391a768e33c87673c",
            wheel_sha256: "64df59061702a06a3a64958f1ac89577e0aaa817cf04b812ae7aa88e0ee68993",
            sdist_sha256: "e1f9ed3e6170def2c0a8b42887d83e62ffd81a278baadb8e2447ffd16ede463b",
            manifest_sha256: "00eed03202357ec4d98059e6dba2061a3575412b0181866cd305ae30666df748",
            adapter_sha256: Some("464eb3e4d430721912ab9f2c3b06dbaa98a6f6a1bf9e9a0c58ab9af9c2eac721"),
            require_py_typed: true,
        },
        require_levels: false,
    },
    RecountRelease {
        release: PinnedRelease {
            version: "0.9.2",
            commit: "85ff927f13d797a63d37494a423dae598982b97d",
            modules_sha256: "6b9f8493b7c31ffaf17e514e9b083b257f669e19165db97e2339fd7e70e4b9f3",
            wheel_sha256: "001829b4b979b8059f30a4bb66e75b916024b0be64ad6b8dc3f045471c431f07",
            sdist_sha256: "64451ddbd1a8fc75f03ebe3d0486f7ac82d0696e3668376e275df7bbdf48e0b0",
            manifest_sha256: "69bc5e3a10cb6a3623cadc3cfaebc41c648695b0e7039b3063c7b7f9de712dcc",
            adapter_sha256: Some("d7bd22caa7b950415017b898be1a80a1b851db266bd90a6ba0a86c84baae9077"),
            require_py_typed: true,
        },
        require_levels: true,
    },
    RecountRelease {
        release: PinnedRelease {
            version: "0.9.3",
            commit: "3bfe4d3f4282052256942e57eb884c85b37d80ca",
            modules_sha256: "dba70f6caedbfd8be232e187724a3b58d77d13a2be2e54bea2620e3f3a47010f",
            wheel_sha256: "534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c",
            sdist_sha256: "516493ef2d17f83cebe5b7bf5b4c3ae21e6866b4d7842e677815f6af4ceb08b2",
            manifest_sha256: "ea1613c9568a5b96d992cd64649ae409f7d104f5be3fc531ac17f6643a09f5c4",
            adapter_sha256: Some("68808673e64383f6bd7e0d9a5e93bb66b4fc3b9edd702220153974afbb44626d"),
            require_py_typed: true,
        },
        require_levels: true,
    },
];

/// Return `release` only when it is one of `pinned`, field for field, and carries
/// syntactically valid lowercase hex commit and SHA-256 digests.
pub fn pinned_release(
    release: PinnedRelease,
    pinned: &[PinnedRelease],
) -> Result<PinnedRelease, &'static str> {
    let hex_lower = |s: &str, len: usize| {
        s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    };
    let adapter_valid = match release.adapter_sha256 {
        Some(digest) => hex_lower(digest, 64),
        None => !matches!(release.version, "0.9.0" | "0.9.1" | "0.9.2" | "0.9.3"),
    };
    if !hex_lower(release.commit, 40)
        || !hex_lower(release.modules_sha256, 64)
        || !hex_lower(release.wheel_sha256, 64)
        || !hex_lower(release.sdist_sha256, 64)
        || !hex_lower(release.manifest_sha256, 64)
        || !adapter_valid
    {
        return Err("recount release is not a pinned release");
    }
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
    fn all_pinned_releases_have_valid_lowercase_hex_digests() {
        assert_eq!(PINNED_RELEASES.len(), 4);
        assert_eq!(PINNED_RELEASES[3].version, "0.9.3");
        for entry in PINNED_RELEASES {
            assert_eq!(pinned_release(entry, &PINNED_RELEASES), Ok(entry));
        }
    }

    #[test]
    fn recount_releases_match_pinned_v0_9_1_through_v0_9_3_entries() {
        assert_eq!(
            pinned_release(RECOUNT_RELEASES[0].release, &PINNED_RELEASES),
            Ok(PINNED_RELEASES[1])
        );
        assert_eq!(RECOUNT_RELEASES[0].release.version, "0.9.1");
        assert!(!RECOUNT_RELEASES[0].require_levels);

        assert_eq!(
            pinned_release(RECOUNT_RELEASES[1].release, &PINNED_RELEASES),
            Ok(PINNED_RELEASES[2])
        );
        assert_eq!(RECOUNT_RELEASES[1].release.version, "0.9.2");
        assert!(RECOUNT_RELEASES[1].require_levels);

        assert_eq!(
            pinned_release(RECOUNT_RELEASES[2].release, &PINNED_RELEASES),
            Ok(PINNED_RELEASES[3])
        );
        assert_eq!(RECOUNT_RELEASES[2].release.version, "0.9.3");
        assert!(RECOUNT_RELEASES[2].require_levels);
    }

    #[test]
    fn a_changed_controls_pin_without_the_recount_constant_is_refused() {
        let edits: [fn(&mut PinnedRelease); 8] = [
            |r| r.version = "0.9.4",
            |r| r.commit = "330367e8c072aeb00b1a2e993ad3c383202dcaff",
            |r| r.modules_sha256 = "058f1813edfe5716ac368c0f132490ffdb80a4b28bf8f4a94b7c3e516019b2b8",
            |r| r.wheel_sha256 = "efde5e8f745114c87e0b1cac0feef7811a4aae9c9913e1d225b62e9276262527",
            |r| r.sdist_sha256 = "d8f90943444d48c061da764fe1d013c60c63d29b033115e2de4f757676f1ccfa",
            |r| r.manifest_sha256 = "257e786dc6bf439bcea41534decf98dbcd06aae3b7717d3a327c87f5a7292f83",
            |r| r.adapter_sha256 = Some("022a9e019c76167296f16af82e9f910f5cbcb0dedffb5003023ad3957e75bb61"),
            |r| r.require_py_typed = false,
        ];
        for (recount_idx, pinned_idx) in [(0, 1), (1, 2), (2, 3)] {
            for edit in edits {
                let mut pinned = PINNED_RELEASES;
                edit(&mut pinned[pinned_idx]);
                assert_eq!(
                    pinned_release(RECOUNT_RELEASES[recount_idx].release, &pinned),
                    Err("recount release is not a pinned release")
                );
            }
        }
    }

    #[test]
    fn the_application_can_own_the_worker_only_for_new_pins() {
        // A synthetic future release in a test table, never an admitted label.
        let future = PinnedRelease {
            version: "1.0.0",
            adapter_sha256: None,
            ..PINNED_RELEASES[3]
        };
        assert_eq!(pinned_release(future, &[future]), Ok(future));
        assert!(pinned_release(future, &PINNED_RELEASES).is_err());
        let altered = PinnedRelease { adapter_sha256: PINNED_RELEASES[3].adapter_sha256, ..future };
        assert!(pinned_release(altered, &[future]).is_err());

        for &old in &PINNED_RELEASES[..4] {
            let stripped = PinnedRelease { adapter_sha256: None, ..old };
            assert!(pinned_release(stripped, &[stripped]).is_err());
            assert!(pinned_release(stripped, &PINNED_RELEASES).is_err());
        }
    }

    #[test]
    fn malformed_digests_are_refused_even_if_present_in_a_custom_table() {
        let bad_cases = [
            PinnedRelease {
                wheel_sha256: "001829B4b979b8059f30a4bb66e75b916024b0be64ad6b8dc3f045471c431f07",
                ..PINNED_RELEASES[2]
            },
            PinnedRelease {
                // 63-character truncated sdist digest must be rejected.
                sdist_sha256: "d8f90943444d8c061da764fe1d013c60c63d29b033115e2de4f757676f1ccfa",
                ..PINNED_RELEASES[0]
            },
            PinnedRelease {
                adapter_sha256: Some("D7bd22caa7b950415017b898be1a80a1b851db266bd90a6ba0a86c84baae9077"),
                ..PINNED_RELEASES[2]
            },
            PinnedRelease {
                wheel_sha256: "534AA7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c",
                ..PINNED_RELEASES[3]
            },
        ];
        for bad in bad_cases {
            assert_eq!(
                pinned_release(bad, &[bad]),
                Err("recount release is not a pinned release")
            );
        }
    }
}
