//! The logic of `make fuzz`, run with stable cargo on the seeds and on a small fixed sweep.
use std::{fs, panic::catch_unwind, path::PathBuf};

#[path = "../fuzz/harness.rs"]
mod harness;

type Target = fn(&[u8], bool) -> bool;

const TARGETS: [(&str, Target); 4] = [
    ("comparison", harness::comparison),
    ("receipt", harness::receipt),
    ("reference_summary", harness::reference_summary),
    ("test_tally", harness::test_tally),
];

fn seeds(target: &str) -> Vec<(PathBuf, Vec<u8>)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds").join(target);
    let mut seeds: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| {
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    seeds.sort();
    seeds
}

#[test]
fn every_target_accepts_a_seed_and_holds_on_all_of_them() {
    for (name, target) in TARGETS {
        let accepted = seeds(name).iter().filter(|(_, data)| target(data, false)).count();
        // A target whose reader never accepts would check nothing.
        assert!(accepted > 0, "{name} accepts no seed");
    }
}

#[test]
fn every_planted_mistake_is_found_by_a_seed() {
    for (name, target) in TARGETS {
        let found = seeds(name)
            .iter()
            .any(|(_, data)| catch_unwind(|| target(data, true)).is_err());
        assert!(found, "no seed of {name} exposes its planted mistake");
    }
}

#[test]
fn inserting_or_deleting_one_byte_never_breaks_a_rule() {
    // Offsets step by a prime, so the sweep stays small and still crosses every field.
    for (target, what) in [
        (harness::comparison as Target, b'a'),
        (harness::comparison, b'p'),
        (harness::receipt, b'm'),
        (harness::reference_summary, b's'),
    ] {
        for offset in (0u16..3600).step_by(7) {
            let [low, high] = offset.to_le_bytes();
            for edit in [&[1, 0][..], &[0, 1, b'-'], &[0, 1, b'9'], &[1, 1, b'0']] {
                let mut data = vec![what, b'@', low, high];
                data.extend_from_slice(edit);
                target(&data, false);
            }
        }
    }
}
