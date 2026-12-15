mod support;

use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::process::Command;
use support::Scratch;
use verifyzimtohrli::schema::Fixture;
use verifyzimtohrli::synthetic::{cuts, generate, validate};

#[test]
fn independent_hashes_detect_a_rehashed_sample_a_duplicate_and_a_missing_family() {
    let mut cases = generate().unwrap();
    validate(&cases).unwrap();
    assert_eq!(cases.len(), 129);
    assert_eq!(
        cases.iter().filter(|p| p.fixture.reference.shape[0] == 2).count(),
        25
    );
    assert_eq!(
        cases.iter().filter(|p| p.fixture.reference.shape[1] > 3948).count(),
        68
    );

    // Change one valid f32 word, then repair its embedded checksum. Only the
    // independent inventory can distinguish this from a valid new fixture.
    let original = cases[0].clone();
    cases[0].fixture.reference.words[0] = "3f000000".to_owned();
    cases[0].fixture.reference.rehash().unwrap();
    cases[0].fixture.validate().unwrap();
    assert!(validate(&cases).unwrap_err().contains("first-1: reference shape or SHA-256"));
    cases[0] = original;

    let saved = cases[1].fixture.clone();
    cases[1].fixture.reference = cases[0].fixture.reference.clone();
    cases[1].fixture.estimate = cases[0].fixture.estimate.clone();
    assert!(validate(&cases).unwrap_err().contains("duplicate waveform pair"));
    cases[1].fixture = saved;

    cases.swap(0, 1);
    assert!(validate(&cases).unwrap_err().contains("expected first-1, got final-1"));
    cases.swap(0, 1);
    cases.retain(|p| !p.id.starts_with("sweep-"));
    assert_eq!(cases.len(), 124);
    assert!(validate(&cases).unwrap_err().contains("expected 129 pairs"));
}

#[test]
fn chunks_end_once_and_empty_waveforms_never_count() {
    assert!(Fixture::new("empty".into(), 1, &[], &[]).is_err());
    assert!(cuts(1).next().is_none());
    assert_eq!(cuts(32).collect::<Vec<_>>(), [1, 7, 31]);
    assert_eq!(cuts(565).last(), Some(564));
    assert_eq!(cuts(4512).last(), Some(4097));
}

#[test]
fn export_preserves_words_and_refuses_an_existing_directory() {
    let scratch = Scratch::new();
    let dir = scratch.0.join("export");
    let export = || {
        Command::new(env!("CARGO_BIN_EXE_synthetic"))
            .arg("export")
            .arg(&dir)
            .output()
            .unwrap()
    };
    let output = export();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let case: Fixture = serde_json::from_slice(&fs::read(dir.join("final-32.json")).unwrap()).unwrap();
    case.validate().unwrap();
    assert_eq!(case.estimate.words[31], "bf400000");
    assert_eq!(case.recipe, "synthetic-v1/final-32");

    // A legal trailing newline makes even a deterministic rewrite observable.
    let first = dir.join("first-1.json");
    let mut bytes = fs::read(&first).unwrap();
    bytes.push(b'\n');
    fs::write(first, bytes).unwrap();
    let digest = |path: &Path| Sha256::digest(fs::read(path).unwrap());
    let before: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let hash = digest(&path);
            (path, hash)
        })
        .collect();
    assert_eq!(before.len(), 129);

    let refused = export();
    let reason = String::from_utf8_lossy(&refused.stderr);
    assert!(!refused.status.success(), "existing directory accepted");
    assert!(reason.contains("AlreadyExists"), "{reason}");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), before.len());
    for (path, hash) in before {
        assert_eq!(digest(&path), hash, "changed export: {}", path.display());
    }
}
