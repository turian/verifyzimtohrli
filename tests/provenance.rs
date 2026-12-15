//! Check the inventories against their independent records. The holdout and
//! synthetic tests already check notice files and waveforms against those lists.
use std::path::Path;
use verifyzimtohrli::holdout::read_pinned;

const REVIEW: &str = include_str!("../docs/publication/review.md");

// Accept Markdown punctuation and line wrapping without pinning unrelated prose.
fn recorded<'a>(record: &'a str, object: &str) -> &'a str {
    let (_, tail) = record
        .rsplit_once(object)
        .unwrap_or_else(|| panic!("missing record for {object}"));
    tail.split(|c: char| !c.is_ascii_hexdigit())
        .find(|word| word.len() == 64)
        .unwrap_or_else(|| panic!("missing SHA-256 for {object}"))
}

fn check_publication(manifest: &str) -> Result<(), String> {
    for line in manifest.lines() {
        let (digest, name) = line.split_once("  ").ok_or("invalid SHA256SUMS row")?;
        let path = Path::new("docs/publication").join(name);
        read_pinned(&path, digest)?;
        assert_eq!(digest, recorded(REVIEW, &format!("]({name})")), "{name}");
    }
    Ok(())
}

#[test]
fn publication_freeze_matches_the_independent_reading() {
    let dir = Path::new("docs/publication");
    let bytes = read_pinned(&dir.join("SHA256SUMS"), recorded(REVIEW, "](SHA256SUMS)")).unwrap();
    let manifest = std::str::from_utf8(&bytes).unwrap();
    check_publication(manifest).unwrap();
    read_pinned(&dir.join("walkthrough.md"), recorded(REVIEW, "](walkthrough.md)")).unwrap();

    // Substitute a real, independently approved file under the other file's
    // digest. The mismatch must be caught even if both objects are present.
    let swapped = manifest.replacen("specification.md", "predictions.md", 1);
    let error = check_publication(&swapped).unwrap_err();
    assert!(error.contains("predictions.md: SHA-256 mismatch"), "{error}");
}

#[test]
fn notice_and_fixture_inventories_match_their_reviewed_pins() {
    for (path, record) in [
        ("rights/notices.json", include_str!("../docs/permissions.md")),
        ("fixtures/synthetic/v1.json", include_str!("../docs/synthetic.md")),
    ] {
        read_pinned(Path::new(path), recorded(record, path)).unwrap();
    }
}
