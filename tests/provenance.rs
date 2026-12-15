//! Check the inventories against their independent records. The holdout and
//! synthetic tests already check notice files and waveforms against those lists.
mod support;

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use support::Scratch;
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

fn check_entries(dir: &Path, manifest: &str) -> Result<(), String> {
    let mut expected: BTreeSet<OsString> = ["SHA256SUMS", "review.md", "walkthrough.md"]
        .into_iter()
        .map(OsString::from)
        .collect();
    for line in manifest.lines() {
        let (_, name) = line.split_once("  ").ok_or("invalid SHA256SUMS row")?;
        if !expected.insert(name.into()) {
            return Err(format!("duplicate publication entry: {name}"));
        }
    }
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        if !entry.file_type().unwrap().is_file() || !expected.remove(&entry.file_name()) {
            return Err(format!("unexpected publication entry: {:?}", entry.file_name()));
        }
    }
    if !expected.is_empty() {
        return Err(format!("missing publication entries: {expected:?}"));
    }
    Ok(())
}

#[test]
fn publication_freeze_matches_the_independent_reading() {
    let dir = Path::new("docs/publication");
    let bytes = read_pinned(&dir.join("SHA256SUMS"), recorded(REVIEW, "](SHA256SUMS)")).unwrap();
    let manifest = std::str::from_utf8(&bytes).unwrap();
    check_entries(dir, manifest).unwrap();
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

#[test]
fn publication_inventory_requires_each_listed_regular_file_exactly_once() {
    let scratch = Scratch::new();
    let dir = &scratch.0;
    let manifest = include_str!("../docs/publication/SHA256SUMS");
    for entry in fs::read_dir("docs/publication").unwrap() {
        fs::write(dir.join(entry.unwrap().file_name()), b"").unwrap();
    }
    check_entries(dir, manifest).unwrap();
    let duplicate = format!("{}\n{manifest}", manifest.lines().next().unwrap());
    let error = check_entries(dir, &duplicate).unwrap_err();
    assert_eq!(error, "duplicate publication entry: specification.md");

    let extra = dir.join("unlisted.md");
    fs::write(&extra, b"").unwrap();
    let error = check_entries(dir, manifest).unwrap_err();
    assert!(error.contains("unexpected") && error.contains("unlisted.md"), "{error}");
    fs::remove_file(extra).unwrap();
    check_entries(dir, manifest).unwrap();
    let listed = dir.join("specification.md");
    fs::remove_file(&listed).unwrap();
    let error = check_entries(dir, manifest).unwrap_err();
    assert!(error.contains("missing") && error.contains("specification.md"), "{error}");

    // Use a listed name so that rejecting an extra entry cannot mask a type error.
    let reject_nonfile = || {
        let error = check_entries(dir, manifest).unwrap_err();
        assert!(error.contains("unexpected") && error.contains("specification.md"), "{error}");
    };
    fs::create_dir(&listed).unwrap();
    reject_nonfile();
    fs::remove_dir(&listed).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("predictions.md", &listed).unwrap();
        assert!(listed.is_file(), "the link must resolve to a regular file");
        reject_nonfile();
        fs::remove_file(&listed).unwrap();
    }
    fs::write(listed, b"").unwrap();
    check_entries(dir, manifest).unwrap();
}
