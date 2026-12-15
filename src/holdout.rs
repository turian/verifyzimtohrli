//! Offline checks for an independently frozen corpus and unpacked private artifacts.
//! We validate bytes and declared permissions, not the truth of a rights decision.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

fn check_hash(bytes: &[u8], expected: &str) -> Result<(), String> {
    let actual = format!("{:x}", Sha256::digest(bytes));
    if actual != expected {
        return Err(format!("SHA-256 mismatch: expected {expected}, got {actual}"));
    }
    Ok(())
}

/// Read the pinned bytes once. Obtain the expected hash from the independent freeze.
pub fn read_pinned(path: &Path, expected: &str) -> Result<Vec<u8>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    check_hash(&bytes, expected).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes)
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn present(s: &str) -> bool {
    !s.is_empty() && s.trim() == s
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grant {
    original_sha256: String,
    reference_sha256: String,
    source: String,
    group: String,
    credit: String,
    terms: String,
    scope: String,
    tuning_overlap: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recording {
    original_sha256: String,
    reference_sha256: String,
    acquisition: String,
    preprocessing: String,
    channels: usize,
    samples_per_channel: usize,
    split: String,
    material: String,
    density: String,
    envelope: String,
    pairs: Vec<Pair>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    id: String,
    estimate_sha256: String,
    condition: String,
    recipe: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    version: String,
    sample_rate: u32,
    recordings: Vec<Recording>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Counts {
    pub sources: usize,
    pub pairs: usize,
    pub held_groups: usize,
    pub held_pairs: usize,
}

fn check_audio(root: &Path, sha: &str, rec: &Recording) -> Result<bool, String> {
    if !digest(sha) {
        return Err("invalid staged audio SHA-256".into());
    }
    let path = root.join(format!("{sha}.f32le"));
    let meta = path.symlink_metadata().map_err(|e| format!("{sha}: {e}"))?;
    let size = rec.samples_per_channel.checked_mul(4 * rec.channels);
    if !meta.is_file() || size != usize::try_from(meta.len()).ok() || size.is_none() {
        return Err(format!("{sha}: expected a regular file of the declared shape"));
    }
    let bytes = read_pinned(&path, sha)?;
    if Some(bytes.len()) != size {
        return Err(format!("{sha}: changed byte count"));
    }
    let mut active = false;
    let mut asymmetric = false;
    for (i, word) in bytes.chunks_exact(4).enumerate() {
        let x = f32::from_le_bytes(word.try_into().unwrap());
        if !(-1.0..=1.0).contains(&x) {
            return Err(format!("{sha}: invalid sample at flat index {i}"));
        }
        active |= x != 0.0;
        if rec.channels == 2 && i < rec.samples_per_channel {
            let offset = 4 * (i + rec.samples_per_channel);
            let y = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            asymmetric |= x != y;
        }
    }
    if !active {
        return Err(format!("{sha}: completely silent substitute"));
    }
    Ok(asymmetric)
}

/// Pass only pinned inputs here. No rights decision comes from the candidate.
pub fn check_stage(root: &Path, plan: &[u8], grants: &[u8]) -> Result<Counts, String> {
    let plan: Plan = serde_json::from_slice(plan).map_err(|e| format!("plan: {e}"))?;
    if plan.version != "real-v1" || plan.sample_rate != 48_000 {
        return Err("expected real-v1 at 48000 Hz".into());
    }
    let grants: Vec<Grant> = serde_json::from_slice(grants).map_err(|e| format!("grants: {e}"))?;
    let mut approved = HashMap::new();
    let mut exposed_groups = HashSet::new();
    for g in &grants {
        if !digest(&g.original_sha256)
            || !digest(&g.reference_sha256)
            || !present(&g.source)
            || !present(&g.group)
            || !present(&g.terms)
            || !present(&g.credit)
            || g.scope != "private-verification"
            || !matches!(g.tuning_overlap.as_str(), "clear" | "known" | "unknown")
            || approved.insert(&g.original_sha256, g).is_some()
        {
            return Err(format!("invalid or duplicate grant for {}", g.source));
        }
        if g.tuning_overlap != "clear" {
            exposed_groups.insert(&g.group);
        }
    }

    let mut sources = HashSet::new();
    let mut references = HashSet::new();
    let mut pairs = HashSet::new();
    let mut ids = HashSet::new();
    let mut groups = HashMap::new();
    let mut held = HashSet::new();
    let mut split_by_audio = HashMap::new();
    let mut held_pairs = 0;
    let mut mono = false;
    let mut stereo = false;
    let mut coverage = HashSet::new();
    let conditions = ["identity", "gain", "timing", "coding", "dropout", "reconstruction"];
    for r in &plan.recordings {
        let g = approved
            .get(&r.original_sha256)
            .ok_or_else(|| format!("no reviewed grant for {}", r.original_sha256))?;
        if !sources.insert(&g.source) || !references.insert(&r.reference_sha256) {
            return Err(format!("duplicate source or reference: {}", g.source));
        }
        if g.reference_sha256 != r.reference_sha256 {
            return Err(format!("unreviewed reference bytes: {}", g.source));
        }
        if r.pairs.is_empty()
            || !present(&r.acquisition)
            || !present(&r.preprocessing)
            || !matches!(r.channels, 1 | 2)
            || r.samples_per_channel == 0
            || !matches!(r.split.as_str(), "development" | "holdout")
            || !matches!(r.material.as_str(), "speech" | "music")
            || !matches!(r.density.as_str(), "quiet" | "dense")
            || !matches!(r.envelope.as_str(), "sustained" | "transient")
        {
            return Err(format!("incomplete recording: {}", g.source));
        }
        if groups.insert(&g.group, &r.split).is_some_and(|prev| prev != &r.split) {
            return Err(format!("split leakage in group {}", g.group));
        }
        if r.split == "holdout" {
            if exposed_groups.contains(&g.group) {
                return Err(format!("uncleared tuning overlap: {}", g.source));
            }
            held.insert(&g.group);
            held_pairs += r.pairs.len();
        }
        coverage.extend([r.material.as_str(), r.density.as_str(), r.envelope.as_str()]);
        mono |= r.channels == 1;
        stereo |= check_audio(root, &r.reference_sha256, r)?;
        for p in &r.pairs {
            if !present(&p.id)
                || !ids.insert(&p.id)
                || !present(&p.recipe)
                || !conditions.contains(&p.condition.as_str())
                || !pairs.insert((&r.reference_sha256, &p.estimate_sha256))
                || (p.condition == "identity") != (p.estimate_sha256 == r.reference_sha256)
            {
                return Err(format!("invalid or duplicate pair: {}", p.id));
            }
            for hash in [&r.reference_sha256, &p.estimate_sha256] {
                if split_by_audio.insert(hash, &r.split).is_some_and(|prev| prev != &r.split) {
                    return Err(format!("audio crosses splits: {}", p.id));
                }
            }
            if p.condition != "identity" {
                check_audio(root, &p.estimate_sha256, r)?;
            }
            coverage.insert(p.condition.as_str());
        }
    }
    let counts = Counts {
        sources: sources.len(),
        pairs: pairs.len(),
        held_groups: held.len(),
        held_pairs,
    };
    if counts.sources < 32 || counts.pairs < 192 || counts.held_groups == 0 {
        return Err(format!("insufficient inventory: {counts:?}"));
    }
    if !mono || !stereo {
        return Err("need both mono and asymmetric stereo references".into());
    }
    for key in ["speech", "music", "quiet", "dense", "sustained", "transient"]
        .into_iter()
        .chain(conditions)
    {
        if !coverage.contains(key) {
            return Err(format!("missing coverage: {key}"));
        }
    }
    Ok(counts)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    destination: String,
    files: Vec<Entry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    path: String,
    sha256: String,
    kind: String,
}

/// Compare every extracted file against an independently reviewed inventory.
/// Refuse symlinks and special files, including paths which point outside the tree.
pub fn check_bundle(root: &Path, destination: &str, allowlist: &[u8]) -> Result<usize, String> {
    let bundle: Bundle = serde_json::from_slice(allowlist).map_err(|e| format!("allowlist: {e}"))?;
    if !matches!(destination, "suite" | "wheel" | "sdist") || bundle.destination != destination {
        return Err("unapproved or mismatched private destination".into());
    }
    let mut files = HashMap::new();
    let mut kinds = HashSet::new();
    for f in &bundle.files {
        let allowed = matches!(f.kind.as_str(), "license" | "notice" | "code" | "docs" | "metadata")
            || (destination == "suite" && f.kind == "synthetic");
        if !allowed || !digest(&f.sha256) || files.insert(f.path.as_str(), &f.sha256).is_some() {
            return Err(format!("invalid or restricted entry: {}", f.path));
        }
        kinds.insert(f.kind.as_str());
    }
    if !kinds.contains("license") || !kinds.contains("notice") {
        return Err("missing license or notices".into());
    }
    if !root.symlink_metadata().map_err(|e| e.to_string())?.is_dir() {
        return Err("expected a regular bundle directory".into());
    }
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if kind.is_dir() {
                dirs.push(path);
                continue;
            }
            if !kind.is_file() {
                return Err(format!("non-regular bundle entry: {}", path.display()));
            }
            let name = path.strip_prefix(root).map_err(|e| e.to_string())?;
            let name = name.to_str().ok_or("non-UTF-8 bundle path")?;
            let hash = files.remove(name).ok_or_else(|| format!("unlisted file: {name}"))?;
            read_pinned(&path, hash)?;
        }
    }
    if !files.is_empty() {
        return Err(format!("{} listed files absent", files.len()));
    }
    Ok(bundle.files.len())
}
