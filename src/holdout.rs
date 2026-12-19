//! Offline checks for an independently frozen corpus and unpacked private artifacts.
//! We validate bytes and declared permissions, not the truth of a rights decision.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{ErrorKind, Read};
use std::path::Path;

// Publicly documented development inputs. See docs/holdout.md for the
// evidence behind each pin. A different archive still needs overlap review.
const EXPOSED_ARCHIVES: [&str; 3] = [
    "ef9004e2bce5876c6c8b1f44e211d9d9f9400fb736b17ddc7a649b40a50cd025", // ODAQ v1
    "775de730c19f325043748a87db518d4385433238a5d5a9fd3b017efbc957d865", // SASSEC
    "badf4f6fc7a18904efe305892fd8303efea4e2d7ce31a0e21cfe10b1cc8da186", // PACC-T pilot
];

fn check_hash(hash: sha2::digest::Output<Sha256>, expected: &str) -> Result<(), String> {
    let actual = format!("{hash:x}");
    if actual != expected {
        return Err(format!(
            "SHA-256 mismatch: expected {expected}, got {actual}"
        ));
    }
    Ok(())
}

/// Read the pinned bytes once. Obtain the expected hash from the independent freeze.
pub fn read_pinned(path: &Path, expected: &str) -> Result<Vec<u8>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    check_hash(Sha256::digest(&bytes), expected).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes)
}

fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn present(s: &str) -> bool {
    !s.is_empty() && s.trim() == s
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asset {
    original_sha256: String,
    staged_sha256: String,
    source_url: String,
    archive_sha256: String,
    member: String,
    credit: String,
    terms: String,
    scope: String,
}

impl Asset {
    fn reviewed(&self) -> bool {
        digest(&self.original_sha256)
            && digest(&self.staged_sha256)
            && digest(&self.archive_sha256)
            && source_url(&self.source_url)
            && present(&self.member)
            && present(&self.terms)
            && present(&self.credit)
            && self.scope == "private-verification"
    }
}

// Validate the provenance locator offline. Never dereference it during replay.
fn source_url(value: &str) -> bool {
    let Some((scheme, rest)) = value.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("https")
        || rest.contains(|c: char| c.is_whitespace() || c.is_control() || c == '\\')
    {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.starts_with('[') {
        // A link-local interface number has no portable meaning in a source locator.
        if authority.contains('%') {
            return false;
        }
        return authority
            .strip_prefix('[')
            .and_then(|v| v.strip_suffix(']'))
            .is_some_and(|ip| ip.parse::<std::net::Ipv6Addr>().is_ok())
            || authority
                .parse::<std::net::SocketAddrV6>()
                .is_ok_and(|addr| addr.port() != 0);
    }
    let host = match authority.split_once(':') {
        Some((host, port))
            if port.bytes().all(|b| b.is_ascii_digit())
                && port.parse::<u16>().is_ok_and(|p| p != 0) =>
        {
            host
        }
        Some(_) => return false,
        None => authority,
    };
    let host = host.strip_suffix('.').unwrap_or(host);
    host.len() <= 253
        && host.split('.').all(|label| {
            (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Variant {
    id: String,
    condition: String,
    evidence: String,
    estimate: Asset,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grant {
    source: String,
    group: String,
    tuning_overlap: String,
    provider_release: String,
    mapping_url: String,
    mapping_sha256: String,
    preprocessing: String,
    channels: usize,
    samples_per_channel: usize,
    reference: Asset,
    variants: Vec<Variant>,
}

impl Grant {
    fn assets(&self) -> impl Iterator<Item = &Asset> {
        std::iter::once(&self.reference).chain(self.variants.iter().map(|v| &v.estimate))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recording {
    original_sha256: String,
    reference_sha256: String,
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
    original_sha256: String,
    estimate_sha256: String,
    condition: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    version: String,
    sample_rate: u32,
    recordings: Vec<Recording>,
}

/// Count the submitted rows before and after grouping by original and staged bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct Multiplicity {
    pub rows: usize,
    pub originals: usize,
    pub decoded: usize,
}

fn multiplicity<T: Eq + std::hash::Hash>(items: impl Iterator<Item = (T, T)>) -> Multiplicity {
    let mut originals = HashSet::new();
    let mut decoded = HashSet::new();
    let mut rows = 0;
    for (raw, pcm) in items {
        rows += 1;
        originals.insert(raw);
        decoded.insert(pcm);
    }
    Multiplicity {
        rows,
        originals: originals.len(),
        decoded: decoded.len(),
    }
}

impl Plan {
    fn references(&self) -> Multiplicity {
        multiplicity(
            self.recordings
                .iter()
                .map(|r| (&r.original_sha256, &r.reference_sha256)),
        )
    }

    fn ordered_pairs(&self) -> Multiplicity {
        multiplicity(self.recordings.iter().flat_map(|r| {
            r.pairs.iter().map(move |p| {
                (
                    (&r.original_sha256, &p.original_sha256),
                    (&r.reference_sha256, &p.estimate_sha256),
                )
            })
        }))
    }

    fn changed_estimates(&self) -> Multiplicity {
        multiplicity(self.recordings.iter().flat_map(|r| {
            r.pairs
                .iter()
                .filter(move |p| p.estimate_sha256 != r.reference_sha256)
                .map(|p| (&p.original_sha256, &p.estimate_sha256))
        }))
    }
}

#[derive(Default)]
struct Exposure {
    archive: bool,
    known: bool,
    unknown: bool,
}

/// Active development material linked to one reason for excluding a group.
/// A group can have several reasons, so these counts need not be disjoint.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DevelopmentCounts {
    pub groups: usize,
    pub sources: usize,
    pub pairs: usize,
}

impl DevelopmentCounts {
    fn record(&mut self, first_in_group: bool, changed: usize) {
        self.groups += usize::from(first_in_group);
        self.sources += 1;
        self.pairs += changed;
    }
}

/// Frozen minimum coverage floors for the overall real-v2 inventory and the
/// independent holdout confirmation subset.
pub const MIN_SOURCES: usize = 32;
pub const MIN_CHANGED_PAIRS: usize = 192;
pub const MIN_HELD_GROUPS: usize = 1;
pub const MIN_HELD_SOURCES: usize = 8;
pub const MIN_HELD_PAIRS: usize = 48;
pub const MIN_HELD_CONDITIONS: usize = 2;
pub const MIN_HELD_MATERIALS: usize = 2;

#[derive(Debug, PartialEq, Eq)]
pub struct Counts {
    pub sources: usize,
    pub active_groups: usize,
    pub pairs: usize,
    pub clear_development_sources: usize,
    pub clear_development_pairs: usize,
    pub documented_archive: DevelopmentCounts,
    pub known_tuning_overlap: DevelopmentCounts,
    pub unknown_tuning_overlap: DevelopmentCounts,
    pub held_groups: usize,
    pub held_sources: usize,
    pub held_pairs: usize,
    pub held_conditions: usize,
    pub held_materials: usize,
    pub identities: usize,
    pub conditions: usize,
    pub references: Multiplicity,
    pub ordered_pairs: Multiplicity,
    pub changed_estimates: Multiplicity,
}

/// Necessary numerical minima only. Aggregate counts cannot establish admission.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Shortfall {
    pub sources: usize,
    pub changed_pairs: usize,
    pub held_groups: usize,
    pub held_sources: usize,
    pub held_pairs: usize,
    pub held_conditions: usize,
    pub held_materials: usize,
}

pub fn shortfall(
    sources: usize,
    changed_pairs: usize,
    held_groups: usize,
    held_sources: usize,
    held_pairs: usize,
    held_conditions: usize,
    held_materials: usize,
) -> Shortfall {
    Shortfall {
        sources: MIN_SOURCES.saturating_sub(sources),
        changed_pairs: MIN_CHANGED_PAIRS.saturating_sub(changed_pairs),
        held_groups: MIN_HELD_GROUPS.saturating_sub(held_groups),
        held_sources: MIN_HELD_SOURCES.saturating_sub(held_sources),
        held_pairs: MIN_HELD_PAIRS.saturating_sub(held_pairs),
        held_conditions: MIN_HELD_CONDITIONS.saturating_sub(held_conditions),
        held_materials: MIN_HELD_MATERIALS.saturating_sub(held_materials),
    }
}

// Hash each supplied file as well as the exact samples that will be scored.
// The grant binds the pair to the reviewed transcription of the provider's mapping.
fn check_original(root: &Path, sha: &str, extension: &str) -> Result<(), String> {
    let path = root.join(format!("{sha}.{extension}"));
    let meta = path.symlink_metadata().map_err(|e| format!("{sha}: {e}"))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(format!("{sha}: missing regular nonempty {extension} file"));
    }
    let mut file = fs::File::open(&path).map_err(|e| format!("{sha}: {e}"))?;
    let mut hash = Sha256::new();
    let mut block = [0; 64 * 1024];
    loop {
        match file.read(&mut block) {
            Ok(0) => break,
            Ok(n) => hash.update(&block[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("{sha}: {e}")),
        }
    }
    check_hash(hash.finalize(), sha).map_err(|e| format!("{}: {e}", path.display()))
}

fn check_audio(root: &Path, asset: &Asset, rec: &Grant) -> Result<bool, String> {
    check_original(root, &asset.original_sha256, "original")?;
    let sha = &asset.staged_sha256;
    let path = root.join(format!("{sha}.f32le"));
    let meta = path.symlink_metadata().map_err(|e| format!("{sha}: {e}"))?;
    let size = rec.samples_per_channel.checked_mul(4 * rec.channels);
    if !meta.is_file() || size != usize::try_from(meta.len()).ok() || size.is_none() {
        return Err(format!(
            "{sha}: expected a regular file of the declared shape"
        ));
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

// Resolve related recordings before selection. Even an unselected grant can
// connect a development source to a held group through a shared waveform.
fn lineages(grants: &[Grant]) -> Vec<usize> {
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }

    let mut parents: Vec<_> = (0..grants.len()).collect();
    let mut owners = HashMap::new();
    for (i, g) in grants.iter().enumerate() {
        // Attach each earlier component to the current grant, initially a singleton.
        let mut link = |key| {
            if let Some(j) = owners.insert(key, i) {
                let previous = root(&mut parents, j);
                parents[previous] = i;
            }
        };
        link(("group", &g.group));
        link(("source", &g.source));
        for asset in g.assets() {
            link(("original", &asset.original_sha256));
            link(("staged", &asset.staged_sha256));
        }
    }
    (0..grants.len()).map(|i| root(&mut parents, i)).collect()
}

/// Pass only pinned inputs here. No rights decision comes from the candidate.
pub fn check_stage(root: &Path, plan: &[u8], grants: &[u8]) -> Result<Counts, String> {
    let plan: Plan = serde_json::from_slice(plan).map_err(|e| format!("plan: {e}"))?;
    if plan.version != "real-v2" || plan.sample_rate != 48_000 {
        return Err("expected real-v2 at 48000 Hz".into());
    }
    let grants: Vec<Grant> = serde_json::from_slice(grants).map_err(|e| format!("grants: {e}"))?;
    let mut approved = HashMap::new();
    let mut exposed_groups = HashMap::<usize, Exposure>::new();
    let mut variant_ids = HashSet::new();
    for (g, group) in grants.iter().zip(lineages(&grants)) {
        if !g.reference.reviewed()
            || !present(&g.source)
            || !present(&g.group)
            || !present(&g.provider_release)
            || !source_url(&g.mapping_url)
            || !digest(&g.mapping_sha256)
            || !present(&g.preprocessing)
            || !matches!(g.channels, 1 | 2)
            || g.samples_per_channel == 0
            || !matches!(g.tuning_overlap.as_str(), "clear" | "known" | "unknown")
            || g.variants.iter().any(|v| {
                !present(&v.id)
                    || !present(&v.condition)
                    || !present(&v.evidence)
                    || !v.estimate.reviewed()
            })
            || approved
                .insert(&g.reference.original_sha256, (g, group))
                .is_some()
        {
            return Err(format!("invalid or duplicate grant for {}", g.source));
        }
        for v in &g.variants {
            if !variant_ids.insert(&v.id) {
                return Err(format!("duplicate grant variant ID: {}", v.id));
            }
        }
        if g.assets()
            .any(|a| EXPOSED_ARCHIVES.contains(&a.archive_sha256.as_str()))
        {
            exposed_groups.entry(group).or_default().archive = true;
        }
        if g.tuning_overlap != "clear" {
            let exposure = exposed_groups.entry(group).or_default();
            exposure.known |= g.tuning_overlap == "known";
            exposure.unknown |= g.tuning_overlap == "unknown";
        }
    }

    let controls = crate::synthetic::regression_pairs()?;
    let mut sources = HashSet::new();
    let mut references = HashSet::new();
    let mut pairs = HashSet::new();
    let mut ids = HashSet::new();
    let mut groups = HashMap::new();
    let mut held = HashSet::new();
    let mut split_by_audio = HashMap::new();
    let mut staged_by_original = HashMap::new();
    let mut held_sources = 0;
    let mut held_pairs = 0;
    let mut held_conditions = HashSet::new();
    let mut held_materials = HashSet::new();
    let mut held_coverage = HashSet::new();
    let mut clear_development_sources = 0;
    let mut clear_development_pairs = 0;
    let mut documented_archive = DevelopmentCounts::default();
    let mut known_tuning_overlap = DevelopmentCounts::default();
    let mut unknown_tuning_overlap = DevelopmentCounts::default();
    let mut mono = false;
    let mut stereo = false;
    let mut coverage = HashSet::new();
    let mut conditions = HashSet::new();
    let mut identities = 0;
    let mut active_sources = 0;
    let mut active_groups = HashSet::new();
    let mut mappings = HashSet::new();
    for r in &plan.recordings {
        let &(g, group) = approved
            .get(&r.original_sha256)
            .ok_or_else(|| format!("no reviewed grant for {}", r.original_sha256))?;
        if !sources.insert(&g.source) || !references.insert(&r.reference_sha256) {
            return Err(format!(
                "duplicate source or reference: {}, declared references {:?}",
                g.source,
                plan.references()
            ));
        }
        if g.reference.staged_sha256 != r.reference_sha256 {
            return Err(format!("unreviewed reference bytes: {}", g.source));
        }
        if r.pairs.is_empty()
            || !matches!(r.split.as_str(), "development" | "holdout")
            || !matches!(
                r.material.as_str(),
                "speech" | "music" | "environment" | "effects" | "mixed"
            )
            || !matches!(r.density.as_str(), "quiet" | "dense")
            || !matches!(r.envelope.as_str(), "sustained" | "transient")
        {
            return Err(format!("incomplete recording: {}", g.source));
        }
        let exposure = exposed_groups.get(&group);
        if r.split == "holdout"
            && let Some(reasons) = exposure
        {
            let reason = if reasons.archive {
                "documented development archive"
            } else {
                "uncleared tuning overlap"
            };
            return Err(format!("{reason}: {}", g.source));
        }
        if mappings.insert(&g.mapping_sha256) {
            check_original(root, &g.mapping_sha256, "mapping")?;
        }
        let asymmetric = check_audio(root, &g.reference, g)?;
        let mut changed = 0;
        let mut recording_conditions = HashSet::new();
        for p in &r.pairs {
            if !ids.insert(&p.id) || !pairs.insert((&r.reference_sha256, &p.estimate_sha256)) {
                return Err(format!(
                    "invalid or duplicate pair: {}, declared ordered pairs {:?}",
                    p.id,
                    plan.ordered_pairs()
                ));
            }
            let v = g
                .variants
                .iter()
                .find(|v| v.id == p.id)
                .ok_or_else(|| format!("no supplied pair mapping: {}", p.id))?;
            let b = &v.estimate;
            if p.condition != v.condition
                || p.original_sha256 != b.original_sha256
                || p.estimate_sha256 != b.staged_sha256
            {
                return Err(format!("unreviewed provider pair: {}", p.id));
            }
            for (original, staged) in [
                (&r.original_sha256, &r.reference_sha256),
                (&p.original_sha256, &p.estimate_sha256),
            ] {
                if staged_by_original
                    .insert(original, staged)
                    .is_some_and(|prev| prev != staged)
                {
                    return Err(format!("inconsistent decoding of supplied bytes: {}", p.id));
                }
                if split_by_audio
                    .insert(staged, &r.split)
                    .is_some_and(|prev| prev != &r.split)
                {
                    return Err(format!(
                        "audio crosses splits: {}, declared changed estimates {:?}",
                        p.id,
                        plan.changed_estimates()
                    ));
                }
            }
            check_audio(root, b, g)?;
            if controls
                .get(&r.reference_sha256)
                .is_some_and(|estimates| estimates.contains(&p.estimate_sha256))
            {
                return Err(format!("synthetic-v1 pair in real inventory: {}", p.id));
            }
            if p.estimate_sha256 == r.reference_sha256 {
                identities += 1;
            } else {
                changed += 1;
                conditions.insert(p.condition.as_str());
                recording_conditions.insert(p.condition.as_str());
            }
        }
        if groups
            .insert(group, &r.split)
            .is_some_and(|prev| prev != &r.split)
        {
            return Err(format!("split leakage in group {}", g.group));
        }
        // An identity-only group cannot supply a source, a missing stratum or a holdout.
        if changed > 0 {
            active_sources += 1;
            let first_in_group = active_groups.insert(group);
            coverage.extend([r.material.as_str(), r.density.as_str(), r.envelope.as_str()]);
            mono |= g.channels == 1;
            stereo |= asymmetric;
            if r.split == "holdout" {
                held.insert(group);
                held_sources += 1;
                held_pairs += changed;
                held_conditions.extend(recording_conditions);
                held_materials.insert(r.material.as_str());
                held_coverage.extend([r.density.as_str(), r.envelope.as_str()]);
            } else if let Some(reasons) = exposure {
                if reasons.archive {
                    documented_archive.record(first_in_group, changed);
                }
                if reasons.known {
                    known_tuning_overlap.record(first_in_group, changed);
                }
                if reasons.unknown {
                    unknown_tuning_overlap.record(first_in_group, changed);
                }
            } else {
                clear_development_sources += 1;
                clear_development_pairs += changed;
            }
        }
    }
    let counts = Counts {
        sources: active_sources,
        active_groups: active_groups.len(),
        pairs: pairs.len() - identities,
        clear_development_sources,
        clear_development_pairs,
        documented_archive,
        known_tuning_overlap,
        unknown_tuning_overlap,
        held_groups: held.len(),
        held_sources,
        held_pairs,
        held_conditions: held_conditions.len(),
        held_materials: held_materials.len(),
        identities,
        conditions: conditions.len(),
        references: plan.references(),
        ordered_pairs: plan.ordered_pairs(),
        changed_estimates: plan.changed_estimates(),
    };
    let missing = shortfall(
        counts.sources,
        counts.pairs,
        counts.held_groups,
        counts.held_sources,
        counts.held_pairs,
        counts.held_conditions,
        counts.held_materials,
    );
    if missing != Shortfall::default() {
        return Err(format!(
            "insufficient inventory: {counts:?}, missing {missing:?}"
        ));
    }
    if !mono || !stereo {
        return Err("need both mono and asymmetric stereo references".into());
    }
    if counts.conditions < 2 {
        return Err("need multiple published conditions".into());
    }
    for key in [
        "speech",
        "music",
        "quiet",
        "dense",
        "sustained",
        "transient",
    ] {
        if !coverage.contains(key) {
            return Err(format!("missing coverage: {key}"));
        }
    }
    for key in ["quiet", "dense", "sustained", "transient"] {
        if !held_coverage.contains(key) {
            return Err(format!("missing holdout coverage: {key}"));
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
    let bundle: Bundle =
        serde_json::from_slice(allowlist).map_err(|e| format!("allowlist: {e}"))?;
    if !matches!(destination, "suite" | "wheel" | "sdist") || bundle.destination != destination {
        return Err("unapproved or mismatched private destination".into());
    }
    let mut files = HashMap::new();
    let mut kinds = HashSet::new();
    for f in &bundle.files {
        let allowed = matches!(
            f.kind.as_str(),
            "license" | "notice" | "code" | "docs" | "metadata"
        ) || (destination == "suite" && f.kind == "synthetic");
        if !allowed || !digest(&f.sha256) || files.insert(f.path.as_str(), &f.sha256).is_some() {
            return Err(format!("invalid or restricted entry: {}", f.path));
        }
        kinds.insert(f.kind.as_str());
    }
    if !kinds.contains("license") || !kinds.contains("notice") {
        return Err("missing license or notices".into());
    }
    // Strip a final separator or /. before inspecting the bundle root itself.
    let root = root.components().as_path();
    if !root.symlink_metadata().map_err(|e| e.to_string())?.is_dir() {
        return Err("expected a regular bundle directory".into());
    }
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        let mut empty = true;
        for entry in fs::read_dir(&dir).map_err(|e| e.to_string())? {
            empty = false;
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
            let hash = files
                .remove(name)
                .ok_or_else(|| format!("unlisted file: {name}"))?;
            read_pinned(&path, hash)?;
        }
        if empty && dir.as_path() != root {
            let name = dir.strip_prefix(root).map_err(|e| e.to_string())?;
            let name = name.to_str().ok_or("non-UTF-8 bundle path")?;
            return Err(format!("unlisted directory: {name}"));
        }
    }
    if !files.is_empty() {
        return Err(format!("{} listed files absent", files.len()));
    }
    Ok(bundle.files.len())
}
