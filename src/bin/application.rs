//! Offline recount of one staged worker call. See docs/application.md.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Number, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, env, fs, io::Write, path::Path, process::ExitCode};
use verifyzimtohrli::holdout::read_pinned;
use verifyzimtohrli::json::parse_unique_str;
use verifyzimtohrli::odaq::valid_distance;
use verifyzimtohrli::releases::{PINNED_RELEASES, PinnedRelease, RECOUNT_RELEASE, pinned_release};

const CHALLENGE: &str = "zimtohrli_challenge_era";
const GOOGLE: &str = "zimtohrli_google_latest";
// The provenance record of the pinned Google revision.
const SOURCE: &str = include_str!("../../provenance/source.json");
type Check<T> = Result<T, &'static str>;

// The Torch block is labelled with the recount's pinned torchzimtohrli release
// and the pinned Google revision. It never reads this crate's own version. The
// v0.9.1 adapter builds the same label in integrations/audio_factors/score_pairs.py
// lines 25-27 at e999da870998b0576674b627dc90584c67b4eaef.
fn candidate(source: &str, release: PinnedRelease) -> Check<String> {
    let release = pinned_release(release, &PINNED_RELEASES)?;
    let bad = "pinned candidate label";
    let source = parse_unique_str(source).map_err(|_| bad)?;
    let revision = source.pointer("/google/revision").and_then(Value::as_str).ok_or(bad)?;
    let commit = |b: u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
    if revision.len() != 40 || !revision.bytes().all(commit) {
        return Err(bad);
    }
    Ok(format!("torchzimtohrli_{}_{revision}", release.version.replace('.', "_")))
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    pair_key: String,
    item_key: Option<String>,
    role: Option<String>,
    reference_path: String,
    reference_sha256: String,
    output_path: String,
    output_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
    pair_key: String,
    metric_name: String,
    outputs: Outputs,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Outputs {
    channel_distances: Vec<Measurement>,
    // Each raw side's level, beside the distances since audio-factors #7795
    // (metric_environments/zimtohrli/unit_range.py lines 24-29 at c51dd342).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_peak_absolute: Option<Measurement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_samples_outside_unit_range: Option<Measurement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    estimate_peak_absolute: Option<Measurement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    estimate_samples_outside_unit_range: Option<Measurement>,
}

// One raw side's largest magnitude over every channel and sample, and its
// count of samples with magnitude above 1, recomputed from the staged bytes.
#[derive(Clone, Copy)]
struct Level {
    peak: f32,
    outside: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    value: Option<Number>,
    status: String,
    reason: Option<String>,
}

fn lines<T: DeserializeOwned + Serialize>(bytes: &[u8], bad: &'static str) -> Check<Vec<T>> {
    std::str::from_utf8(bytes)
        .map_err(|_| bad)?
        .lines()
        .map(|line| {
            // Typed parsing rejects duplicate keys. Require named fields even
            // for nulls, which serde could otherwise read as absent options.
            let row: T = serde_json::from_str(line).map_err(|_| bad)?;
            if serde_json::from_str::<Value>(line).map_err(|_| bad)?
                != serde_json::to_value(&row).map_err(|_| bad)?
            {
                return Err(bad);
            }
            Ok(row)
        })
        .collect()
}

// The application's SciPy float32 writer emits RIFF with fmt, fact and
// data in this order. Check that specific encoding on the hashed snapshot.
fn staged(path: &str, pin: &str) -> Check<(usize, usize, Level)> {
    let wav = read_pinned(Path::new(path), pin).map_err(|_| "staged WAV identity")?;
    let bad = "unsupported staged WAV";
    if wav.len() <= 58 {
        return Err(bad);
    }
    let u16_at = |i: usize| u16::from_le_bytes([wav[i], wav[i + 1]]) as usize;
    let u32_at = |i: usize| u32::from_le_bytes([wav[i], wav[i + 1], wav[i + 2], wav[i + 3]]) as usize;
    let channels = u16_at(22);
    let frames = u32_at(46);
    let data = &wav[58..];
    if &wav[..4] != b"RIFF"
        || u32_at(4) != wav.len() - 8
        || &wav[8..16] != b"WAVEfmt "
        || u32_at(16) != 18
        || u16_at(20) != 3
        || !matches!(channels, 1 | 2)
        || u32_at(24) != 48_000
        || u32_at(28) != 48_000 * channels * 4
        || u16_at(32) != channels * 4
        || u16_at(34) != 32
        || u16_at(36) != 0
        || &wav[38..42] != b"fact"
        || u32_at(42) != 4
        || &wav[50..54] != b"data"
        || u32_at(54) != data.len()
        || !data.len().is_multiple_of(4 * channels)
        || frames != data.len() / (4 * channels)
    {
        return Err(bad);
    }
    let mut level = Level { peak: 0.0, outside: 0 };
    for word in data.chunks_exact(4) {
        let x = f32::from_le_bytes(word.try_into().unwrap());
        if !x.is_finite() {
            return Err(bad);
        }
        level.peak = level.peak.max(x.abs());
        level.outside += usize::from(x.abs() > 1.0);
    }
    Ok((channels, frames, level))
}

// A side outside [-1, 1] is clipped and scored, never ineligible (audio-factors
// #7795, unit_range.py lines 42-54 at c51dd342). So every channel is scored.
fn channels(row: &Row, key: &str, metric: &str, count: usize) -> Check<Vec<f64>> {
    if row.pair_key != key || row.metric_name != metric {
        return Err("worker key, order or profile");
    }
    let values = &row.outputs.channel_distances;
    if values.len() != count {
        return Err("worker channel count");
    }
    let mut scores = Vec::new();
    for channel in values {
        if channel.status != "scored" || channel.reason.is_some() {
            return Err("missing worker measurement");
        }
        scores.push(
            channel
                .value
                .as_ref()
                .and_then(Number::as_f64)
                // All three profiles report binary32. Only pinned Google
                // is held to the spacing of its similarity complement.
                .filter(|&d| valid_distance(d, metric == GOOGLE))
                .ok_or("invalid worker distance")?,
        );
    }
    Ok(scores)
}

// Check the worker's four level outputs against our own recount of the same
// bytes, bit for bit. Both native builds must report them. A worker that
// reports none, such as the 0.9.1 adapter, passes only when `required` is off.
fn levels(row: &Row, sides: [Level; 2], required: bool) -> Check<()> {
    let outputs = &row.outputs;
    let given = [
        &outputs.reference_peak_absolute,
        &outputs.reference_samples_outside_unit_range,
        &outputs.estimate_peak_absolute,
        &outputs.estimate_samples_outside_unit_range,
    ];
    if !required && given.iter().all(|level| level.is_none()) {
        return Ok(());
    }
    let [reference, estimate] = sides;
    let expected = [
        f64::from(reference.peak),
        reference.outside as f64,
        f64::from(estimate.peak),
        estimate.outside as f64,
    ];
    for (level, value) in given.into_iter().zip(expected) {
        let level = level.as_ref().ok_or("worker level")?;
        let reported = level.value.as_ref().and_then(Number::as_f64);
        if level.status != "scored"
            || level.reason.is_some()
            || reported.map(f64::to_bits) != Some(value.to_bits())
        {
            return Err("worker level");
        }
    }
    Ok(())
}

#[derive(Default, Serialize)]
struct Differences {
    different: usize,
    max_abs: f64,
}

impl Differences {
    fn add(&mut self, a: f64, b: f64) -> Check<()> {
        let error = (a - b).abs();
        if !error.is_finite() {
            return Err("nonfinite comparison");
        }
        self.different += usize::from(a.to_bits() != b.to_bits());
        self.max_abs = self.max_abs.max(error);
        Ok(())
    }
}

#[derive(Default, Serialize)]
struct Comparison {
    channel_distances: Differences,
    distance: Differences,
    channel_rms: Differences,
    #[serde(skip)]
    first_unequal: Option<Value>,
}

impl Comparison {
    fn add(&mut self, pair_index: usize, native: &[f64], candidate: &[f64]) -> Check<()> {
        for (channel, (&a, &b)) in native.iter().zip(candidate).enumerate() {
            if self.first_unequal.is_none() && a.to_bits() != b.to_bits() {
                self.first_unequal = Some(json!({
                    "pair_index":pair_index, "channel":channel, "native":a, "torch":b
                }));
            }
            self.channel_distances.add(a, b)?;
        }
        let n = native.len() as f64;
        let mean = |x: &[f64]| x.iter().sum::<f64>() / n;
        let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / n).sqrt();
        self.distance.add(mean(native), mean(candidate))?;
        self.channel_rms.add(rms(native), rms(candidate))
    }
}

fn run() -> Check<Value> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [pin, native_pairs, native_scores, torch_pairs, torch_scores, private @ ..] = args.as_slice()
    else {
        return Err(
            "usage: application PAIRS_SHA256 NATIVE_PAIRS NATIVE_SCORES TORCH_PAIRS TORCH_SCORES [PRIVATE_SUMMARY]",
        );
    };
    if private.len() > 1 {
        return Err("unexpected arguments");
    }
    let label = candidate(SOURCE, RECOUNT_RELEASE)?;
    let bad = "staged manifest identity";
    let pin = pin.to_str().ok_or(bad)?;
    let frozen = read_pinned(Path::new(native_pairs), pin).map_err(|_| bad)?;
    read_pinned(Path::new(torch_pairs), pin).map_err(|_| bad)?;
    let pairs: Vec<Pair> = lines(&frozen, "invalid manifest JSONL")?;
    let scores = |path: &std::ffi::OsStr| -> Check<(Vec<Row>, String)> {
        let bytes = fs::read(path).map_err(|_| "unreadable scores")?;
        let rows = lines::<Row>(&bytes, "invalid score JSONL")?;
        Ok((rows, format!("{:x}", Sha256::digest(&bytes))))
    };
    let (native, native_hash) = scores(native_scores)?;
    let (torch, torch_hash) = scores(torch_scores)?;
    let n = pairs.len();
    if n == 0 || native.len() != 2 * n || torch.len() != n {
        return Err("worker pair coverage");
    }
    let mut seen = HashSet::new();
    let (mut challenge, mut google) = (Comparison::default(), Comparison::default());
    let (mut clipped, mut total) = (0usize, 0usize);
    for (i, pair) in pairs.iter().enumerate() {
        let key = &pair.pair_key;
        if key.is_empty()
            || !seen.insert(key)
            || pair.item_key.as_deref() == Some("")
            || pair.role.as_deref() == Some("")
        {
            return Err("invalid or duplicate staged pair");
        }
        let (c, t, reference) = staged(&pair.reference_path, &pair.reference_sha256)?;
        let (d, u, estimate) = staged(&pair.output_path, &pair.output_sha256)?;
        if (c, t) != (d, u) {
            return Err("staged shape mismatch");
        }
        // The native worker concatenates two complete ordered profile blocks.
        let a = channels(&native[i], key, CHALLENGE, c)?;
        let b = channels(&native[n + i], key, GOOGLE, c)?;
        let candidate = channels(&torch[i], key, &label, c)?;
        levels(&native[i], [reference, estimate], true)?;
        levels(&native[n + i], [reference, estimate], true)?;
        levels(&torch[i], [reference, estimate], false)?;
        clipped += usize::from(reference.outside + estimate.outside > 0);
        total += c;
        challenge.add(i, &a, &candidate)?;
        google.add(i, &b, &candidate)?;
    }
    let summary = json!({
        "candidate":label, "pairs":n, "scored_pairs":n,
        "clipped_pairs":clipped, "scored_channels":total,
        (CHALLENGE):challenge, (GOOGLE):google, "qualification":"UNMEASURED",
    });
    if let [path] = private {
        let receipt = json!({
            "summary":summary, "manifest_sha256":pin,
            "native_scores_sha256":native_hash, "torch_scores_sha256":torch_hash,
            "first_unequal":{(CHALLENGE):challenge.first_unequal, (GOOGLE):google.first_unequal}
        });
        let mut options = fs::File::options();
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options
            .write(true)
            .create_new(true)
            .open(path)
            .and_then(|mut file| writeln!(file, "{receipt}"))
            .map_err(|_| "cannot write private summary")?;
    }
    Ok(summary)
}

fn main() -> ExitCode {
    match run() {
        Ok(summary) => {
            println!("{summary}");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("BLOCKED {reason}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected from the published v0.9.1 adapter (e999da87), lines 25-27:
    // GOOGLE_PIN = "bca3c9cd…", CANDIDATE = "0.9.1",
    // METRIC = f"torchzimtohrli_{CANDIDATE.replace('.', '_')}_{GOOGLE_PIN}".
    const PUBLISHED: &str = "torchzimtohrli_0_9_1_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";

    #[test]
    fn a_crate_version_bump_leaves_the_label_unchanged() {
        // The label reads no crate version, so a verifier release (0.9.2 in
        // turian/verifyzimtohrli#359) keeps accepting the pinned 0.9.1 worker.
        let crate_version = concat!("CARGO_PKG", "_VERSION");
        assert!(!include_str!("application.rs").contains(crate_version));
        assert!(!include_str!("../releases.rs").contains(crate_version));
        assert_eq!(candidate(SOURCE, RECOUNT_RELEASE).unwrap(), PUBLISHED);
    }

    #[test]
    fn refuses_a_release_that_is_not_pinned() {
        let unpinned = PinnedRelease { version: "0.9.2", ..RECOUNT_RELEASE };
        assert_eq!(
            candidate(SOURCE, unpinned),
            Err("recount release is not a pinned release")
        );
    }

    #[test]
    fn refuses_a_malformed_google_pin() {
        let revision = "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
        let source = |revision: &str| format!(r#"{{"google":{{"revision":"{revision}"}}}}"#);
        assert_eq!(candidate(&source(revision), RECOUNT_RELEASE).unwrap(), PUBLISHED);
        let repeated = format!(r#"{{"google":{{"revision":"{revision}","revision":"{revision}"}}}}"#);
        for source in [
            source(revision.to_uppercase().as_str()),
            source(&revision[1..]),
            source(format!("{revision}0").as_str()),
            source(revision.replacen('a', "g", 1).as_str()),
            repeated,
            r#"{"google":{}}"#.to_owned(),
        ] {
            assert_eq!(candidate(&source, RECOUNT_RELEASE), Err("pinned candidate label"));
        }
    }
}
