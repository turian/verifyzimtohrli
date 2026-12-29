//! Reproducible synthetic input pairs. No candidate or reference scores enter this module.

use crate::hex::to_hex;
use crate::schema::Fixture;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

const BLOCK: usize = 564;
const INVENTORY: &str = include_str!("../fixtures/synthetic/v1.json");

#[derive(Debug, Clone)]
pub struct Pair {
    pub id: String,
    pub fixture: Fixture,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    id: String,
    shape: [usize; 2],
    reference_sha256: String,
    estimate_sha256: String,
}

fn inventory() -> Result<Vec<Record>, String> {
    const SHA256: &str = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee";
    if to_hex(Sha256::digest(INVENTORY.as_bytes())) != SHA256 {
        return Err("synthetic-v1 inventory digest mismatch".into());
    }
    serde_json::from_str(INVENTORY).map_err(|e| e.to_string())
}

/// Exclude complete diagnostic pairs from real-audio counts even if relabelled
/// or reversed. A single matching side alone does not identify a pair.
pub(crate) fn regression_pairs() -> Result<HashMap<String, HashSet<String>>, String> {
    let mut pairs = HashMap::<_, HashSet<_>>::new();
    for entry in inventory()? {
        let (a, b) = (entry.reference_sha256, entry.estimate_sha256);
        pairs.entry(a.clone()).or_default().insert(b.clone());
        pairs.entry(b).or_default().insert(a);
    }
    Ok(pairs)
}

/// Sample offsets at which we can end a chunk, excluding the one final flush.
pub fn cuts(samples: usize) -> impl Iterator<Item = usize> {
    [1, 7, 31, 32, 63, 557, 563, 564, 565, 901, 1127, 1129, 3967, 4097]
        .into_iter()
        .take_while(move |&end| end < samples)
}

// Round 2^14 sin(k pi / 128) once, then use integer interpolation. Platform
// libm differences cannot change the last bit of a generated fixture.
const QUARTER_WAVE: [u64; 65] = [
    0, 402, 804, 1205, 1606, 2006, 2404, 2801, 3196, 3590, 3981, 4370, 4756, 5139, 5520,
    5897, 6270, 6639, 7005, 7366, 7723, 8076, 8423, 8765, 9102, 9434, 9760, 10080, 10394,
    10702, 11003, 11297, 11585, 11866, 12140, 12406, 12665, 12916, 13160, 13395, 13623,
    13842, 14053, 14256, 14449, 14635, 14811, 14978, 15137, 15286, 15426, 15557, 15679,
    15791, 15893, 15986, 16069, 16143, 16207, 16261, 16305, 16340, 16364, 16379, 16384,
];

fn tone(n: usize, start_millihz: u64, slope_millihz: u64) -> Vec<f32> {
    const PERIOD: u64 = 48_000_000; // millihertz at 48 kHz
    const STEP: u64 = PERIOD / 256;
    let mut phase = 0u64;
    (0..n)
        .map(|i| {
            let t = phase % (PERIOD / 2);
            let pos = t.min(PERIOD / 2 - t);
            let index = (pos / STEP) as usize;
            let frac = pos % STEP;
            let a = QUARTER_WAVE[index];
            let b = QUARTER_WAVE[(index + 1).min(64)];
            let q = ((a * (STEP - frac) + b * frac + STEP / 2) / STEP) as i32;
            let signed = if phase < PERIOD / 2 { q } else { -q };
            phase = (phase + start_millihz + slope_millihz * i as u64) % PERIOD;
            signed as f32 / 32768.0
        })
        .collect()
}

fn noise(n: usize, mut x: u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x >> 16) as i32 - 32768) as f32 / 65536.0
        })
        .collect()
}

fn gain(x: &[f32], scale: f32) -> Vec<f32> {
    x.iter().map(|v| v * scale).collect()
}

fn impulse(n: usize, at: usize, amplitude: f32) -> Vec<f32> {
    let mut samples = vec![0.0; n];
    samples[at] = amplitude;
    samples
}

fn pair(family: &str, channels: usize, x: &[f32], y: &[f32]) -> Result<Pair, String> {
    let id = format!("{family}-{}", x.len() / channels);
    let fixture = Fixture::new(format!("synthetic-v1/{id}"), channels, x, y)?;
    Ok(Pair { id, fixture })
}

/// Emit pairs in frozen inventory order. Inputs are normalized, channel-major f32.
pub fn generate() -> Result<Vec<Pair>, String> {
    let mut cases = Vec::new();
    for n in [1, 31, 32, 33, 563, 564, 565, 1127, 1128, 1129] {
        let zero = vec![0.0; n];
        let alt: Vec<_> = (0..n).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }).collect();
        let mut flipped = alt.clone();
        flipped[n - 1] *= -1.0;
        cases.push(pair("first", 1, &impulse(n, 0, 0.75), &zero)?);
        cases.push(pair("final", 1, &zero, &impulse(n, n - 1, -0.75))?);
        cases.push(pair("alternating", 1, &alt, &flipped)?);
        cases.push(pair("dc", 1, &vec![1.0 / 262144.0; n], &vec![1.0 / 1048576.0; n])?);
    }
    for n in [1, 563, 564, 565] {
        let zero = vec![0.0; n];
        cases.push(pair("silence", 1, &zero, &zero)?);
    }
    for n in [7 * BLOCK, 8 * BLOCK, 9 * BLOCK - 1, 9 * BLOCK, 9 * BLOCK + 1] {
        let center = tone(n, 1_001_040, 0);
        let half = gain(&center, 0.5);
        let a = noise(n, 0x1a2b_3c4d);
        let b = noise(n, 0x8192_a3b4);
        cases.push(pair("center", 1, &center, &center)?);
        cases.push(pair("between", 1, &center, &tone(n, 1_022_535, 0))?);
        cases.push(pair("sweep", 1, &tone(n, 125_000, 2000), &tone(n, 125_000, 1980))?);
        cases.push(pair("noise", 1, &a, &b)?);
        cases.push(pair("gain", 1, &center, &half)?);
        cases.push(pair("louder", 1, &center, &gain(&center, 1.5))?);

        let mut delay = vec![0.0; n];
        delay[BLOCK..].copy_from_slice(&a[..n - BLOCK]);
        cases.push(pair("delay", 1, &a, &delay)?);
        let mut transient = impulse(n, BLOCK - 1, 0.75);
        let single = transient.clone();
        transient[BLOCK] = -0.75;
        cases.push(pair("split", 1, &transient, &single)?);
        let tiled: Vec<_> = (0..n).map(|i| a[i % BLOCK]).collect();
        let mut shifted = tiled.clone();
        shifted.rotate_right(3);
        cases.push(pair("repeat", 1, &tiled, &shifted)?);
        let stretched: Vec<_> = (0..n)
            .map(|i| {
                let lag = BLOCK.saturating_sub(i.abs_diff(3 * BLOCK)) / 4;
                a[i - lag]
            })
            .collect();
        cases.push(pair("stretch", 1, &a, &stretched)?);
        let mut gap = a.clone();
        gap[3 * BLOCK..4 * BLOCK].fill(0.0);
        cases.push(pair("drop", 1, &a, &gap)?);
        let mut truncated = center.clone();
        truncated[2 * BLOCK..].fill(0.0);
        cases.push(pair("tail", 1, &center, &truncated)?);

        let stereo = |left: &[f32], right: &[f32]| [left, right].concat();
        let base = stereo(&center, &a);
        let swapped = stereo(&a, &center);
        cases.push(pair("dual", 2, &stereo(&center, &center), &stereo(&half, &half))?);
        cases.push(pair("exchange", 2, &base, &swapped)?);
        cases.push(pair("channel-gain", 2, &base, &stereo(&half, &gain(&a, 0.25)))?);
        cases.push(pair("asymmetric", 2, &base, &stereo(&center, &b))?);
        cases.push(pair("permuted", 2, &swapped, &stereo(&b, &center))?);
    }
    Ok(cases)
}

/// Check both independently encoded input hashes and uniqueness before export.
pub fn validate(cases: &[Pair]) -> Result<(), String> {
    let pinned = inventory()?;
    if cases.len() != pinned.len() || cases.len() < 64 {
        return Err(format!("expected {} pairs, got {}", pinned.len(), cases.len()));
    }
    let mut seen = HashSet::new();
    for (case, expected) in cases.iter().zip(pinned) {
        let id = &case.id;
        let fixture = &case.fixture;
        fixture.validate().map_err(|e| format!("{id}: {e}"))?;
        let x = &fixture.reference;
        let y = &fixture.estimate;
        if !seen.insert((&x.sha256, &y.sha256)) {
            return Err(format!("{id}: duplicate waveform pair"));
        }
        if *id != expected.id || fixture.recipe != format!("synthetic-v1/{id}") {
            return Err(format!("expected {}, got {id} ({})", expected.id, fixture.recipe));
        }
        for (role, array, hash) in [
            ("reference", x, expected.reference_sha256),
            ("estimate", y, expected.estimate_sha256),
        ] {
            if array.shape != expected.shape || array.sha256 != hash {
                return Err(format!("{id}: {role} shape or SHA-256 mismatch"));
            }
        }
    }
    Ok(())
}
