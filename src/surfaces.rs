//! Which upstream Zimtohrli interface produced a score?
//!
//! The record holds what six interfaces returned on common synthetic pairs. We check it
//! against relations that we derive here: 16-bit rounding, the two channel folds, C's six
//! printed digits and the exchange of permuted channels. Then we list, for every two
//! interfaces, the fixtures whose results tell them apart.

use crate::hex::to_hex;
use crate::schema::lower_hex;
use crate::synthetic::{self, Pair};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::LazyLock;

pub const SCHEMA: &str = "surface-matrix-v1";
const PINS: &str = include_str!("../adapters/reference/pins.json");
/// Nine 564-sample frames less one sample. The published source of the 0.2.1.post1 wheel
/// then uses a stride of 563, and the clip still holds its eight-frame window.
pub const SAMPLES: usize = 5_075;
/// Pairs of the synthetic-v1 inventory.
pub const PAIRS: [&str; 8] =
    ["center", "between", "noise", "gain", "louder", "dual", "asymmetric", "permuted"];
/// The pair whose clips go through one `ChunkedAnalyzer`.
pub const ONE_ANALYZER: &str = "center";
/// One reference with two estimates, in both orders.
pub const SHARED: [[&str; 2]; 2] = [["gain", "louder"], ["louder", "gain"]];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    Library,
    ChunkedAnalyzer,
    CompareCc,
    CompareGo,
    Pyohrli,
    Wheel,
}

pub const SURFACES: [Surface; 6] = [
    Surface::Library,
    Surface::ChunkedAnalyzer,
    Surface::CompareCc,
    Surface::CompareGo,
    Surface::Pyohrli,
    Surface::Wheel,
];

/// Raw distances of one mono channel. Words are binary32 bits; commands keep their text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Channel {
    pub pair: String,
    pub channel: usize,
    /// `Analyze` on both clips, then `Distance`.
    pub library: String,
    /// `Distance` again on the same two spectrograms.
    pub library_repeated: String,
    /// `library` on samples that we rounded to 16 bits ourselves.
    pub library_pcm16: String,
    pub chunked_analyzer: String,
    /// Both clips through one `ChunkedAnalyzer`, flushed after each.
    pub chunked_analyzer_reused: String,
    pub compare_cc: String,
    pub compare_go: String,
    pub pyohrli: String,
    /// The same pair scored a second time by the same `Pyohrli` object.
    pub pyohrli_repeated: String,
    pub wheel: String,
}

/// What each command prints for a pair without `--per_channel`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Folded {
    pub pair: String,
    pub compare_cc: String,
    pub compare_go: String,
}

/// Two estimates in one `compare.cc` run, and the library with one reference spectrogram.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shared {
    pub estimates: [String; 2],
    pub library: [String; 2],
    pub compare_cc: [String; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub schema: String,
    pub pins_sha256: String,
    pub samples: usize,
    pub channels: Vec<Channel>,
    pub folded: Vec<Folded>,
    pub shared_reference: Vec<Shared>,
    /// `center` with neither `--output_zimtohrli_distance` nor `--per_channel`.
    pub default_output: Folded,
}

pub fn pins_sha256() -> String {
    to_hex(Sha256::digest(PINS))
}

/// The pair's channels as (reference, estimate).
pub fn waveforms(pair: &str) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
    let id = format!("{pair}-{SAMPLES}");
    static CASES: LazyLock<Result<Vec<Pair>, String>> = LazyLock::new(|| {
        let cases = synthetic::generate()?;
        synthetic::validate(&cases)?;
        Ok(cases)
    });
    let cases = CASES.as_ref().map_err(Clone::clone)?;
    let case = cases.iter().find(|c| c.id == id).ok_or(format!("no pair {id}"))?;
    let split = |array: &crate::schema::Array| -> Result<Vec<Vec<f32>>, String> {
        let samples: Vec<f32> = array.values()?.into_iter().map(|x| x as f32).collect();
        Ok(samples.chunks(SAMPLES).map(<[f32]>::to_vec).collect())
    };
    Ok(split(&case.fixture.reference)?.into_iter().zip(split(&case.fixture.estimate)?).collect())
}

/// Round to 16-bit PCM, ties to even, and scale back.
pub fn pcm16(samples: &[f32]) -> Vec<f32> {
    let round = |x: &f32| (x * 32768.0).round_ties_even().clamp(-32768.0, 32767.0) / 32768.0;
    samples.iter().map(round).collect()
}

/// C's `%g`, which `std::cout` uses for a float: six significant digits.
pub fn six_digits(x: f32) -> String {
    let text = format!("{x:.5e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: &str| match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_owned(),
        false => s.to_owned(),
    };
    if (-4..6).contains(&exponent) {
        trim(&format!("{:.*}", (5 - exponent) as usize, f64::from(x)))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.abs())
    }
}

pub fn word(x: f32) -> String {
    format!("{:08x}", x.to_bits())
}

fn value(word: &str) -> Result<f32, String> {
    let bits = u32::from_str_radix(word, 16).map_err(|e| format!("{word:?}: {e}"))?;
    let x = f32::from_bits(bits);
    let valid = lower_hex(word, 8) && x.is_finite() && (0.0..=1.0).contains(&x);
    if valid { Ok(x) } else { Err(format!("{word:?} is not a distance")) }
}

/// The Go command prints a binary64 value that equals the library's binary32 distance.
pub fn go_word(text: &str) -> Result<String, String> {
    let x: f64 = text.parse().map_err(|e| format!("{text:?}: {e}"))?;
    if f64::from(x as f32) == x { Ok(word(x as f32)) } else { Err(format!("{text} is not a binary32 value")) }
}

fn ensure(holds: bool, message: impl FnOnce() -> String) -> Result<(), String> {
    if holds { Ok(()) } else { Err(message()) }
}

/// Check every relation that we predict without running the interfaces.
pub fn check(record: &Record) -> Result<(), String> {
    ensure(record.schema == SCHEMA && record.samples == SAMPLES, || "schema or length".into())?;
    ensure(record.pins_sha256 == pins_sha256(), || "the record is for other pins".into())?;
    let mut expected = Vec::new();
    for pair in PAIRS {
        for (channel, clips) in waveforms(pair)?.into_iter().enumerate() {
            expected.push((pair, channel, clips));
        }
    }
    ensure(record.channels.len() == expected.len(), || "channel count".into())?;
    let mut by_pair: BTreeMap<&str, Vec<&Channel>> = BTreeMap::new();
    for (row, (pair, channel, (a, b))) in record.channels.iter().zip(&expected) {
        ensure(row.pair == *pair && row.channel == *channel, || format!("expected {pair}.{channel}"))?;
        let at = |what: &str| format!("{pair}.{channel}: {what}");
        let library = value(&row.library)?;
        for word in [
            &row.library_repeated, &row.library_pcm16, &row.chunked_analyzer,
            &row.chunked_analyzer_reused, &row.pyohrli_repeated, &row.wheel,
        ] {
            value(word)?;
        }
        ensure(row.pyohrli == row.library, || at("the binding differs from the library"))?;
        ensure(row.pyohrli_repeated == row.pyohrli, || at("the binding kept state"))?;
        ensure(row.chunked_analyzer == row.library, || at("streaming differs from batch"))?;
        ensure(row.compare_cc == six_digits(library), || at("compare.cc differs from the library"))?;
        let go = go_word(&row.compare_go).map_err(|e| at(&e))?;
        ensure(go == row.library_pcm16, || at("compare.go differs from 16-bit input"))?;
        // Clips already on the 16-bit grid must survive the Go command's decoder.
        if pcm16(a) == *a && pcm16(b) == *b {
            ensure(row.library_pcm16 == row.library, || at("a 16-bit clip changed"))?;
        }
        if a == b {
            for word in [&row.library, &row.library_repeated, &row.wheel] {
                ensure(value(word)? == 0.0, || at("identical clips differ"))?;
            }
        }
        by_pair.entry(pair).or_default().push(row);
    }

    ensure(record.folded.iter().map(|f| f.pair.as_str()).eq(PAIRS), || "folded pairs".into())?;
    for row in &record.folded {
        let channels = &by_pair[row.pair.as_str()];
        // compare.cc folds in binary32, the Go command in binary64.
        let (mut narrow, mut wide) = (0.0f32, 0.0f64);
        for channel in channels {
            let x = value(&channel.library)?;
            narrow += x * x;
            let y = f64::from(value(&channel.library_pcm16)?);
            wide += y * y;
        }
        let narrow = six_digits((narrow / channels.len() as f32).sqrt());
        let wide = (wide / channels.len() as f64).sqrt();
        ensure(row.compare_cc == narrow, || format!("{}: compare.cc fold, expected {narrow}", row.pair))?;
        ensure(row.compare_go.parse() == Ok(wide), || format!("{}: compare.go fold, expected {wide}", row.pair))?;
    }

    // Permuting the channels of both sides exchanges the distances and keeps the fold.
    let (plain, permuted) = (&by_pair["asymmetric"], &by_pair["permuted"]);
    for (x, y) in [(plain[0], permuted[1]), (plain[1], permuted[0])] {
        ensure(
            (&x.library, &x.library_pcm16, &x.wheel) == (&y.library, &y.library_pcm16, &y.wheel),
            || "permuted channels did not exchange their distances".into(),
        )?;
    }
    // Both channels of `dual` hold the clips of `gain`.
    for channel in &by_pair["dual"] {
        ensure(
            (&channel.library, &channel.wheel) == (&by_pair["gain"][0].library, &by_pair["gain"][0].wheel),
            || "dual differs from gain".into(),
        )?;
    }

    ensure(record.shared_reference.len() == SHARED.len(), || "shared reference rows".into())?;
    for (row, order) in record.shared_reference.iter().zip(SHARED) {
        ensure(row.estimates == order, || "shared reference order".into())?;
        for (library, printed) in row.library.iter().zip(&row.compare_cc) {
            ensure(*printed == six_digits(value(library)?), || format!("{order:?}: compare.cc and the library disagree"))?;
        }
        // The first estimate meets an untouched reference, the second a rescaled one.
        ensure(row.library[0] == by_pair[order[0]][0].library, || format!("{order:?}: first estimate"))?;
    }

    let default = &record.default_output;
    let score = default.compare_go.parse::<f64>().map_err(|e| e.to_string())? as f32;
    ensure(
        default.pair == "center" && default.compare_cc == six_digits(score) && (1.0..=5.0).contains(&score),
        || "the commands do not print one opinion score by default".into(),
    )?;
    let table = separations(record)?;
    match table.iter().find(|(_, fixtures)| fixtures.is_empty()) {
        Some((pair, _)) => Err(format!("no fixture separates {pair:?}")),
        None => Ok(()),
    }
}

/// For every two interfaces, the fixtures on which they returned different scores.
/// We round to six digits before comparing with `compare.cc`, which prints no more.
pub fn separations(record: &Record) -> Result<BTreeMap<(Surface, Surface), Vec<String>>, String> {
    use Surface::*;
    let mut fixtures: Vec<(String, BTreeMap<Surface, String>)> = Vec::new();
    for row in &record.channels {
        let single = BTreeMap::from([
            (Library, row.library.clone()),
            (ChunkedAnalyzer, row.chunked_analyzer.clone()),
            (CompareCc, row.compare_cc.clone()),
            (CompareGo, go_word(&row.compare_go)?),
            (Pyohrli, row.pyohrli.clone()),
            (Wheel, row.wheel.clone()),
        ]);
        let name = format!("{}.{}", row.pair, row.channel);
        if row.pair == "gain" {
            // Only the library exposes spectrograms that a caller can score twice.
            let twice = [(Library, row.library_repeated.clone()), (Pyohrli, row.pyohrli_repeated.clone())];
            fixtures.push(("gain scored twice".into(), twice.into()));
        }
        if row.pair == ONE_ANALYZER {
            // No other interface carries filter state from one clip to the next.
            let mut reused = single.clone();
            reused.insert(ChunkedAnalyzer, row.chunked_analyzer_reused.clone());
            fixtures.push((format!("{ONE_ANALYZER} through one analyzer"), reused));
        }
        for shared in record.shared_reference.iter().filter(|s| s.estimates[1] == row.pair) {
            let mut second = single.clone();
            second.insert(CompareCc, shared.compare_cc[1].clone());
            // We scored the wheel once for each pair, so we have no second estimate from it.
            second.remove(&Wheel);
            // Library callers can keep one reference spectrogram. The binding cannot.
            let kept = [(Library, shared.library[1].clone()), (Pyohrli, row.pyohrli_repeated.clone())];
            fixtures.push((format!("{} after {} on one reference", row.pair, shared.estimates[0]), kept.into()));
            fixtures.push((format!("{} after {}", row.pair, shared.estimates[0]), second));
        }
        fixtures.push((name, single));
    }
    let mut table = BTreeMap::new();
    for (i, &x) in SURFACES.iter().enumerate() {
        for &y in &SURFACES[i + 1..] {
            let mut names = Vec::new();
            for (name, seen) in &fixtures {
                let (Some(a), Some(b)) = (seen.get(&x), seen.get(&y)) else { continue };
                let printed = |surface, text: &String| match surface {
                    CompareCc => Ok(text.clone()),
                    _ => value(text).map(six_digits),
                };
                let differ = if x == CompareCc || y == CompareCc {
                    printed(x, a)? != printed(y, b)?
                } else {
                    a != b
                };
                if differ {
                    names.push(name.clone());
                }
            }
            table.insert((x, y), names);
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_distance_has_one_spelling() {
        assert_eq!(value(&word(0.8)), Ok(0.8));
        // Rust parses each of these planted words as a distance.
        for planted in ["3F4CCCCD", "+3000000"] {
            assert!(u32::from_str_radix(planted, 16).is_ok() && value(planted).is_err(), "{planted}");
        }
    }
}
