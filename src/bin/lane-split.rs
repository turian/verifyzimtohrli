//! A lane scored in a batch must equal the same lane scored alone, at every CPU thread count.
//!
//! PyTorch splits a large contiguous power over threads and computes the leftovers of
//! each share with another routine, so NSIM intensity could differ in the last bit
//! between a batch and a single pair.
//! <https://github.com/turian/verifyzimtohrli/issues/188>. We compare exact bits of
//! each lane on an installed wheel, then raise the whole batch at once again in that
//! wheel and require the check to fail. The mistake shows where the two power routines
//! round differently, which we require on x86-64. CI pins PyTorch's AVX2 kernels. Reference probe: not applicable,
//! because Google's Zimtohrli scores one pair at a time.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::path::Path;
use verifyzimtohrli::json::parse_record;

#[path = "../../verification/wheel_edit.rs"]
mod wheel_edit;
#[path = "../../verification/wheel_replay.rs"]
mod wheel_replay;
use wheel_replay::{Replay, version};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const OBSERVER_PIN: &str = "b6de68e3fd7451fca7e4a1bff246a3395dd3dcc17a579ab75405d1336fb92010";
const FAULT: (&str, &str, &str) = (
    "torchzimtohrli/_nsim.py",
    "values.is_cuda or values.numel() <= _POW_BLOCK",
    "True",
);
/// PyTorch splits a power once it has more than 32,768 elements. These 356,224
/// split into one to eleven shares.
const LANES: usize = 253;
const STEPS: usize = 11;
const BINS: usize = 128;
const THREADS: [usize; 6] = [1, 3, 5, 7, 9, 11];
/// Public waveforms, long enough that their batch splits too.
const WAVE_LANES: usize = 4;
const SAMPLES: usize = 48_000;

#[derive(Serialize)]
struct Features {
    lanes: usize,
    steps: usize,
    bins: usize,
    reference_bits: Vec<u32>,
    estimate_bits: Vec<u32>,
    paths: Vec<[usize; 2]>,
}

#[derive(Serialize)]
struct Waves {
    reference_bits: Vec<Vec<u32>>,
    estimate_bits: Vec<Vec<u32>>,
}

#[derive(Serialize)]
struct Recipe {
    threads: [usize; 6],
    features: Features,
    waves: Waves,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Lane {
    intensity: String,
    structure: String,
    similarity: String,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    threads: usize,
    nsim_batch: Vec<Lane>,
    nsim_alone: Vec<Lane>,
    score_batch: Vec<String>,
    score_alone: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    input_sha256: String,
    torch: String,
    cpu: String,
    runs: Vec<Run>,
}

/// One value that is not what its lane gets alone on one thread.
#[derive(Debug, PartialEq)]
struct Difference {
    threads: usize,
    lane: usize,
    batched: bool,
    value: &'static str,
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// SplitMix64, so the inputs are the same on every machine. Uniform on [0, 1).
fn uniform(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 40) as f32 / 16_777_216.0
}

fn recipe() -> Recipe {
    let mut state = 188;
    let mut reference_bits = Vec::new();
    let mut estimate_bits = Vec::new();
    for lane in 0..LANES {
        // Varied levels and correlations keep both powers away from 1 and from the
        // structure floor, where the two routines agree.
        let level = (lane % 23 + 1) as f32 / 24.0;
        let mix = lane as f32 / (LANES - 1) as f32;
        for _ in 0..STEPS * BINS {
            let reference = 200.0 * uniform(&mut state);
            reference_bits.push(reference.to_bits());
            let other = 200.0 * uniform(&mut state);
            let estimate = level * (mix * reference + (1.0 - mix) * other);
            estimate_bits.push(estimate.to_bits());
        }
    }
    let mut waves = Waves {
        reference_bits: Vec::new(),
        estimate_bits: Vec::new(),
    };
    for lane in 0..WAVE_LANES {
        let noise = (lane + 1) as f32 / 16.0;
        let (reference, estimate): (Vec<_>, Vec<_>) = (0..SAMPLES)
            .map(|_| {
                let x = uniform(&mut state) - 0.5;
                let y = x + noise * (uniform(&mut state) - 0.5);
                (x.to_bits(), y.to_bits())
            })
            .unzip();
        waves.reference_bits.push(reference);
        waves.estimate_bits.push(estimate);
    }
    Recipe {
        threads: THREADS,
        features: Features {
            lanes: LANES,
            steps: STEPS,
            bins: BINS,
            reference_bits,
            estimate_bits,
            paths: (0..STEPS).map(|i| [i, i]).collect(),
        },
        waves,
    }
}

/// Compare every value with the one its lane gets alone on the first thread count.
fn differences(runs: &[Run]) -> Result<Vec<Difference>> {
    if runs.iter().map(|run| run.threads).ne(THREADS) {
        return Err("unexpected thread counts".into());
    }
    for run in runs {
        if run.nsim_batch.len() != LANES
            || run.nsim_alone.len() != LANES
            || run.score_batch.len() != WAVE_LANES
            || run.score_alone.len() != WAVE_LANES
        {
            return Err("unexpected lane inventory".into());
        }
        let nsim = run.nsim_batch.iter().chain(&run.nsim_alone);
        let nsim = nsim.flat_map(|l| [&l.intensity, &l.structure, &l.similarity]);
        if nsim
            .chain(&run.score_batch)
            .chain(&run.score_alone)
            .any(|d| d.len() != 64 || !d.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err("malformed digest".into());
        }
    }
    // An observer that returned one lane for all would compare equal.
    let alone = &runs[0];
    let mut intensities: Vec<_> = alone.nsim_alone.iter().map(|l| &l.intensity).collect();
    intensities.sort();
    intensities.dedup();
    let mut scores: Vec<_> = alone.score_alone.iter().collect();
    scores.sort();
    scores.dedup();
    if intensities.len() != LANES || scores.len() != WAVE_LANES {
        return Err("lanes are not distinct".into());
    }
    let mut found = Vec::new();
    for run in runs {
        let mut check = |lane, batched, value, seen: &String, expected: &String| {
            if seen != expected {
                found.push(Difference {
                    threads: run.threads,
                    lane,
                    batched,
                    value,
                });
            }
        };
        for (batched, nsim, scores) in [
            (true, &run.nsim_batch, &run.score_batch),
            (false, &run.nsim_alone, &run.score_alone),
        ] {
            for (lane, (seen, one)) in nsim.iter().zip(&alone.nsim_alone).enumerate() {
                check(lane, batched, "intensity", &seen.intensity, &one.intensity);
                check(lane, batched, "structure", &seen.structure, &one.structure);
                check(
                    lane,
                    batched,
                    "similarity",
                    &seen.similarity,
                    &one.similarity,
                );
            }
            for (lane, (seen, one)) in scores.iter().zip(&alone.score_alone).enumerate() {
                check(lane, batched, "score", seen, one);
            }
        }
    }
    Ok(found)
}

/// The whole-batch power may only change NSIM values of batched lanes.
fn is_the_planted_mistake(found: &[Difference]) -> bool {
    found.iter().all(|d| d.batched && d.value != "score")
        && found.iter().any(|d| d.value != "similarity")
}

fn observe(replay: &Replay, raw: &[u8], pin: &str) -> Result<Vec<Difference>> {
    let report: Report = parse_record(&replay.observe(raw, pin)?)?;
    if report.input_sha256 != sha256(raw) {
        return Err("the observer read different inputs".into());
    }
    println!(
        "input_sha256={} torch={} cpu={}",
        report.input_sha256, report.torch, report.cpu
    );
    differences(&report.runs)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [dir, name] = args.as_slice() else {
        return Err("usage: lane-split OBSERVER_DIR WHEEL_NAME".into());
    };
    let version = version(name).ok_or("unexpected wheel name")?;
    let replay = Replay::new(Path::new(dir), "observe_lane_split.py", OBSERVER_PIN, name)?;
    let original = replay.wheel()?;
    let pin = sha256(&original);
    println!("wheel={name} wheel_sha256={pin} observer_sha256={OBSERVER_PIN}");
    let raw = serde_json::to_vec(&recipe())?;
    let pristine = |replay: &Replay| -> Result<()> {
        let found = observe(replay, &raw, &pin)?;
        match found.first() {
            None => Ok(()),
            Some(first) => Err(format!("{} values differ, first {first:?}", found.len()).into()),
        }
    };
    pristine(&replay)?;
    println!("Every lane equals itself alone at {THREADS:?} threads");
    let control = (|| -> Result<()> {
        let wheel = wheel_edit::rewrite(&original, &pin, version, FAULT)?;
        replay.install(&wheel)?;
        let found = observe(&replay, &raw, &sha256(&wheel))?;
        let expected = if cfg!(target_arch = "x86_64") {
            is_the_planted_mistake(&found)
        } else {
            found.is_empty() || is_the_planted_mistake(&found)
        };
        if !expected {
            return Err(format!("missing the exact rejection, observed {found:?}").into());
        }
        println!(
            "Rejected the whole-batch power with {} differing values, first {:?}",
            found.len(),
            found.first()
        );
        Ok(())
    })();
    // Always restore, even if the planted mistake failed to install or escaped.
    replay.install(&original)?;
    pristine(&replay)?;
    println!("Restored the wheel. Every lane equals itself alone");
    control
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(n: usize) -> String {
        format!("{n:064x}")
    }

    fn good() -> Vec<Run> {
        let lanes: Vec<_> = (0..LANES)
            .map(|i| Lane {
                intensity: digest(i),
                structure: digest(i + LANES),
                similarity: digest(i + 2 * LANES),
            })
            .collect();
        let scores: Vec<_> = (0..WAVE_LANES).map(digest).collect();
        THREADS
            .map(|threads| Run {
                threads,
                nsim_batch: lanes.clone(),
                nsim_alone: lanes.clone(),
                score_batch: scores.clone(),
                score_alone: scores.clone(),
            })
            .into()
    }

    #[test]
    fn one_differing_value_anywhere_fails() {
        assert_eq!(differences(&good()).unwrap(), []);
        let mut planted = good();
        planted[1].nsim_batch[7].intensity = digest(9999);
        let found = differences(&planted).unwrap();
        let first = Difference {
            threads: 3,
            lane: 7,
            batched: true,
            value: "intensity",
        };
        assert_eq!(found, [first]);
        assert!(is_the_planted_mistake(&found));
        // A lone lane or a public score that moves is another fault.
        for change in [
            (|run: &mut Run| run.nsim_alone[7].intensity = digest(9999)) as fn(&mut Run),
            |run| run.score_batch[2] = digest(9999),
            |run| run.nsim_batch[7].similarity = digest(9999),
        ] {
            let mut other = good();
            change(&mut other[5]);
            let found = differences(&other).unwrap();
            assert_eq!(found.len(), 1);
            assert!(!is_the_planted_mistake(&found));
        }
        assert!(!is_the_planted_mistake(&[]));
    }

    #[test]
    fn an_incomplete_or_constant_report_is_refused() {
        for change in [
            (|runs: &mut Vec<Run>| drop(runs.pop())) as fn(&mut Vec<Run>),
            |runs| runs[2].threads = 1,
            |runs| drop(runs[0].nsim_batch.pop()),
            |runs| drop(runs[0].score_alone.pop()),
            |runs| runs[3].nsim_alone[0].structure.clear(),
            |runs| runs[0].nsim_alone[1].intensity = digest(0),
            |runs| runs[0].score_alone[1] = digest(0),
        ] {
            let mut runs = good();
            change(&mut runs);
            assert!(differences(&runs).is_err());
        }
    }

    #[test]
    fn the_inputs_split_and_do_not_change() {
        const { assert!(LANES * STEPS * BINS > 10 * 32_768) };
        let raw = serde_json::to_vec(&recipe()).unwrap();
        assert_eq!(raw, serde_json::to_vec(&recipe()).unwrap());
    }
}
