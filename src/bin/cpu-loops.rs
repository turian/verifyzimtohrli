//! The compiled sample loops of an installed wheel must give the bits of its PyTorch loops.
//!
//! From 0.9.10 torchzimtohrli scores on a CPU with two loops in C when nothing records a
//! gradient. <https://github.com/turian/torchzimtohrli/issues/621>. We score each pair of
//! waveforms with `backend="auto"`, which must call the C loops, and with `backend="torch"`,
//! which must not. The scores and the frame energies that the scorer reads must agree in every
//! bit. We then plant three mistakes in the wheel and require the check to fail.
//! This compares two implementations in one package. Other checks compare the PyTorch loops
//! with Google. Reference probe: not applicable, because Google's program has one CPU loop.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::path::Path;
use verifyzimtohrli::hex::to_hex;

#[path = "../../verification/wheel_edit.rs"]
mod wheel_edit;
#[path = "../../verification/wheel_replay.rs"]
mod wheel_replay;
use wheel_replay::{Replay, version};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const OBSERVER_PIN: &str = "e4187a46074b107cc388b5705223f2e5330d8fb9817b8ba6c907ffd55181c4ab";
const MODULE: &str = "torchzimtohrli/_cpu_loops.py";
/// One edit of the loader, and how the check must describe its effect.
const FAULTS: [(&str, &str, &str); 3] = [
    // No library: the scores stay right, so only the count of calls can show it.
    ("return _Loops(library.resonate, bank)", "return None", UNUSED),
    // The filterbank with the rounding that PyTorch does not use on this processor.
    ("if _matches_addcmul(muladd):", "if not _matches_addcmul(muladd):", ENERGY),
    // The resonator with one feedback factor off by about a millionth. The scores of the inputs
    // that we tried stayed the same, so we need the frame energies here.
    ("*feedback,", "feedback[0] * (1 - 2**-20), feedback[1],", ENERGY),
];
const UNUSED: &str = "auto did not call the C loops";
const ENERGY: &str = "the frame energies differ";
const BANDS: usize = 128;
/// Samples from one filterbank output to the next.
const BLOCK: usize = 564;

type Waveforms = Vec<Vec<f32>>;

#[derive(Serialize)]
struct Case {
    preds: Waveforms,
    target: Waveforms,
}

#[derive(Serialize)]
struct Recipe {
    cases: Vec<Case>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    resonator: usize,
    filterbank: usize,
    score_bits: Vec<i32>,
    energy_shapes: Vec<Vec<usize>>,
    energy_sha256: Vec<String>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    auto: Run,
    torch: Run,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    input_sha256: String,
    system: [String; 2],
    torch: String,
    dispatch: String,
    cases: Vec<Pair>,
}

fn sha256(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

/// Noise, a click that decays through silence, one clip shorter than a frame and one of 13 frames.
fn recipe() -> Recipe {
    let mut state = 1_u64;
    let mut noise = |lanes: usize, samples: usize| -> Waveforms {
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1 << 24) as f32 - 0.5
        };
        (0..lanes).map(|_| (0..samples).map(|_| next()).collect()).collect()
    };
    let louder = |waveforms: &Waveforms| -> Waveforms {
        waveforms.iter().map(|lane| lane.iter().map(|x| x * 1.5).collect()).collect()
    };
    let mut click = vec![vec![0.0; 3 * BLOCK]];
    click[0][100] = 0.5;
    let (batch, short, long) = (noise(3, 1500), noise(1, 200), noise(1, 12 * BLOCK + 5));
    let cases = [batch, click, short, long]
        .into_iter()
        .map(|target| Case { preds: louder(&target), target })
        .collect();
    Recipe { cases }
}

/// Name the first way in which the C loops differ from the PyTorch loops.
fn difference(recipe: &Recipe, cases: &[Pair]) -> Result<Option<&'static str>> {
    if cases.len() != recipe.cases.len() {
        return Err("unexpected case inventory".into());
    }
    for (case, Pair { auto, torch }) in recipe.cases.iter().zip(cases) {
        let pairs = case.target.len();
        let shape = vec![2 * pairs, case.target[0].len().div_ceil(BLOCK), BANDS];
        for run in [auto, torch] {
            let score = |bits: &i32| f32::from_bits(bits.cast_unsigned());
            if run.energy_shapes != [shape.clone()]
                || run.energy_sha256.len() != 1
                || run.score_bits.len() != pairs
                || !run.score_bits.iter().all(|bits| score(bits) > 0.0 && score(bits) <= 1.0)
            {
                return Err("unexpected scores or energies".into());
            }
        }
        if (torch.resonator, torch.filterbank) != (0, 0) {
            return Ok(Some("backend=torch called the C loops"));
        }
        if auto.resonator < 2 * pairs || auto.filterbank < 2 * pairs {
            return Ok(Some(UNUSED));
        }
        if auto.energy_sha256 != torch.energy_sha256 {
            return Ok(Some(ENERGY));
        }
        if auto.score_bits != torch.score_bits {
            return Ok(Some("the scores differ"));
        }
    }
    Ok(None)
}

fn observe(replay: &Replay, recipe: &Recipe, pin: &str) -> Result<(Report, Option<&'static str>)> {
    let raw = serde_json::to_vec(recipe)?;
    let report = replay.observe(&raw, pin, |report: &Report| &report.input_sha256)?;
    let difference = difference(recipe, &report.cases)?;
    Ok((report, difference))
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [dir, name] = args.as_slice() else {
        return Err("usage: cpu-loops OBSERVER_DIR WHEEL_NAME".into());
    };
    let version = version(name).ok_or("unexpected wheel name")?;
    let replay = Replay::new(Path::new(dir), "observe_cpu_loops.py", OBSERVER_PIN, name)?;
    let original = replay.wheel()?;
    let pin = sha256(&original);
    println!("wheel={name} wheel_sha256={pin} observer_sha256={OBSERVER_PIN}");
    let recipe = recipe();
    let pristine = || -> Result<Report> {
        match observe(&replay, &recipe, &pin)? {
            (report, None) => Ok(report),
            (_, Some(wrong)) => Err(format!("C loops against PyTorch loops: {wrong}").into()),
        }
    };
    let Report { system: [system, machine], torch, dispatch, cases, .. } = pristine()?;
    println!(
        "{} cases agree in every bit on {system} {machine}, torch={torch} dispatch={dispatch}",
        cases.len()
    );
    let controls = || -> Result<()> {
        for (from, to, expected) in FAULTS {
            let wheel = wheel_edit::rewrite(&original, &pin, version, (MODULE, from, to))?;
            replay.install(&wheel)?;
            let (_, seen) = observe(&replay, &recipe, &sha256(&wheel))?;
            if seen != Some(expected) {
                return Err(format!("{to}: expected {expected:?}, observed {seen:?}").into());
            }
            println!("Rejected {to}: {expected}");
        }
        Ok(())
    };
    replay.restore_after(&original, controls, || {
        pristine()?;
        println!("Restored the wheel. Its C loops give the bits of its PyTorch loops");
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn right(recipe: &Recipe) -> Vec<Pair> {
        let run = |case: &Case, calls: usize| Run {
            resonator: calls,
            filterbank: calls,
            score_bits: vec![0.25_f32.to_bits().cast_signed(); case.target.len()],
            energy_shapes: vec![vec![
                2 * case.target.len(),
                case.target[0].len().div_ceil(BLOCK),
                BANDS,
            ]],
            energy_sha256: vec!["a".repeat(64)],
        };
        recipe
            .cases
            .iter()
            .map(|case| Pair { auto: run(case, 2 * case.target.len()), torch: run(case, 0) })
            .collect()
    }

    #[test]
    fn unused_loops_and_changed_bits_are_reported() {
        let recipe = recipe();
        let judge = |edit: fn(&mut Pair)| {
            let mut cases = right(&recipe);
            edit(&mut cases[1]);
            difference(&recipe, &cases).unwrap()
        };
        assert_eq!(judge(|_| ()), None);
        // One call for the two clips of a pair is not enough.
        assert_eq!(judge(|pair| pair.auto.filterbank = 1), Some(UNUSED));
        assert_eq!(judge(|pair| pair.auto.resonator = 1), Some(UNUSED));
        assert_eq!(judge(|pair| pair.torch.resonator = 1), Some("backend=torch called the C loops"));
        assert_eq!(judge(|pair| pair.auto.energy_sha256 = vec!["b".repeat(64)]), Some(ENERGY));
        assert_eq!(judge(|pair| pair.auto.score_bits[0] += 1), Some("the scores differ"));
        // Missing cases or zero scores are no evidence at all.
        assert!(difference(&recipe, &right(&recipe)[..2]).is_err());
        let mut zero = right(&recipe);
        zero[0].auto.score_bits[0] = 0;
        zero[0].torch.score_bits[0] = 0;
        assert!(difference(&recipe, &zero).is_err());
    }
}
