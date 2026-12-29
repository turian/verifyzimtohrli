//! Check the hand-written gradient of an installed wheel's filters against our own.
//!
//! The front end turns a waveform into a filter drive, then into frame energies. We
//! write both directions here in binary64 from Google's definition of the filters:
//! how a small change moves the outputs, and how output weights pull back to the
//! waveform. For any change v and weights w the two must satisfy <J v, w> = <v, J^T w>.
//! We require that of our own pair first, then compare the wheel's gradient with ours.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::{env, fs};
use verifyzimtohrli::gradient::seeded_direction;
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_record;

#[path = "../../verification/filter_tables.rs"]
mod filter_tables;
#[path = "../../verification/wheel_edit.rs"]
mod wheel_edit;
#[path = "../../verification/wheel_replay.rs"]
mod wheel_replay;
use filter_tables::{K_FREQ_HZ, LINEAR_KERNEL, RESO_KERNEL};
use wheel_replay::{Replay, version};

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const OBSERVER_PIN: &str = "f2702987b54d17abdecd3f75593fac6bbac0f90b5095ce5d5bf67d307478c73e";
const BLOCK: usize = 564;
const BANDS: usize = 128;
/// The resonator's two feedback factors, rounded to binary32 as Google stores them.
const FEEDBACK: [f32; 2] = [
    0.970_187_033_671_395_7_f64 as f32,
    -0.022_093_121_828_722_65_f64 as f32,
];
/// The unit roundoff of binary32.
const ROUNDOFF: f64 = 1.0 / (1 << 24) as f64;
/// Our two binary64 directions must agree much more closely than that.
const OWN_TOLERANCE: f64 = 1e-10;

/// Return the allowed error relative to the largest entry of the gradient.
///
/// We derive it from the arithmetic, not from a measured error. One output weight reaches
/// one input sample through at most two passes over the samples, forward and back. Each
/// pass rounds at most three times per sample in the filter states and twice in the
/// rotating factor, so at most ten times per sample, plus under 150 times in the FIRs,
/// the energy and the sum over bands. Every feedback decays, so an early error does not
/// grow. Independent roundings add up like the square root of their number. The factor
/// sqrt(128) covers bands whose values cancel while their errors do not.
fn allowed(samples: usize) -> f64 {
    let roundings = (10 * samples + 150) as f64;
    (BANDS as f64).sqrt() * roundings.sqrt() * ROUNDOFF
}

fn sha256(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

/// The filter constants, each rounded to binary32 where the C++ rounds it.
struct Filters {
    decay: Vec<f64>,
    /// The rotating input factor (real, imaginary) of each sample and band.
    phase: Vec<Vec<[f64; 2]>>,
    /// Each sample's share of its own frame. The rest goes to the next frame.
    weight: Vec<f64>,
}

impl Filters {
    fn new(samples: usize) -> Self {
        let hz = K_FREQ_HZ.map(|x| x as f32);
        let edge: Vec<f32> = hz
            .windows(2)
            .map(|p| f64::from(p[1] * p[0]).sqrt() as f32)
            .collect();
        let scale = (931_912_404_783.445_1_f64 / BLOCK as f64).sqrt() as f32;
        let turn = (std::f64::consts::TAU / 48_000.0) as f32;
        let mut decay = Vec::new();
        let mut bands = Vec::new();
        for band in 0..BANDS {
            let width = edge[band + 1] - edge[band];
            let keep =
                0.999_607_358_482_793_7_f64.powf(f64::from(width) * 0.732_277_036_383_565_2) as f32;
            let lose = 1.0 - keep;
            let gain = scale * (lose * lose * lose) * hz[band + 1] / width;
            let angle = f64::from(hz[band + 1] * turn);
            decay.push(f64::from(keep));
            bands.push((
                f64::from(gain),
                f64::from(angle.cos() as f32),
                f64::from(angle.sin() as f32),
            ));
        }
        let mut now: Vec<[f64; 2]> = bands.iter().map(|b| [b.0, 0.0]).collect();
        let mut phase = Vec::new();
        for t in 1..=samples {
            phase.push(now.clone());
            for (p, &(gain, cos, sin)) in now.iter_mut().zip(&bands) {
                *p = [cos * p[0] + sin * p[1], cos * p[1] - sin * p[0]];
                if t % BLOCK == 0 {
                    let norm = p[0].hypot(p[1]);
                    *p = p.map(|x| x * gain / norm);
                }
            }
        }
        let weight = (0..BLOCK)
            .map(|i| {
                let place = (2.0_f64 / BLOCK as f64) as f32 * (i as f32 + 0.5) - 1.0;
                let exp = f64::from(8.024_604_018_656_712_f64 as f32 * place).exp() as f32;
                f64::from(1.0 / (1.0 + exp))
            })
            .collect();
        Self {
            decay,
            phase,
            weight,
        }
    }

    /// List the (frame, factor) pairs to which the energy of sample `t` contributes.
    fn shares(&self, t: usize, samples: usize) -> [(usize, f64); 2] {
        let (frame, own) = (t / BLOCK, self.weight[t % BLOCK]);
        // A final partial frame keeps both shares. After a final whole frame, the
        // share of the missing next frame is dropped.
        let next = match (frame + 1) * BLOCK {
            end if end < samples => (frame + 1, 1.0 - own),
            end if end > samples => (frame, 1.0 - own),
            _ => (frame, 0.0),
        };
        [(frame, own), next]
    }
}

/// Outputs of the front end: one drive value per sample, 128 energies per frame.
#[derive(Clone)]
struct Outputs {
    drive: Vec<f64>,
    energy: Vec<Vec<f64>>,
}

impl Outputs {
    fn dot(&self, other: &Self) -> f64 {
        let energies = self
            .energy
            .iter()
            .flatten()
            .zip(other.energy.iter().flatten());
        self.drive
            .iter()
            .zip(&other.drive)
            .chain(energies)
            .map(|(a, b)| a * b)
            .sum()
    }
}

/// Each FIR looks 31 samples ahead and reads zeros past the end.
fn fir(kernel: &[f32; 32], wave: &[f64], t: usize) -> f64 {
    let ahead = &wave[t..];
    kernel
        .iter()
        .zip(ahead)
        .map(|(&k, x)| f64::from(k) * x)
        .sum()
}

/// The drive is linear in the waveform.
fn drive(wave: &[f64]) -> Vec<f64> {
    let [a, b] = FEEDBACK.map(f64::from);
    let (mut x, mut y) = (0.0, 0.0);
    (0..wave.len())
        .map(|t| {
            x = a * x + b * y + fir(&RESO_KERNEL, wave, t);
            y += x;
            x + fir(&LINEAR_KERNEL, wave, t)
        })
        .collect()
}

/// The last of the three leaky sums is linear in the drive. Return it per sample and band.
fn thirds(filters: &Filters, drive: &[f64]) -> Vec<Vec<[f64; 2]>> {
    let mut sums = vec![[[0.0_f64; 2]; 3]; BANDS];
    drive
        .iter()
        .zip(&filters.phase)
        .map(|(&d, phase)| {
            let bands = sums.iter_mut().zip(&filters.decay).zip(phase);
            bands
                .map(|((sum, &keep), p)| {
                    for part in 0..2 {
                        // Only the decayed old first sum feeds the second.
                        let first = sum[0][part] * keep;
                        sum[1][part] = first + sum[1][part] * keep;
                        sum[2][part] = sum[1][part] + sum[2][part] * keep;
                        sum[0][part] = first + p[part] * d;
                    }
                    sum[2]
                })
                .collect()
        })
        .collect()
}

/// Return, per frame and band, `factor` times the dot product of the two parts of `a`
/// and `b`, summed over samples with each sample's share of the frame. With the third
/// sums as both `a` and `b` and factor 1, this is the energy. With the third sums, their
/// change and factor 2, it is the first-order change of the energy.
fn frames(
    filters: &Filters,
    a: &[Vec<[f64; 2]>],
    b: &[Vec<[f64; 2]>],
    factor: f64,
) -> Vec<Vec<f64>> {
    let samples = a.len();
    let mut energy = vec![vec![0.0; BANDS]; samples.div_ceil(BLOCK)];
    for t in 0..samples {
        for (frame, share) in filters.shares(t, samples) {
            for (out, (p, q)) in energy[frame].iter_mut().zip(a[t].iter().zip(&b[t])) {
                *out += factor * share * (p[0] * q[0] + p[1] * q[1]);
            }
        }
    }
    energy
}

fn outputs(filters: &Filters, wave: &[f64]) -> Outputs {
    let drive = drive(wave);
    let state = thirds(filters, &drive);
    let energy = frames(filters, &state, &state, 1.0);
    Outputs { drive, energy }
}

/// Return J v: the first-order change of both outputs when `wave` moves along `v`.
fn push_forward(filters: &Filters, wave: &[f64], v: &[f64]) -> Outputs {
    let moved = drive(v);
    let state = thirds(filters, &drive(wave));
    let change = thirds(filters, &moved);
    let energy = frames(filters, &state, &change, 2.0);
    Outputs {
        drive: moved,
        energy,
    }
}

/// Return J^T w: the waveform gradient of the weighted sum of both outputs.
fn pull_back(filters: &Filters, wave: &[f64], w: &Outputs) -> Vec<f64> {
    let samples = wave.len();
    let state = thirds(filters, &drive(wave));
    // Undo the leaky sums, last sample first.
    let mut on_drive = w.drive.clone();
    let mut sums = vec![[[0.0_f64; 2]; 3]; BANDS];
    for t in (0..samples).rev() {
        let shares = filters.shares(t, samples);
        for (band, sum) in sums.iter_mut().enumerate() {
            let pull: f64 = shares.iter().map(|&(f, s)| s * w.energy[f][band]).sum();
            let keep = filters.decay[band];
            for part in 0..2 {
                let third = sum[2][part] + 2.0 * pull * state[t][band][part];
                let second = sum[1][part] + third;
                on_drive[t] += sum[0][part] * filters.phase[t][band][part];
                sum[0][part] = (sum[0][part] + second) * keep;
                sum[1][part] = second * keep;
                sum[2][part] = third * keep;
            }
        }
    }
    // Undo the resonator and both FIRs.
    let [a, b] = FEEDBACK.map(f64::from);
    let (mut x, mut y) = (0.0, 0.0);
    let mut gradient = vec![0.0; samples];
    for t in (0..samples).rev() {
        x += on_drive[t] + y;
        let tail = gradient[t..]
            .iter_mut()
            .zip(RESO_KERNEL.iter().zip(&LINEAR_KERNEL));
        for (g, (&r, &l)) in tail {
            *g += f64::from(r) * x + f64::from(l) * on_drive[t];
        }
        (x, y) = (a * x, y + b * x);
    }
    gradient
}

#[derive(Serialize)]
struct Case {
    waveform: Vec<f32>,
    drive: Vec<f32>,
    energy: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct Recipe {
    cases: Vec<Case>,
}

fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().copied().map(f64::from).collect()
}

impl Case {
    /// Reverse the samples and the frames in time.
    fn reversed(&self) -> Self {
        Self {
            waveform: self.waveform.iter().rev().copied().collect(),
            drive: self.drive.iter().rev().copied().collect(),
            energy: self.energy.iter().rev().cloned().collect(),
        }
    }

    fn weights(&self) -> Outputs {
        Outputs {
            drive: wide(&self.drive),
            energy: self.energy.iter().map(|row| wide(row)).collect(),
        }
    }
}

/// Weight every output so that no band, frame or stage can hide behind a louder one.
fn case(samples: usize, seed: u64) -> Case {
    let waveform: Vec<f32> = seeded_direction(samples, seed)
        .iter()
        .enumerate()
        .map(|(i, s)| s * (1 + (5 * (i / 97) + 2) % 7) as f32 / 16.0)
        .collect();
    let filters = Filters::new(samples);
    let out = outputs(&filters, &wide(&waveform));
    let peak = out.drive.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let signs = seeded_direction(samples + BANDS * out.energy.len(), seed + 1);
    let (on_drive, on_energy) = signs.split_at(samples);
    let drive = on_drive
        .iter()
        .map(|s| s / (peak * (samples as f64).sqrt()) as f32)
        .collect();
    let frames = out.energy.len() as f64;
    let mean: Vec<f64> = (0..BANDS)
        .map(|band| out.energy.iter().map(|row| row[band]).sum::<f64>() / frames)
        .collect();
    let energy = on_energy
        .chunks(BANDS)
        .map(|signs| {
            signs
                .iter()
                .zip(&mean)
                .map(|(s, m)| s / *m as f32)
                .collect()
        })
        .collect();
    Case {
        waveform,
        drive,
        energy,
    }
}

/// A partial frame, one exact frame, two exact frames and a partial third frame.
fn cases() -> Vec<Case> {
    [(40, 1), (BLOCK, 3), (2 * BLOCK, 5), (2 * BLOCK + 372, 7)]
        .map(|(samples, seed)| case(samples, seed))
        .into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Route {
    gradient: Vec<f64>,
    nodes: Vec<String>,
    /// Only the CPU observer reports this. The GPU sweep's record has none.
    #[serde(default)]
    derivative_of_backward: Option<Derivative>,
}

/// `torch.func.jvp` of the gradient in a factor on its weights, or the error's name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Derivative {
    #[serde(default)]
    gradient: Option<Vec<f64>>,
    #[serde(default)]
    error: Option<String>,
}

/// Releases whose hand-written backward pass raises under `torch.func.jvp` when it
/// also records its own graph (`create_graph=True`).
const RAISES_UNDER_JVP: [&str; 2] = ["0.9.6", "0.9.7"];

/// Releases that return a wrong gradient silently when a checkpoint's recomputation runs an
/// extra score.
const SILENT_AFTER_EXTRA_SCORE: [&str; 2] = ["0.9.6", "0.9.7"];

/// The gradient of the sines of some ramps that follow a checkpointed score.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AfterScore {
    ramps: Vec<f64>,
    #[serde(default)]
    gradient: Option<Vec<f64>>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtraScore {
    /// One ramp, then two.
    same_passes: [AfterScore; 2],
    extra_in_recomputation: [AfterScore; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Observed {
    plain: Route,
    checkpointed: Route,
    /// The gradient that a checkpointed region takes at a leaf it makes itself, read
    /// through `torch.func.jvp`. Only the CPU observer reports this.
    #[serde(default)]
    own_leaf: Option<Derivative>,
    /// Only the CPU observer reports this.
    #[serde(default)]
    extra_score: Option<ExtraScore>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Report {
    input_sha256: String,
    pub(crate) torch: String,
    pub(crate) device: String,
    cases: Vec<Observed>,
}

/// Return the largest error relative to the largest expected entry.
fn error(expected: &[f64], observed: &[f64]) -> Result<f64> {
    let peak = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if expected.len() != observed.len() || peak <= 0.0 {
        return Err("gradients have different lengths or no signal".into());
    }
    if !observed.iter().all(|x| x.is_finite()) {
        return Err("nonfinite gradient".into());
    }
    let worst = expected
        .iter()
        .zip(observed)
        .fold(0.0_f64, |m, (e, o)| m.max((e - o).abs()));
    Ok(worst / peak)
}

/// Check our gradient against our forward direction, then return it.
fn expected(case: &Case) -> Result<Vec<f64>> {
    let wave = wide(&case.waveform);
    let filters = Filters::new(wave.len());
    let weights = case.weights();
    let gradient = pull_back(&filters, &wave, &weights);
    for seed in 11..15 {
        let v = wide(&seeded_direction(wave.len(), seed));
        let forward = push_forward(&filters, &wave, &v).dot(&weights);
        let backward: f64 = v.iter().zip(&gradient).map(|(a, b)| a * b).sum();
        let size: f64 = gradient.iter().map(|g| g.abs()).sum();
        if (forward - backward).abs() > OWN_TOLERANCE * size {
            return Err(format!("our own directions disagree: {forward} and {backward}").into());
        }
    }
    Ok(gradient)
}

/// The hand-written nodes on CPU, and the one that covers both stages on CUDA.
const CPU_NODES: [&str; 2] = ["_ResonateBackward", "_FrameEnergyBackward"];
const CUDA_NODES: [&str; 1] = ["_FrontendBackward"];

/// Return the worst error of each route as a fraction of what we allow, after requiring
/// the hand-written nodes.
fn worst_error(expected: &[Vec<f64>], report: &Report) -> Result<[f64; 2]> {
    if report.cases.len() != expected.len() {
        return Err("unexpected case inventory".into());
    }
    let mut worst = [0.0_f64; 2];
    for (want, seen) in expected.iter().zip(&report.cases) {
        let wanted: &[&str] = if report.device == "cpu" {
            &CPU_NODES
        } else {
            &CUDA_NODES
        };
        for node in wanted {
            if !seen.plain.nodes.iter().any(|n| n == node) {
                return Err(format!("the plain gradient did not use {node}").into());
            }
        }
        for (slot, route) in [&seen.plain, &seen.checkpointed].into_iter().enumerate() {
            let share = error(want, &route.gradient)? / allowed(want.len());
            worst[slot] = worst[slot].max(share);
        }
    }
    Ok(worst)
}

/// Differentiate the backward pass itself. It is linear in its weights, so the derivative
/// in a common factor must equal the gradient, which we derive ourselves.
fn check_derivative(expected: &[Vec<f64>], report: &Report, version: &str) -> Result<()> {
    let known_failure = RAISES_UNDER_JVP.contains(&version);
    for (want, seen) in expected.iter().zip(&report.cases) {
        for (name, route) in [("plain", &seen.plain), ("checkpointed", &seen.checkpointed)] {
            // The checkpoint of these releases uses PyTorch's recorded graph, which is right.
            let must_raise = known_failure && name == "plain";
            let seen = route
                .derivative_of_backward
                .as_ref()
                .map(|d| (d.gradient.as_deref(), d.error.as_deref()));
            let right = match seen {
                Some((None, Some(e))) => must_raise && e == "RuntimeError",
                Some((Some(g), None)) => !must_raise && error(want, g)? <= allowed(want.len()),
                _ => false,
            };
            if !right {
                let rule = if must_raise { "a RuntimeError" } else { "the gradient" };
                return Err(format!(
                    "expected {rule} from the derivative of the {name} backward pass of {version}"
                )
                .into());
            }
        }
    }
    println!(
        "Derivative of the backward pass: {}",
        if known_failure {
            "raises without a checkpoint, a known failure of this release"
        } else {
            "right with and without a checkpoint"
        }
    );
    Ok(())
}

/// Require the gradient that a checkpointed region takes at its own leaf.
///
/// `torch.func.jvp` over the backward pass wraps that leaf when the checkpoint recomputes
/// it, but not in the forward pass. If the wrapper changes how the package saves tensors,
/// PyTorch pairs the wrong ones and can return a wrong gradient silently.
fn check_own_leaf(expected: &[Vec<f64>], report: &Report) -> Result<()> {
    for (want, seen) in expected.iter().zip(&report.cases) {
        let right = match &seen.own_leaf {
            Some(Derivative {
                gradient: Some(g),
                error: None,
            }) => error(want, g)? <= allowed(want.len()),
            _ => false,
        };
        if !right {
            return Err("wrong gradient at a leaf made inside a checkpoint".into());
        }
    }
    Ok(())
}

/// Require a refusal when a checkpoint runs an extra score only while it recomputes.
///
/// PyTorch pairs the saved tensors of the two passes by position, so the extra score's
/// first tensors take the place of the ramps, which have the same shape. The gradient of
/// a ramp's sine is its cosine. Without the extra score it must be right.
fn check_extra_score(report: &Report, version: &str) -> Result<()> {
    let silent = SILENT_AFTER_EXTRA_SCORE.contains(&version);
    for case in &report.cases {
        let seen = case.extra_score.as_ref().ok_or("no extra score observed")?;
        for (terms, (same, extra)) in
            (1..).zip(seen.same_passes.iter().zip(&seen.extra_in_recomputation))
        {
            let ramps: Vec<f64> = (0..32 * terms).map(|i| f64::from(i) / 64.0).collect();
            if same.ramps != ramps || extra.ramps != ramps {
                return Err("the observer used other ramps".into());
            }
            let cosines: Vec<f64> = ramps.iter().map(|x| x.cos()).collect();
            let miss = |seen: &AfterScore| match (&seen.gradient, &seen.error) {
                (Some(g), None) => error(&cosines, g).map(Some),
                _ => Ok(None),
            };
            // One cosine in binary32 is off by at most a few units in the last place.
            if !miss(same)?.is_some_and(|e| e <= 8.0 * ROUNDOFF) {
                return Err("wrong gradient after a checkpointed score".into());
            }
            let expected = if silent {
                miss(extra)?.is_some_and(|e| e > 0.1)
            } else {
                extra.gradient.is_none() && extra.error.as_deref() == Some("CheckpointError")
            };
            if !expected {
                let rule = if silent { "the known wrong gradient" } else { "a CheckpointError" };
                return Err(format!(
                    "expected {rule} from {version} after an extra score in a recomputation"
                )
                .into());
            }
        }
    }
    Ok(())
}

/// Stop the package from looking for an extra score before the score saves anything.
const EXTRA_SCORE_FAULT: (&str, &str, &str) = (
    "torchzimtohrli/_api.py",
    "            _refuse_extra_score(combined)\n",
    "",
);

/// Make the package refuse the wrapped leaf in the recomputation only. Releases up to
/// 0.9.7 record every checkpoint, so they have no such line.
const LEAF_FAULT: (&str, &str, &str) = (
    RESONATOR,
    "or (_saved_tensors_hooks_active() and not _is_batched(t))",
    "or False",
);

/// Whether a checkpoint used a hand-written pass for both stages in every case.
/// torchzimtohrli records the graph there up to 0.9.7.
fn hand_written_checkpoint(report: &Report) -> bool {
    report.cases.iter().all(|case| {
        ["Resonate", "FrameEnergy"].iter().all(|stage| {
            let nodes = &case.checkpointed.nodes;
            nodes
                .iter()
                .any(|n| n.starts_with('_') && n.contains(stage))
        })
    })
}

const RESONATOR: &str = "torchzimtohrli/_resonator.py";
const FILTERBANK: &str = "torchzimtohrli/_filterbank.py";

/// Each fault changes only the hand-written backward pass.
const FAULTS: [(&str, (&str, &str, &str)); 5] = [
    (
        "drops the state carried to the previous sample",
        (
            RESONATOR,
            "            carry_x = _MUL0 * adjoint_x\n",
            "            carry_x = 0 * adjoint_x\n",
        ),
    ),
    (
        "has the wrong sign on the part from the energies",
        (
            FILTERBANK,
            "products = torch.stack(firsts[::-1]) *",
            "products = -torch.stack(firsts[::-1]) *",
        ),
    ),
    (
        "reads the weights of the previous frame",
        (
            FILTERBANK,
            "energy = weight * grad[:, frame] +",
            "energy = weight * grad[:, frame - 1] +",
        ),
    ),
    (
        "reads the window weight of the neighboring sample",
        (
            FILTERBANK,
            "(w[offsets, None, None] for w in",
            "(w.roll(1)[offsets, None, None] for w in",
        ),
    ),
    (
        "skips one decay of the last leaky sum",
        (
            FILTERBANK,
            "                third = third * decay\n",
            "                third = third * 1\n",
        ),
    ),
];

fn observe(replay: &Replay, raw: &[u8], pin: &str) -> Result<Report> {
    replay.observe(raw, pin, |report: &Report| &report.input_sha256)
}

fn accept(expected: &[Vec<f64>], report: &Report) -> Result<()> {
    let [plain, checkpointed] = worst_error(expected, report)?;
    println!(
        "largest error as a share of what we allow: {plain:.2} plain, {checkpointed:.2} \
         checkpointed ({}); torch={} device={}",
        if hand_written_checkpoint(report) {
            "hand-written pass"
        } else {
            "recorded graph"
        },
        report.torch,
        report.device
    );
    if plain > 1.0 || checkpointed > 1.0 {
        return Err("the installed gradient is wrong".into());
    }
    Ok(())
}

/// Our inputs and our own gradient of each case.
pub(crate) struct Ours {
    pub(crate) raw: Vec<u8>,
    pub(crate) expected: Vec<Vec<f64>>,
    /// The gradient of each case reversed in time, which the CUDA front end takes as the
    /// second lane of a pair.
    #[allow(dead_code)] // The GPU sweep reads it. This program sees one lane.
    pub(crate) second_lane: Vec<Vec<f64>>,
}

impl Ours {
    pub(crate) fn new() -> Result<Self> {
        let recipe = Recipe { cases: cases() };
        Ok(Self {
            raw: serde_json::to_vec(&recipe)?,
            expected: recipe.cases.iter().map(expected).collect::<Result<_>>()?,
            second_lane: recipe
                .cases
                .iter()
                .map(|case| expected(&case.reversed()))
                .collect::<Result<_>>()?,
        })
    }

    /// Whether the observer read what `inputs` prints, which ends with a newline.
    pub(crate) fn read_by(&self, report: &Report) -> bool {
        report.input_sha256 == sha256(&[self.raw.as_slice(), b"\n"].concat())
    }

    pub(crate) fn accept(&self, report: &Report) -> Result<()> {
        accept(&self.expected, report)
    }

    /// Judge the second lanes as a report of their own.
    #[allow(dead_code)]
    pub(crate) fn accept_second_lane(&self, first: &Report, cases: Vec<Observed>) -> Result<()> {
        let report = Report {
            input_sha256: first.input_sha256.clone(),
            torch: first.torch.clone(),
            device: first.device.clone(),
            cases,
        };
        accept(&self.second_lane, &report)
    }
}

/// Judge a release with the known failures only on request, so that a lane which must show them
/// cannot run on a release without them.
fn check_mode(version: &str, known_failure: bool) -> Result<()> {
    let known = [RAISES_UNDER_JVP, SILENT_AFTER_EXTRA_SCORE].map(|r| r.contains(&version));
    if known == [known_failure; 2] {
        return Ok(());
    }
    let has = if known_failure { "lacks the known failures" } else { "needs known-failure" };
    Err(format!("{version} {has}").into())
}

fn main() -> Result<()> {
    let ours = Ours::new()?;
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let (dir, name, known_failure) = match args.as_slice() {
        // Write the inputs, or judge a report from a machine without this program.
        ["inputs"] => {
            println!("{}", String::from_utf8(ours.raw)?);
            return Ok(());
        }
        ["check", report] => {
            let report: Report = parse_record(&fs::read(report)?)?;
            if !ours.read_by(&report) {
                return Err("the observer read different inputs".into());
            }
            if report.device == "cpu" {
                println!("Not judged here: the CPU gradients read through torch.func.jvp");
            }
            return ours.accept(&report);
        }
        [dir, name] => (*dir, *name, false),
        [dir, name, "known-failure"] => (*dir, *name, true),
        _ => return Err("usage: front-end-gradient OBSERVER_DIR WHEEL_NAME [known-failure]".into()),
    };
    let Ours { raw, expected, .. } = ours;
    let version = version(name).ok_or("unexpected wheel name")?;
    check_mode(version, known_failure)?;
    let replay = Replay::new(
        Path::new(dir),
        "observe_front_end_gradient.py",
        OBSERVER_PIN,
        name,
    )?;
    let original = replay.wheel()?;
    let pin = sha256(&original);
    println!("wheel={name} wheel_sha256={pin} observer_sha256={OBSERVER_PIN}");
    let report = observe(&replay, &raw, &pin)?;
    accept(&expected, &report)?;
    check_derivative(&expected, &report, version)?;
    check_own_leaf(&expected, &report)?;
    println!("Gradient at a leaf made inside a checkpoint: right");
    check_extra_score(&report, version)?;
    let silent = SILENT_AFTER_EXTRA_SCORE.contains(&version);
    println!(
        "An extra score in a checkpoint's recomputation: {}",
        if silent {
            "silently wrong, a known failure of this release"
        } else {
            "refused"
        }
    );
    let controls = || -> Result<()> {
        for (fault, edit) in FAULTS {
            let wheel = wheel_edit::rewrite(&original, &pin, version, edit)?;
            replay.install(&wheel)?;
            let [plain, _] = worst_error(&expected, &observe(&replay, &raw, &sha256(&wheel))?)?;
            if plain <= 1.0 {
                return Err(format!("accepted a gradient that {fault}").into());
            }
            println!("Rejected a gradient that {fault}: {plain:.0} times the allowed error");
        }
        if hand_written_checkpoint(&report) {
            let wheel = wheel_edit::rewrite(&original, &pin, version, LEAF_FAULT)?;
            replay.install(&wheel)?;
            let broken = observe(&replay, &raw, &sha256(&wheel))?;
            accept(&expected, &broken)?;
            if check_own_leaf(&expected, &broken).is_ok() {
                return Err("accepted a checkpoint whose passes treat a leaf differently".into());
            }
            println!("Rejected a checkpoint whose two passes treat its own leaf differently");
        }
        if !silent {
            let wheel = wheel_edit::rewrite(&original, &pin, version, EXTRA_SCORE_FAULT)?;
            replay.install(&wheel)?;
            let broken = observe(&replay, &raw, &sha256(&wheel))?;
            accept(&expected, &broken)?;
            // The planted wheel must fail as the releases do, not in some other way.
            if check_extra_score(&broken, version).is_ok() {
                return Err("accepted a missing refusal of an extra score".into());
            }
            check_extra_score(&broken, SILENT_AFTER_EXTRA_SCORE[0])?;
            println!("Rejected a silently wrong gradient after an extra score");
        }
        Ok(())
    };
    replay.restore_after(&original, controls, || {
        accept(&expected, &observe(&replay, &raw, &pin)?)?;
        println!("Restored the wheel and reproduced its gradients");
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_gradient_matches_finite_differences_of_our_forward_pass() {
        let case = case(BLOCK + 50, 9);
        let gradient = expected(&case).unwrap();
        let wave = wide(&case.waveform);
        let filters = Filters::new(wave.len());
        let weights = case.weights();
        // The weighted sum is quadratic in the waveform, so a central difference is exact.
        for sample in [0, 31, BLOCK - 1, BLOCK, BLOCK + 49] {
            let at = |step: f64| {
                let mut moved = wave.clone();
                moved[sample] += step;
                outputs(&filters, &moved).dot(&weights)
            };
            let slope = (at(0.25) - at(-0.25)) / 0.5;
            let allowed = 1e-8 * gradient.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            assert!(
                (slope - gradient[sample]).abs() < allowed,
                "sample {sample}"
            );
        }
    }

    #[test]
    fn a_plausible_wrong_gradient_is_far_outside_the_tolerance() {
        let case = case(2 * BLOCK, 5);
        let right = expected(&case).unwrap();
        let filters = Filters::new(case.waveform.len());
        let wave = wide(&case.waveform);
        let mut shifted = case.weights();
        shifted.energy.rotate_left(1);
        let shifted = pull_back(&filters, &wave, &shifted);
        let negative: Vec<f64> = right.iter().map(|g| -g).collect();
        let mut late = right.clone();
        late.rotate_right(1);
        for wrong in [shifted, negative, late] {
            assert!(error(&right, &wrong).unwrap() > 1000.0 * allowed(wrong.len()));
        }
        assert_eq!(error(&right, &right).unwrap(), 0.0);
        // A uniform error of 0.05% must not pass, even at the longest length.
        let scaled: Vec<f64> = right.iter().map(|g| g * 1.0005).collect();
        assert!(error(&right, &scaled).unwrap() > 5.0 * allowed(1500));
        assert!(error(&right, &right[1..]).is_err());
        assert!(error(&right, &vec![f64::NAN; right.len()]).is_err());
        assert!(error(&[0.0], &[0.0]).is_err());
    }

    #[test]
    fn each_error_is_reported_as_a_share_of_what_we_allow() {
        // The largest miss is 1 and the largest expected entry is 4.
        let want = [vec![2.0, -4.0]];
        assert_eq!(error(&want[0], &[2.0, -3.0]).unwrap(), 0.25);
        let route = |gradient: [f64; 2]| Route {
            gradient: gradient.into(),
            nodes: CPU_NODES.map(String::from).into(),
            derivative_of_backward: None,
        };
        let report = Report {
            input_sha256: String::new(),
            torch: String::new(),
            device: "cpu".into(),
            cases: vec![Observed {
                plain: route([2.0, -3.0]),
                checkpointed: route([2.0, -2.0]),
                own_leaf: None,
                extra_score: None,
            }],
        };
        assert_eq!(
            worst_error(&want, &report).unwrap(),
            [0.25 / allowed(2), 0.5 / allowed(2)]
        );
    }

    #[test]
    fn a_lane_for_the_known_failures_accepts_only_releases_that_have_them() {
        for (version, known) in [("0.9.6", true), ("0.9.7", true), ("0.9.9", false), ("0.9.10", false)] {
            for asked in [true, false] {
                assert_eq!(check_mode(version, asked).is_ok(), known == asked, "{version} {asked}");
            }
        }
    }

    #[test]
    fn the_derivative_of_the_backward_pass_must_equal_the_gradient() {
        let want = [vec![2.0, -4.0]];
        let judge = |version: &str, plain: &str, checkpointed: &str| {
            let route = |derivative: &str| {
                format!(r#"{{"gradient":[2.0,-4.0],"nodes":[]{derivative}}}"#)
            };
            let report: Report = serde_json::from_str(&format!(
                r#"{{"input_sha256":"","torch":"","device":"cpu","cases":[{{"plain":{},"checkpointed":{}}}]}}"#,
                route(plain),
                route(checkpointed)
            ))
            .unwrap();
            check_derivative(&want, &report, version).is_ok()
        };
        let right = r#","derivative_of_backward":{"gradient":[2.0,-4.0]}"#;
        let raises = r#","derivative_of_backward":{"error":"RuntimeError"}"#;
        assert!(judge("0.9.9", right, right));
        assert!(judge("0.9.7", raises, right));
        // The old error is not accepted from a later release, nor a repair from an old one.
        assert!(!judge("0.9.9", raises, right));
        assert!(!judge("0.9.9", right, raises));
        assert!(!judge("0.9.7", right, right));
        assert!(!judge("0.9.7", raises, raises));
        for wrong in [
            "",
            r#","derivative_of_backward":{"gradient":[0.0,0.0]}"#,
            r#","derivative_of_backward":{"gradient":[4.0,-8.0]}"#,
            r#","derivative_of_backward":{"gradient":[2.0]}"#,
            r#","derivative_of_backward":{"error":"ValueError"}"#,
        ] {
            assert!(!judge("0.9.9", wrong, right));
            assert!(!judge("0.9.9", right, wrong));
            assert!(!judge("0.9.7", wrong, right));
        }
    }

    #[test]
    fn the_gradient_at_a_leaf_made_inside_a_checkpoint_must_be_right() {
        let judge = |own_leaf: &str| {
            let route = r#"{"gradient":[2.0,-4.0],"nodes":[]}"#;
            let report: Report = serde_json::from_str(&format!(
                r#"{{"input_sha256":"","torch":"","device":"cpu","cases":[{{"plain":{route},"checkpointed":{route}{own_leaf}}}]}}"#
            ))
            .unwrap();
            check_own_leaf(&[vec![2.0, -4.0]], &report).is_ok()
        };
        assert!(judge(r#","own_leaf":{"gradient":[2.0,-4.0]}"#));
        for wrong in [
            "",
            r#","own_leaf":{"gradient":[0.0,0.0]}"#,
            r#","own_leaf":{"gradient":[2.0,-3.9]}"#,
            r#","own_leaf":{"error":"CheckpointError"}"#,
            r#","own_leaf":{"gradient":[2.0,-4.0],"error":"RuntimeError"}"#,
        ] {
            assert!(!judge(wrong));
        }
    }

    #[test]
    fn an_extra_score_in_a_recomputation_must_be_refused() {
        let ramps = |terms: u32| (0..32 * terms).map(|i| f64::from(i) / 64.0);
        let record = |terms, outcome: &str| {
            let ramps: Vec<f64> = ramps(terms).collect();
            format!(r#"{{"ramps":{ramps:?}{outcome}}}"#)
        };
        let gradient = |terms, change: fn(f64) -> f64| {
            let g: Vec<f64> = ramps(terms).map(|x| change(x.cos())).collect();
            format!(r#","gradient":{g:?}"#)
        };
        let judge = |version: &str, same: [String; 2], extra: [String; 2]| {
            let pair = |[one, two]: [String; 2]| format!("[{},{}]", record(1, &one), record(2, &two));
            let route = r#"{"gradient":[],"nodes":[]}"#;
            let report: Report = serde_json::from_str(&format!(
                r#"{{"input_sha256":"","torch":"","device":"cpu","cases":[{{"plain":{route},"checkpointed":{route},"extra_score":{{"same_passes":{},"extra_in_recomputation":{}}}}}]}}"#,
                pair(same), pair(extra)
            ))
            .unwrap();
            check_extra_score(&report, version).is_ok()
        };
        let both = |change| [gradient(1, change), gradient(2, change)];
        let right = || both(|g| g);
        let wrong = || both(|_| 1.0);
        let raises = |name: &str| [(); 2].map(|()| format!(r#","error":"{name}""#));
        assert!(judge("0.9.9", right(), raises("CheckpointError")));
        assert!(judge("0.9.7", right(), wrong()));
        // A release may not keep the old failure, and an old one may not lose it.
        assert!(!judge("0.9.9", right(), wrong()));
        assert!(!judge("0.9.7", right(), raises("CheckpointError")));
        assert!(!judge("0.9.7", right(), right()));
        assert!(!judge("0.9.9", right(), raises("RuntimeError")));
        // One ramp alone must be refused too, and so must two.
        let [refused, _] = raises("CheckpointError");
        assert!(!judge("0.9.9", right(), [gradient(1, |_| 1.0), refused.clone()]));
        assert!(!judge("0.9.9", right(), [refused.clone(), gradient(2, |_| 1.0)]));
        // Without the extra score the gradient must be right.
        assert!(!judge("0.9.9", raises("CheckpointError"), raises("CheckpointError")));
        assert!(!judge("0.9.9", both(|g| g + 1e-5), raises("CheckpointError")));
        assert!(!judge("0.9.9", [refused, gradient(2, |g| g)], raises("CheckpointError")));
    }

    #[test]
    fn the_plain_route_must_use_both_hand_written_nodes() {
        let route = |nodes: &[&str]| Route {
            gradient: vec![1.0],
            nodes: nodes.iter().map(|n| n.to_string()).collect(),
            derivative_of_backward: None,
        };
        let report = |device: &str, nodes: &[&str]| Report {
            input_sha256: String::new(),
            torch: String::new(),
            device: device.into(),
            cases: vec![Observed {
                plain: route(nodes),
                checkpointed: route(&[]),
                own_leaf: None,
                extra_score: None,
            }],
        };
        let want = [vec![1.0]];
        let worst = |device, nodes: &[&str]| worst_error(&want, &report(device, nodes));
        assert_eq!(worst("cpu", &CPU_NODES).unwrap(), [0.0; 2]);
        assert_eq!(worst("Tesla L4", &CUDA_NODES).unwrap(), [0.0; 2]);
        assert!(worst("cpu", &CPU_NODES[..1]).is_err());
        assert!(worst("cpu", &CUDA_NODES).is_err());
        assert!(worst("Tesla L4", &CPU_NODES).is_err());
        assert!(worst_error(&[], &report("cpu", &CPU_NODES)).is_err());
    }
}
