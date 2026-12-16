//! Independent, binary32 directional checks. See docs/gradient.md for the
//! scope of these diagnostic thresholds and the trace producer's obligations.

use crate::alignment::valid_path;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const PROTOCOL_ID: &str = "directional-f32-v3";
pub const STEPS: [f32; 4] = [1.0 / 256.0, 1.0 / 512.0, 1.0 / 1024.0, 1.0 / 2048.0];
const EPS: f64 = f32::EPSILON as f64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    Unscaled,
    ReferenceLarger,
    EstimateLarger,
}

/// We retain the operands so a changed decision can be located, even if
/// the two distances are identical. The terminal pair is path.last().
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    /// Reference and estimate frame counts before any path padding.
    pub frames: [usize; 2],
    pub bands: usize,
    /// Flat frame-major indices, one per spectrogram.
    pub maxima: [usize; 2],
    pub scale: Scale,
    pub path: Vec<(usize, usize)>,
    pub nonlinear: Vec<u8>,
}

// Use exact IEEE words on the wire. Rounding a JSON number to f32 could
// silently turn a different signed step into a member of the frozen sweep.
mod binary32 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(v.to_bits())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
        u32::deserialize(d).map(f32::from_bits)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    #[serde(rename = "distance_bits", with = "binary32")]
    pub distance: f32,
    pub branch: Branch,
    /// Minimum normalized gap to a competing decision. Zero includes ties.
    pub margin: f64,
}

impl Observation {
    fn checked(self) -> Result<Self, Error> {
        self.validate()?;
        Ok(self)
    }

    fn validate(&self) -> Result<(), Error> {
        if !(0.0..=1.0).contains(&self.distance) {
            return Err(Error::InvalidDistance);
        }
        let branch = &self.branch;
        if !valid_path(branch.frames[0], branch.frames[1], &branch.path)
            || branch
                .frames
                .into_iter()
                .zip(branch.maxima)
                .any(|(frames, peak)| {
                    frames
                        .checked_mul(branch.bands)
                        .is_none_or(|len| peak >= len)
                })
            || branch.nonlinear.is_empty()
            || !self.margin.is_finite()
            || self.margin < 0.0
        {
            return Err(Error::InvalidTrace);
        }
        Ok(())
    }

    fn stable_with(&self, other: &Self) -> bool {
        self.margin > 0.0 && other.margin > 0.0 && self.branch == other.branch
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Protocol,
    SweepInventory,
    ReferenceDigest,
    DirectionDigest,
    GradientDigest,
    SweepInputDigest(usize),
    UpdateInventory,
    EstimateDigest(UpdateStage),
    Shape,
    MissingGradient,
    NonfiniteGradient(usize),
    Leakage(usize),
    InvalidInput(usize),
    InvalidDirection,
    InvalidDistance,
    InvalidTrace,
    Stationary,
}

/// Check one VJP seeded by a single output channel. The input is a flat
/// contiguous logical [B, C, T] vector, regardless of storage strides.
pub fn owned_vjp(
    gradient: Option<&[f32]>,
    samples: usize,
    owned: Range<usize>,
) -> Result<&[f32], Error> {
    let g = gradient.ok_or(Error::MissingGradient)?;
    if g.len() != samples || owned.is_empty() || owned.end > samples {
        return Err(Error::Shape);
    }
    for (i, &v) in g.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonfiniteGradient(i));
        }
        if !owned.contains(&i) && v != 0.0 {
            return Err(Error::Leakage(i));
        }
    }
    Ok(&g[owned])
}

/// Rademacher direction from the high bit of each SplitMix64 word.
pub fn seeded_direction(len: usize, mut seed: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            if (z ^ (z >> 31)) >> 63 == 0 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

#[derive(Debug)]
pub struct Difference {
    pub h: f32,
    pub minus: Observation,
    pub plus: Observation,
    pub slope: f64,
    /// Forward minus backward slope, both anchored at the original score,
    /// minus the linear asymmetry predicted from the rounded displacements.
    pub one_sided_gap: f64,
    pub projection: f64,
    /// Predicted distance changes on the two rounded displacements, minus then plus.
    pub projected_changes: [f64; 2],
    pub budget: f64,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    Agreement,
    BranchUnstable,
    Unresolved,
    Mismatch,
}

#[derive(Debug)]
pub struct Probe {
    pub protocol: &'static str,
    pub original: Observation,
    pub differences: Vec<Difference>,
    pub verdict: Verdict,
}

fn valid_input(x: &[f32]) -> Result<(), Error> {
    if let Some(i) = x.iter().position(|v| !(-1.0..=1.0).contains(v)) {
        return Err(Error::InvalidInput(i));
    }
    Ok(())
}

/// Evaluate an estimate channel in its original context. The caller freezes
/// the reference, all other estimates and a unit-infinity-norm direction.
/// The gradient must come from that same unperturbed public forward call.
pub fn probe(
    x: &[f32],
    direction: &[f32],
    gradient: &[f32],
    require_signal: bool,
    mut evaluate: impl FnMut(&[f32]) -> Result<Observation, Error>,
) -> Result<Probe, Error> {
    valid_input(x)?;
    let g = owned_vjp(Some(gradient), x.len(), 0..x.len())?;
    if x.len() != direction.len()
        || direction.iter().any(|v| !(-1.0..=1.0).contains(v))
        || !direction.iter().any(|v| v.abs() == 1.0)
    {
        return Err(Error::InvalidDirection);
    }
    let original = evaluate(x)?.checked()?;
    let mut differences = Vec::with_capacity(STEPS.len());
    for h in STEPS {
        let offset = |step: f32| -> Vec<f32> {
            x.iter()
                .zip(direction)
                .map(|(&v, &d)| v + step * d)
                .collect()
        };
        let a = offset(-h);
        let b = offset(h);
        valid_input(&a)?;
        valid_input(&b)?;
        let minus = evaluate(&a)?.checked()?;
        let plus = evaluate(&b)?.checked()?;
        let span = 2.0 * f64::from(h);
        let slope = (f64::from(plus.distance) - f64::from(minus.distance)) / span;
        let center = f64::from(original.distance);
        // Project onto the chord actually representable in binary32.
        let projection = g
            .iter()
            .zip(a.iter().zip(&b))
            .map(|(&v, (&l, &r))| f64::from(v) * (f64::from(r) - f64::from(l)))
            .sum::<f64>()
            / span;
        // Rounding at x can give unequal displacements on the two sides.
        let projected_changes = [&a, &b].map(|shifted| {
            g.iter()
                .zip(x)
                .zip(shifted)
                .map(|((&v, &base), &y)| f64::from(v) * (f64::from(y) - f64::from(base)))
                .sum()
        });
        let one_sided_gap = ((f64::from(plus.distance) - center)
            - (center - f64::from(minus.distance))
            - (projected_changes[1] + projected_changes[0]))
            / f64::from(h);
        differences.push(Difference {
            h,
            minus,
            plus,
            slope,
            one_sided_gap,
            projection,
            projected_changes,
            budget: 2.0 * EPS / f64::from(h) + 0.005 * slope.abs(),
        });
    }
    let fine = &differences[STEPS.len() - 2..];
    // A kink can cancel in every centered difference. Extrapolate the
    // one-sided gap to cancel the term proportional to h from curvature.
    let gap = 2.0 * fine[1].one_sided_gap - fine[0].one_sided_gap;
    let gap_budget = 2.0 * (2.0 * fine[1].budget + fine[0].budget);
    // Binary32 rounding can also change the effective chord between 2h and h.
    let slope_change =
        (fine[0].slope - fine[1].slope) - (fine[0].projection - fine[1].projection);
    let verdict = if differences
        .iter()
        .any(|d| !original.stable_with(&d.minus) || !original.stable_with(&d.plus))
    {
        Verdict::BranchUnstable
    } else if !(slope_change.abs() <= fine[0].budget + fine[1].budget)
        || !(gap.abs() <= gap_budget)
        || (require_signal && fine.iter().any(|d| !(d.slope.abs() > 4.0 * d.budget)))
    {
        Verdict::Unresolved
    } else if fine
        .iter()
        .any(|d| !((d.projection - d.slope).abs() <= d.budget))
    {
        Verdict::Mismatch
    } else {
        Verdict::Agreement
    };
    Ok(Probe {
        protocol: PROTOCOL_ID,
        original,
        differences,
        verdict,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectionalScore {
    /// Positive zero for the original, then a signed step for each side.
    #[serde(rename = "offset_bits", with = "binary32")]
    pub offset: f32,
    pub estimate_sha256: String,
    pub observation: Observation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedSweep {
    pub protocol: String,
    pub reference_sha256: String,
    pub direction_sha256: String,
    pub gradient_sha256: String,
    pub rows: Vec<DirectionalScore>,
}

/// Replay one supplied channel. The verifier supplies the frozen pair,
/// direction and nonzero requirement. The adapter supplies observations
/// and the actual VJP, never a precomputed projection or error budget.
pub fn replay_probe(
    reference: &[f32],
    x: &[f32],
    direction: &[f32],
    gradient: &[f32],
    require_signal: bool,
    sweep: &RecordedSweep,
) -> Result<Probe, Error> {
    if sweep.protocol != PROTOCOL_ID {
        return Err(Error::Protocol);
    }
    let offsets = std::iter::once(0.0_f32).chain(STEPS.into_iter().flat_map(|h| [-h, h]));
    if !sweep
        .rows
        .iter()
        .map(|r| r.offset.to_bits())
        .eq(offsets.map(f32::to_bits))
    {
        return Err(Error::SweepInventory);
    }
    if reference.len() != x.len() {
        return Err(Error::Shape);
    }
    valid_input(reference)?;
    if sweep.reference_sha256 != sample_digest(reference) {
        return Err(Error::ReferenceDigest);
    }
    if sweep.direction_sha256 != sample_digest(direction) {
        return Err(Error::DirectionDigest);
    }
    if sweep.gradient_sha256 != sample_digest(gradient) {
        return Err(Error::GradientDigest);
    }
    let mut rows = sweep.rows.iter().enumerate();
    probe(x, direction, gradient, require_signal, |input| {
        let (i, row) = rows.next().ok_or(Error::SweepInventory)?;
        if row.estimate_sha256 != sample_digest(input) {
            return Err(Error::SweepInputDigest(i));
        }
        Ok(row.observation.clone())
    })
}

#[derive(Debug)]
pub struct Update {
    pub protocol: &'static str,
    pub original: Observation,
    pub control: Observation,
    pub updated: Observation,
    pub estimate: Vec<f32>,
    pub start_sha256: String,
    pub updated_sha256: String,
    pub start_peak: f32,
    pub end_peak: f32,
    pub peak_step: f32,
}

impl Update {
    pub fn decreased(&self) -> bool {
        self.protocol == PROTOCOL_ID
            && self.peak_step > 0.0
            && self.original.stable_with(&self.control)
            && self.original.stable_with(&self.updated)
            && self.original.distance.to_bits() == self.control.distance.to_bits()
            && f64::from(self.original.distance) - f64::from(self.updated.distance) > 8.0 * EPS
    }
}

fn sample_digest(x: &[f32]) -> String {
    let mut digest = Sha256::new();
    for v in x {
        digest.update(v.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn peak_amplitude(x: &[f32]) -> f32 {
    x.iter().map(|v| v.abs()).fold(0.0, f32::max)
}

/// One projected step and a fresh no-update replay. No line search.
pub fn descent(
    x: &[f32],
    gradient: &[f32],
    mut evaluate: impl FnMut(&[f32]) -> Result<Observation, Error>,
) -> Result<Update, Error> {
    valid_input(x)?;
    let g = owned_vjp(Some(gradient), x.len(), 0..x.len())?;
    let peak = peak_amplitude(g);
    if peak == 0.0 {
        return Err(Error::Stationary);
    }
    let estimate: Vec<_> = x
        .iter()
        .zip(g)
        .map(|(&v, &grad)| (v - (grad / peak) / 512.0).clamp(-1.0, 1.0))
        .collect();
    Ok(Update {
        protocol: PROTOCOL_ID,
        original: evaluate(x)?.checked()?,
        control: evaluate(x)?.checked()?,
        updated: evaluate(&estimate)?.checked()?,
        start_sha256: sample_digest(x),
        updated_sha256: sample_digest(&estimate),
        start_peak: peak_amplitude(x),
        end_peak: peak_amplitude(&estimate),
        peak_step: x
            .iter()
            .zip(&estimate)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max),
        estimate,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateStage {
    Original,
    NoUpdate,
    Updated,
}

#[derive(Debug, Clone)]
pub struct RecordedScore {
    pub stage: UpdateStage,
    pub estimate_sha256: String,
    pub observation: Observation,
}

/// Reconstruct the prescribed update from the frozen input and submitted
/// gradient. Accept only the three ordered measurements, never a claimed
/// decrease. Call Update::decreased on the returned observations.
pub fn replay_descent(
    protocol: &str,
    x: &[f32],
    gradient: &[f32],
    rows: &[RecordedScore],
) -> Result<Update, Error> {
    use UpdateStage::{NoUpdate, Original, Updated};
    if protocol != PROTOCOL_ID {
        return Err(Error::Protocol);
    }
    if !rows
        .iter()
        .map(|row| row.stage)
        .eq([Original, NoUpdate, Updated])
    {
        return Err(Error::UpdateInventory);
    }
    let mut observations = rows.iter();
    let result = descent(x, gradient, |_| {
        Ok(observations
            .next()
            .ok_or(Error::UpdateInventory)?
            .observation
            .clone())
    })?;
    for row in rows {
        let expected = match row.stage {
            Original | NoUpdate => &result.start_sha256,
            Updated => &result.updated_sha256,
        };
        if &row.estimate_sha256 != expected {
            return Err(Error::EstimateDigest(row.stage));
        }
    }
    Ok(result)
}

#[derive(Debug)]
pub struct Conditioning {
    pub samples: usize,
    pub zeros: usize,
    pub nonfinite: usize,
    /// (L2, infinity). Undefined if any component is nonfinite.
    pub norms: Option<(f64, f64)>,
}

pub fn conditioning(g: &[f32]) -> Result<Conditioning, Error> {
    if g.is_empty() {
        return Err(Error::Shape);
    }
    let nonfinite = g.iter().filter(|v| !v.is_finite()).count();
    let norms = (nonfinite == 0).then(|| {
        let sum = g.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        let peak = g.iter().map(|&v| f64::from(v).abs()).fold(0.0, f64::max);
        (sum.sqrt(), peak)
    });
    Ok(Conditioning {
        samples: g.len(),
        zeros: g.iter().filter(|&&v| v == 0.0).count(),
        nonfinite,
        norms,
    })
}

#[derive(Debug)]
pub struct Residual {
    pub l2: f64,
    pub peak: f64,
    pub first_worst: usize,
}

/// Compare two already paired cases. A changed branch has no stable residual.
pub fn residual(
    a: (&Observation, &[f32]),
    b: (&Observation, &[f32]),
) -> Result<Option<Residual>, Error> {
    a.0.validate()?;
    b.0.validate()?;
    let n = a.1.len();
    let left = owned_vjp(Some(a.1), n, 0..n)?;
    let right = owned_vjp(Some(b.1), n, 0..n)?;
    if !a.0.stable_with(b.0) {
        return Ok(None);
    }
    let mut sum = 0.0;
    let mut peak = 0.0;
    let mut first_worst = 0;
    for (i, (&x, &y)) in left.iter().zip(right).enumerate() {
        let error = (f64::from(x) - f64::from(y)).abs();
        if error > peak {
            peak = error;
            first_worst = i;
        }
        sum += error * error;
    }
    Ok(Some(Residual {
        l2: sum.sqrt(),
        peak,
        first_worst,
    }))
}
