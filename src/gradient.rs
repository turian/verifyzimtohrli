//! Independent, binary32 directional checks. See docs/gradient.md for the
//! scope of these diagnostic thresholds and the trace producer's obligations.

use crate::alignment::valid_path;
use crate::hex::to_hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::ops::Range;

pub const PROTOCOL_ID: &str = "directional-f32-v4";
pub const STEPS: [f32; 4] = [1.0 / 256.0, 1.0 / 512.0, 1.0 / 1024.0, 1.0 / 2048.0];
const EPS: f64 = f32::EPSILON as f64;
const ACC_LIMBS: usize = 11;
const ACC_MIN_EXP: i32 = -298;
const MAX_DESCENT_STEP: f32 = 1.0 / 512.0 + f32::EPSILON;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExactSum {
    /// Two's-complement integer representing exact value * 2^(-ACC_MIN_EXP).
    limbs: [u64; ACC_LIMBS],
    overflow: bool,
}

impl ExactSum {
    const ZERO: Self = Self {
        limbs: [0; ACC_LIMBS],
        overflow: false,
    };

    fn add_shifted(&mut self, mag: u64, bit_offset: usize, negative: bool) {
        if mag == 0 || self.overflow {
            return;
        }
        let mag_bits = 64 - mag.leading_zeros() as usize;
        if bit_offset.saturating_add(mag_bits) >= ACC_LIMBS * 64 {
            self.overflow = true;
            return;
        }
        let word = bit_offset / 64;
        let shift = bit_offset % 64;
        let lo = mag << shift;
        let hi = if shift == 0 { 0 } else { mag >> (64 - shift) };
        let before_neg = (self.limbs[ACC_LIMBS - 1] >> 63) != 0;
        if !negative {
            let (sum, mut carry) = self.limbs[word].overflowing_add(lo);
            self.limbs[word] = sum;
            let mut i = word + 1;
            if hi != 0 {
                let (s1, c1) = self.limbs[i].overflowing_add(hi);
                let (s2, c2) = s1.overflowing_add(u64::from(carry));
                self.limbs[i] = s2;
                carry = c1 || c2;
                i += 1;
            }
            while carry && i < ACC_LIMBS {
                let (s, c) = self.limbs[i].overflowing_add(1);
                self.limbs[i] = s;
                carry = c;
                i += 1;
            }
        } else {
            let (diff, mut borrow) = self.limbs[word].overflowing_sub(lo);
            self.limbs[word] = diff;
            let mut i = word + 1;
            if hi != 0 {
                let (d1, b1) = self.limbs[i].overflowing_sub(hi);
                let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
                self.limbs[i] = d2;
                borrow = b1 || b2;
                i += 1;
            }
            while borrow && i < ACC_LIMBS {
                let (d, b) = self.limbs[i].overflowing_sub(1);
                self.limbs[i] = d;
                borrow = b;
                i += 1;
            }
        }
        let after_neg = (self.limbs[ACC_LIMBS - 1] >> 63) != 0;
        if before_neg == negative && after_neg != before_neg {
            self.overflow = true;
        }
    }

    fn add_f32_product(&mut self, a: f32, b: f32, negate: bool) {
        if self.overflow || !a.is_finite() || !b.is_finite() {
            self.overflow = true;
            return;
        }
        if a == 0.0 || b == 0.0 {
            return;
        }
        let (neg_a, sig_a, exp_a) = decode_f32(a);
        let (neg_b, sig_b, exp_b) = decode_f32(b);
        let prod = sig_a * sig_b;
        let prod_exp = exp_a + exp_b;
        if prod_exp < ACC_MIN_EXP {
            self.overflow = true;
            return;
        }
        let bit_offset = (prod_exp - ACC_MIN_EXP) as usize;
        self.add_shifted(prod, bit_offset, neg_a ^ neg_b ^ negate);
    }

    fn add_f64(&mut self, v: f64) -> bool {
        if self.overflow || !v.is_finite() {
            self.overflow = true;
            return false;
        }
        if v == 0.0 {
            return true;
        }
        let bits = v.to_bits();
        let neg = (bits >> 63) != 0;
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut sig, mut exp) = if raw_exp == 0 {
            (frac, -1074)
        } else {
            ((1u64 << 52) | frac, raw_exp - 1075)
        };
        let tz = sig.trailing_zeros();
        sig >>= tz;
        exp += tz as i32;
        if exp < ACC_MIN_EXP {
            self.overflow = true;
            return false;
        }
        let bit_offset = (exp - ACC_MIN_EXP) as usize;
        self.add_shifted(sig, bit_offset, neg);
        !self.overflow
    }

    fn magnitude(&self) -> (bool, [u64; ACC_LIMBS]) {
        let neg = (self.limbs[ACC_LIMBS - 1] >> 63) != 0;
        if !neg {
            return (false, self.limbs);
        }
        let mut out = [0u64; ACC_LIMBS];
        let mut carry = true;
        for i in 0..ACC_LIMBS {
            let (v, c) = (!self.limbs[i]).overflowing_add(u64::from(carry));
            out[i] = v;
            carry = c;
        }
        (true, out)
    }

    /// Round exact value * 2^exp_shift to binary64 (round-to-nearest-ties-to-even).
    /// Returns None on overflow or if the scaled result leaves normal binary64 range.
    fn to_f64_scaled(&self, exp_shift: i32) -> Option<f64> {
        if self.overflow {
            return None;
        }
        let (neg, mag) = self.magnitude();
        let Some(top_word) = (0..ACC_LIMBS).rev().find(|&i| mag[i] != 0) else {
            return Some(0.0);
        };
        let top_bit = top_word * 64 + (63 - mag[top_word].leading_zeros() as usize);
        let mut exp = (top_bit as i32)
            .checked_add(ACC_MIN_EXP)?
            .checked_add(exp_shift)?;
        let sig = if top_bit <= 52 {
            mag[0] << (52 - top_bit)
        } else {
            let drop = top_bit - 52;
            let mut s = extract_53_bits(&mag, drop);
            let round_bit = get_bit(&mag, drop - 1);
            let sticky = any_bit_below(&mag, drop - 1);
            if round_bit && (sticky || (s & 1) == 1) {
                s += 1;
                if s == (1u64 << 53) {
                    s >>= 1;
                    exp = exp.checked_add(1)?;
                }
            }
            s
        };
        if !(-1022..=1023).contains(&exp) {
            return None;
        }
        let biased_exp = (exp + 1023) as u64;
        let sign = if neg { 1u64 << 63 } else { 0 };
        let frac = sig & ((1u64 << 52) - 1);
        Some(f64::from_bits(sign | (biased_exp << 52) | frac))
    }
}

fn decode_f32(v: f32) -> (bool, u64, i32) {
    let bits = v.to_bits();
    let neg = (bits >> 31) != 0;
    let raw_exp = ((bits >> 23) & 0xff) as i32;
    let frac = u64::from(bits & 0x7f_ffff);
    if raw_exp == 0 {
        (neg, frac, -149)
    } else {
        (neg, (1u64 << 23) | frac, raw_exp - 150)
    }
}

fn get_bit(limbs: &[u64; ACC_LIMBS], bit: usize) -> bool {
    (limbs[bit / 64] >> (bit % 64)) & 1 != 0
}

fn any_bit_below(limbs: &[u64; ACC_LIMBS], count: usize) -> bool {
    let full_words = count / 64;
    let rem_bits = count % 64;
    if limbs[..full_words].iter().any(|&w| w != 0) {
        return true;
    }
    rem_bits > 0 && (limbs[full_words] & ((1u64 << rem_bits) - 1)) != 0
}

fn extract_53_bits(limbs: &[u64; ACC_LIMBS], start: usize) -> u64 {
    let word = start / 64;
    let shift = start % 64;
    let mut val = limbs[word] >> shift;
    if shift > 11 {
        val |= limbs[word + 1] << (64 - shift);
    }
    val & ((1u64 << 53) - 1)
}

fn cmp_unsigned(a: &[u64; ACC_LIMBS], b: &[u64; ACC_LIMBS]) -> Ordering {
    for i in (0..ACC_LIMBS).rev() {
        match a[i].cmp(&b[i]) {
            Ordering::Equal => continue,
            ord => return ord,
        }
    }
    Ordering::Equal
}

fn power_of_two_exp(v: f64) -> Option<i32> {
    if !v.is_finite() || v <= 0.0 {
        return None;
    }
    let bits = v.to_bits();
    let frac = bits & ((1u64 << 52) - 1);
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if frac != 0 || raw_exp == 0 {
        return None;
    }
    Some(raw_exp - 1023)
}

fn exact_dot_diff(g: &[f32], right: &[f32], left: &[f32]) -> ExactSum {
    let mut acc = ExactSum::ZERO;
    for (&v, (&r, &l)) in g.iter().zip(right.iter().zip(left)) {
        // This only saves time: a zero product adds nothing and equal products cancel exactly.
        if v == 0.0 || r == l {
            continue;
        }
        acc.add_f32_product(v, r, false);
        acc.add_f32_product(v, l, true);
    }
    acc
}

/// Whether `shifted` is exactly `x + step * d`, with no binary32 rounding.
fn exact_step(x: &[f32], d: &[f32], step: f32, shifted: &[f32]) -> bool {
    x.iter().zip(d).zip(shifted).all(|((&v, &d), &s)| {
        let mut rest = ExactSum::ZERO;
        rest.add_f32_product(s, 1.0, false);
        rest.add_f32_product(v, 1.0, true);
        rest.add_f32_product(step, d, true);
        rest.limbs == ExactSum::ZERO.limbs
    })
}

fn within_budget(projection_num: ExactSum, span: f64, slope: f64, budget: f64) -> Option<bool> {
    if projection_num.overflow
        || power_of_two_exp(span).is_none()
        || !slope.is_finite()
        || !budget.is_finite()
        || budget < 0.0
    {
        return None;
    }
    let mut diff = projection_num;
    if !diff.add_f64(-(slope * span)) {
        return None;
    }
    let mut limit = ExactSum::ZERO;
    if !limit.add_f64(budget * span) {
        return None;
    }
    Some(cmp_unsigned(&diff.magnitude().1, &limit.magnitude().1) != Ordering::Greater)
}

/// The centered slope between two distances a step `h` either side, and the
/// error we allow it.
fn centered_slope(minus: f32, plus: f32, h: f32) -> (f64, f64) {
    let slope = (f64::from(plus) - f64::from(minus)) / (2.0 * f64::from(h));
    (slope, 2.0 * EPS / f64::from(h) + 0.005 * slope.abs())
}

fn classify_verdict(
    original: &Observation,
    differences: &[Difference],
    fine: &[Difference],
    fine_agreements: &[Option<bool>],
    gap: f64,
    gap_budget: f64,
    require_signal: bool,
) -> Verdict {
    if differences
        .iter()
        .any(|d| !original.stable_with(&d.minus) || !original.stable_with(&d.plus))
    {
        Verdict::BranchUnstable
    } else if !((fine[0].slope - fine[1].slope).abs() <= fine[0].budget + fine[1].budget)
        || !(gap.abs() <= gap_budget)
        || (require_signal && fine.iter().any(|d| !(d.slope.abs() > 4.0 * d.budget)))
        || fine_agreements.iter().any(Option::is_none)
    {
        Verdict::Unresolved
    } else if fine_agreements.iter().any(|&ok| ok == Some(false)) {
        Verdict::Mismatch
    } else {
        Verdict::Agreement
    }
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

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
    /// Minimum normalized gap to a competing decision. Zero includes ties, which
    /// a producer writes as +0.0. Validation rejects -0.0 as an invalid trace.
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
            || self.margin.is_sign_negative()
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
    /// Forward minus backward slope, both anchored at the original score.
    pub one_sided_gap: f64,
    pub projection: f64,
    /// Predicted distance changes on the two rounded displacements, minus then plus.
    pub projected_changes: [f64; 2],
    pub budget: f64,
    /// Both perturbed inputs are exactly x plus or minus h times the direction.
    pub exact: bool,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    Agreement,
    BranchUnstable,
    Unresolved,
    Mismatch,
    /// A small step was rounded, so the gap and slopes cannot tell a kink from
    /// rounding. This is not evidence for or against the gradient.
    InexactDisplacement,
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
    let mut step_agreements = Vec::with_capacity(STEPS.len());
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
        let exact = exact_step(x, direction, -h, &a) && exact_step(x, direction, h, &b);
        let minus = evaluate(&a)?.checked()?;
        let plus = evaluate(&b)?.checked()?;
        let span = 2.0 * f64::from(h);
        let (slope, budget) = centered_slope(minus.distance, plus.distance, h);
        let center = f64::from(original.distance);
        let one_sided_gap = ((f64::from(plus.distance) - center)
            - (center - f64::from(minus.distance)))
            / f64::from(h);
        // Project onto the chord actually representable in binary32 using exact
        // dyadic accumulation over the exact binary32 products g_i * r_i - g_i * l_i.
        let projection_num = exact_dot_diff(g, &b, &a);
        let projection_opt =
            power_of_two_exp(span).and_then(|span_exp| projection_num.to_f64_scaled(-span_exp));
        // Rounding at x can give unequal displacements on the two sides.
        let projected_change_opts =
            [&a, &b].map(|shifted| exact_dot_diff(g, shifted, x).to_f64_scaled(0));
        let certified_agreement = match (projection_opt, projected_change_opts) {
            (Some(_), [Some(_), Some(_)]) => within_budget(projection_num, span, slope, budget),
            _ => None,
        };
        let projection = projection_opt.unwrap_or(f64::NAN);
        let projected_changes = projected_change_opts.map(|v| v.unwrap_or(f64::NAN));
        step_agreements.push(certified_agreement);
        differences.push(Difference {
            h,
            minus,
            plus,
            slope,
            one_sided_gap,
            projection,
            projected_changes,
            budget,
            exact,
        });
    }
    // The last two of four steps. Here `len / 2` happens to be the same index.
    let fine = &differences[STEPS.len() - 2..];
    let fine_agreements = &step_agreements[STEPS.len() - 2..];
    // A kink can cancel in every centered difference. Extrapolate the
    // one-sided gap to cancel the term proportional to h from curvature.
    let gap = 2.0 * fine[1].one_sided_gap - fine[0].one_sided_gap;
    let gap_budget = 2.0 * (2.0 * fine[1].budget + fine[0].budget);
    let mut verdict = classify_verdict(
        &original,
        &differences,
        fine,
        fine_agreements,
        gap,
        gap_budget,
        require_signal,
    );
    // Rounded steps add a linear term to the gap that can cancel a real kink, so
    // neither agreement nor a mismatch means anything. Removing the term would
    // need the gradient we are checking. Only the two smallest steps are gated.
    if verdict != Verdict::BranchUnstable && !fine.iter().all(|d| d.exact) {
        verdict = Verdict::InexactDisplacement;
    }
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
            && self.peak_step.is_finite()
            && self.peak_step > 0.0
            && self.peak_step <= MAX_DESCENT_STEP
            && (0.0..=1.0).contains(&self.start_peak)
            && !self.start_peak.is_sign_negative()
            && (0.0..=1.0).contains(&self.end_peak)
            && !self.end_peak.is_sign_negative()
            && !self.estimate.is_empty()
            && valid_input(&self.estimate).is_ok()
            && self.end_peak.to_bits() == peak_amplitude(&self.estimate).to_bits()
            && is_sha256_hex(&self.start_sha256)
            && self.updated_sha256 == sample_digest(&self.estimate)
            && self.start_sha256 != self.updated_sha256
            && self.original.validate().is_ok()
            && self.control.validate().is_ok()
            && self.updated.validate().is_ok()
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
    to_hex(digest.finalize())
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

#[cfg(kani)]
#[path = "proofs/gradient.rs"]
mod proofs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_sum_can_leave_the_normal_binary64_range_after_scaling() {
        let mut one = ExactSum::ZERO;
        one.add_f32_product(1.0, 1.0, false);
        assert!(!one.overflow);
        assert_eq!(one.to_f64_scaled(-1022), Some(f64::MIN_POSITIVE));
        assert_eq!(one.to_f64_scaled(-1023), None);
        assert_eq!(one.to_f64_scaled(1024), None);
        assert_eq!(one.to_f64_scaled(1023), Some(2.0_f64.powi(1023)));
    }

    #[test]
    fn exact_sum_handles_subnormal_products_and_ties_to_even() {
        let mut sub = ExactSum::ZERO;
        let tiny = f32::from_bits(1);
        sub.add_f32_product(tiny, tiny, false);
        assert_eq!(sub.to_f64_scaled(0), Some(2.0_f64.powi(-298)));
        sub.add_f32_product(tiny, tiny, true);
        assert_eq!(sub.to_f64_scaled(0), Some(0.0));

        // 2^53 + 1 ties halfway to even (2^53); 2^53 + 3 ties halfway to even (2^53 + 4).
        let mut even_tie = ExactSum::ZERO;
        even_tie.add_f64(2.0_f64.powi(53));
        even_tie.add_f64(1.0);
        assert_eq!(even_tie.to_f64_scaled(0), Some(2.0_f64.powi(53)));

        let mut odd_tie = ExactSum::ZERO;
        odd_tie.add_f64(2.0_f64.powi(53) + 2.0);
        odd_tie.add_f64(1.0);
        assert_eq!(odd_tie.to_f64_scaled(0), Some(2.0_f64.powi(53) + 4.0));

        // 2^54 - 1 rounds up and carries into the next binary64 exponent (2^54).
        let mut carry = ExactSum::ZERO;
        carry.add_f64(2.0_f64.powi(54));
        carry.add_f64(-1.0);
        assert_eq!(carry.to_f64_scaled(0), Some(2.0_f64.powi(54)));

        // Negative tie-to-even mirrors positive rounding.
        let mut neg_odd_tie = ExactSum::ZERO;
        neg_odd_tie.add_f64(-(2.0_f64.powi(53) + 2.0));
        neg_odd_tie.add_f64(-1.0);
        assert_eq!(neg_odd_tie.to_f64_scaled(0), Some(-(2.0_f64.powi(53) + 4.0)));
    }

    // Signed 128-bit sums and Rust's integer-to-binary64 rounding share no code
    // with ExactSum. Running totals change sign, so carries and borrows cross limbs.
    #[test]
    fn exact_sum_matches_wide_integers_across_limbs_and_signs() {
        let mut state = 0_u64;
        let mut next = || {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        let scaled = |n: i64, exp: i32| n as f64 * 2.0_f64.powi(exp);
        for base in (ACC_MIN_EXP..=109).step_by(37) {
            for _ in 0..64 {
                let (mut sum, mut total) = (ExactSum::ZERO, 0_i128);
                for _ in 0..8 {
                    let shift = (next() % 61) as i32;
                    // Signed 24-bit factors for a product, or one signed 53-bit term.
                    let (a, b) = ((next() as i64) >> 40, (next() as i64) >> 40);
                    let negate = next() % 2 == 0;
                    let low = (base + shift).div_euclid(2);
                    sum.add_f32_product(
                        scaled(a, low) as f32,
                        scaled(b, base + shift - low) as f32,
                        negate,
                    );
                    let product = (i128::from(a) * i128::from(b)) << shift;
                    total += if negate { -product } else { product };
                    assert_eq!(sum.to_f64_scaled(-base), Some(total as f64));
                    let wide = (next() as i64) >> 11;
                    assert!(sum.add_f64(scaled(wide, base + shift)));
                    total += i128::from(wide) << shift;
                    assert_eq!(sum.to_f64_scaled(-base), Some(total as f64));
                }
            }
        }
        // Cover every leading-bit position near the 53-bit rounding boundary.
        for bit in 0..=62 {
            for sign in [-1_i64, 1] {
                let mut sum = ExactSum::ZERO;
                assert!(sum.add_f64(scaled(sign << bit, ACC_MIN_EXP)));
                assert!(sum.add_f64(scaled(sign, ACC_MIN_EXP)));
                let expected = ((sign << bit) + sign) as f64;
                assert_eq!(sum.to_f64_scaled(-ACC_MIN_EXP), Some(expected));
            }
        }
    }

    #[test]
    fn exact_budget_check_rejects_sub_ulp_excess_and_uncertified_returns_unresolved() {
        let span = 2.0_f64.powi(-10);
        let slope = 1.0_f64;
        let budget = 2.0_f64.powi(-14);

        // Exact projection = 1 + 2^-14 + 2^-90 exceeds slope + budget by 2^-90,
        // even though binary64 rounds projection down to 1 + 2^-14.
        let mut over = ExactSum::ZERO;
        assert!(over.add_f64((slope + budget) * span));
        assert!(over.add_f64(2.0_f64.powi(-100)));
        let rounded = over.to_f64_scaled(10).unwrap();
        assert_eq!(rounded, slope + budget);
        assert!((rounded - slope).abs() <= budget);
        assert_eq!(within_budget(over, span, slope, budget), Some(false));

        let mut exact_edge = ExactSum::ZERO;
        assert!(exact_edge.add_f64((slope + budget) * span));
        assert_eq!(within_budget(exact_edge, span, slope, budget), Some(true));

        // Overflow or sub-grid terms cannot certify a verdict and map to Unresolved.
        let mut overflowed = ExactSum::ZERO;
        assert!(!overflowed.add_f64(f64::MAX));
        assert_eq!(overflowed.to_f64_scaled(0), None);
        assert_eq!(within_budget(overflowed, span, slope, budget), None);

        let mut sub_grid = ExactSum::ZERO;
        assert!(!sub_grid.add_f64(2.0_f64.powi(-299)));
        assert_eq!(within_budget(sub_grid, span, slope, budget), None);

        let obs = Observation {
            distance: 0.5,
            branch: Branch {
                frames: [2, 2],
                bands: 1,
                maxima: [0, 0],
                scale: Scale::Unscaled,
                path: vec![(0, 0), (1, 1)],
                nonlinear: vec![1],
            },
            margin: 0.25,
        };
        let step = Difference {
            h: STEPS[3],
            minus: obs.clone(),
            plus: obs.clone(),
            slope: 1.0,
            one_sided_gap: 0.0,
            projection: f64::NAN,
            projected_changes: [0.0, 0.0],
            budget,
            exact: true,
        };
        let fine = [
            Difference {
                h: STEPS[2],
                minus: obs.clone(),
                plus: obs.clone(),
                slope: 1.0,
                one_sided_gap: 0.0,
                projection: 1.0,
                projected_changes: [0.0, 0.0],
                budget,
                exact: true,
            },
            step,
        ];
        assert_eq!(
            classify_verdict(&obs, &fine, &fine, &[Some(true), None], 0.0, budget, true),
            Verdict::Unresolved
        );
        assert_eq!(
            classify_verdict(
                &obs,
                &fine,
                &fine,
                &[Some(true), Some(false)],
                0.0,
                budget,
                true
            ),
            Verdict::Mismatch
        );
        assert_eq!(
            classify_verdict(
                &obs,
                &fine,
                &fine,
                &[Some(true), Some(true)],
                0.0,
                budget,
                true
            ),
            Verdict::Agreement
        );

        // A slope of exactly four budgets is not yet a signal.
        let weak = fine.map(|d| Difference { budget: 0.25, ..d });
        for (required, verdict) in [(true, Verdict::Unresolved), (false, Verdict::Agreement)] {
            let agree = [Some(true), Some(true)];
            assert_eq!(
                classify_verdict(&obs, &weak, &weak, &agree, 0.0, budget, required),
                verdict
            );
        }
    }
}
