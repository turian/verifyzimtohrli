#![forbid(unsafe_code)]
//! Independent Rust closed-form 1st- and 2nd-order autograd oracles, JSON observer
//! verifier CLI, and planted-mistake negative controls for `torchzimtohrli`'s five
//! singular and second-order autograd sites:
//! 1. Analytical DTW local cost derivatives and observed detachment
//!    of an interior cost in the installed alignment trace.
//! 2. Reconstructed NSIM terms using the installed masked square root.
//!    Direct probes cover negative and binary64 subnormal arguments.
//! 3. Reconstructed NSIM floor kink and binary32 final clamp endpoints and neighbors.
//! 4. `_TrailingSum` custom `autograd.Function` (`torchzimtohrli#337`) exact Jacobian,
//!    VJP, JVP, causal isolation under non-finite upstream gradients, zero-Hessian
//!    linearity, and quadratic HVP / `jvp(grad)` symmetry (`_nsim.py`). Also `jvp(jvp)`
//!    through a sum of squares, which releases 0.9.4 and 0.9.5 get wrong.
//! 5. `RescaleToMatchEnergy` (`scale_pair` / `_factors`) `(other / own)^p` at tiny,
//!    subnormal, zero, and tied peaks (`_perceptual.py`), plus `zimtohrli_to_mos` at
//!    `d = 0`, interior, and `d > 1.37` (`functional.py`).
//!
//! Live replay in <https://github.com/turian/verifyzimtohrli/issues/411>.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::process::ExitCode;
use verifyzimtohrli::claim_provenance::{
    FIXED_VERSION, FIXED_WHEEL, PinPolicy, ProvenanceInput, is_lower_hex_64, parse_check_args, resolve_cli_provenance,
    sha256_hex,
};
use verifyzimtohrli::json::{parse_unique_str, record_from_value};

mod audio_zero_gradient;
mod compiled_jacobian;

const RECIPE_SCHEMA: &str = "autograd-edges-recipe-v1";
const OBSERVATION_SCHEMA: &str = "autograd-edges-observation-v1";

const PINNED_VERSION: &str = "0.9.4";
const PINNED_WHEEL_SHA256: &str =
    "3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1";
const PINNED_OBSERVER_SHA256: &str =
    "52a2ac750f482866b8a4b9e058c837414f09cadc097978c0c04ee691778a861e";
#[cfg(test)]
const PINNED_OBSERVER_COMMIT: &str = "cd87c3f6cce86aaaae960f4f4425b67f2b7d10f2";
const PINNED_INSTALLATION_HELPER_SHA256: &str =
    "37378fab58afa182f42a425715e311781dd1d1f54ebcf235986147abe05658bd";
/// The helper that accepts the wheels from 0.9.5 on.
const FIXED_INSTALLATION_HELPER_SHA256: &str =
    "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";
/// Releases whose `_TrailingSum` loses the outer tangent of `jvp(jvp)`, so our probe returns zero.
/// Our observer cannot run on earlier releases. Leave this list alone when the pin moves:
/// every later release must be right.
const NESTED_FORWARD_WRONG: [&str; 2] = ["0.9.4", "0.9.5"];

// Exact pinned model constants matching pinned google/zimtohrli and torchzimtohrli.
/// Exact binary32(0.32264042946823823) = 5413008 / 2^24 (`_alignment.py:_POWER`).
const DTW_POWER: f64 = 0.32264041900634765625;
const DTW_TWO_P: f64 = 2.0 * DTW_POWER; // 0.6452808380126953125 < 1.0

/// NSIM constants (`_nsim.py`).
const NSIM_C1: f64 = 26.426389124321354;
const NSIM_C3: f64 = 1.9522719384622791;
const NSIM_INTENSITY_POWER: f64 = 1.0500187278772866;
const NSIM_STRUCTURE_FLOOR: f64 = 0.6325126087671703; // C_8
const NSIM_STRUCTURE_POWER: f64 = 0.25808223975919764; // P_1

/// RescaleToMatchEnergy exponents rounded to binary32 then widened (`_perceptual.py`).
const SCALE_DOWN: f64 = 0.5828284197882053_f32 as f64;
const SCALE_UP: f64 = 0.6310239126768997_f32 as f64;
const SCALE_MID: f64 = 0.5 * (SCALE_DOWN + SCALE_UP);

/// Approximate MOS logistic constants (`cpp/zimt/mos.h`, `functional.py`).
const MOS_B: f64 = -6.799e-9;
const MOS_C: f64 = 64.87;
const MOS_ZCR: f64 = 1.0 + MOS_B;

// ---------------------------------------------------------------------------
// Provenance and CLI options
// ---------------------------------------------------------------------------

fn check_digest_pair(
    label: &str,
    cli: Option<&str>,
    obs: Option<&str>,
    require_cli: bool,
) -> Result<Option<String>, String> {
    if let Some(c) = cli
        && !is_lower_hex_64(c)
    {
        return Err(format!(
            "invalid {label} (expected 64 lowercase hex): {c:?}"
        ));
    }
    if let Some(o) = obs
        && !is_lower_hex_64(o)
    {
        return Err(format!(
            "invalid {label} in observation JSON (expected 64 lowercase hex): {o:?}"
        ));
    }
    match (cli, obs) {
        (Some(c), Some(o)) if c != o => Err(format!(
            "{label} mismatch between CLI ({c}) and observation JSON ({o})"
        )),
        (Some(c), _) => Ok(Some(c.to_owned())),
        (None, Some(o)) => {
            if require_cli {
                Err(format!(
                    "missing CLI {label} provenance (self-reported JSON {label} alone is rejected under PinnedRelease)"
                ))
            } else {
                Ok(Some(o.to_owned()))
            }
        }
        (None, None) => {
            if require_cli {
                Err(format!("missing CLI {label} provenance"))
            } else {
                Ok(None)
            }
        }
    }
}

fn verify_provenance(
    obs_version: &str,
    obs_wheel_sha256: Option<&str>,
    obs_observer_sha256: Option<&str>,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<(), String> {
    let require_cli = pin_policy == PinPolicy::PinnedRelease;
    let wheel_sha256 = check_digest_pair(
        "wheel_sha256",
        cli.wheel_sha256.as_deref(),
        obs_wheel_sha256,
        require_cli,
    )?;
    let observer_sha256 = check_digest_pair(
        "observer_sha256",
        cli.observer_sha256.as_deref(),
        obs_observer_sha256,
        require_cli,
    )?;
    if let Some(h) = cli.installation_helper_sha256.as_deref()
        && !is_lower_hex_64(h)
    {
        return Err(format!(
            "invalid installation helper sha256 (expected 64 lowercase hex): {h:?}"
        ));
    }

    if pin_policy == PinPolicy::PinnedRelease {
        let (version, pinned_wheel, pinned_helper) = if obs_version == FIXED_VERSION {
            (FIXED_VERSION, FIXED_WHEEL, FIXED_INSTALLATION_HELPER_SHA256)
        } else {
            (PINNED_VERSION, PINNED_WHEEL_SHA256, PINNED_INSTALLATION_HELPER_SHA256)
        };
        if obs_version != version {
            return Err(format!(
                "torchzimtohrli_version mismatch: expected pinned {version:?}, observed {obs_version:?}"
            ));
        }
        let wheel = wheel_sha256
            .as_deref()
            .expect("require_cli guarantees Some(wheel_sha256)");
        if wheel != pinned_wheel {
            return Err(format!(
                "wheel_sha256 mismatch: expected pinned {pinned_wheel}, observed {wheel}"
            ));
        }
        let Some(helper) = cli.installation_helper_sha256.as_deref() else {
            return Err(
                "missing CLI installation helper sha256 provenance (pass --installation-helper, --installation-sha256, or sibling installation.py/verify_wheel.py)"
                    .into(),
            );
        };
        if helper != pinned_helper {
            return Err(format!(
                "installation helper sha256 mismatch: expected pinned {pinned_helper}, observed {helper}"
            ));
        }
        if obs_wheel_sha256.is_none() || obs_observer_sha256.is_none() {
            return Err("missing observation wheel_sha256 or observer_sha256".into());
        }
        if observer_sha256.as_deref() != Some(PINNED_OBSERVER_SHA256) {
            return Err(format!(
                "observer_sha256 mismatch: expected pinned {PINNED_OBSERVER_SHA256}, observed {observer_sha256:?}"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Strict IEEE-754 binary64 observation wire types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct F64Obs {
    value: Option<f64>,
    bits: String,
    kind: String,
}

impl F64Obs {
    fn from_f64(x: f64) -> Self {
        let bits = format!("{:016x}", x.to_bits());
        if x.is_nan() {
            Self {
                value: None,
                bits,
                kind: "nan".into(),
            }
        } else if x.is_infinite() {
            Self {
                value: None,
                bits,
                kind: if x.is_sign_positive() {
                    "+inf".into()
                } else {
                    "-inf".into()
                },
            }
        } else {
            Self {
                value: Some(x),
                bits,
                kind: "finite".into(),
            }
        }
    }

    fn decode(&self, label: &str) -> Result<f64, String> {
        if self.bits.len() != 16
            || !self
                .bits
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(format!(
                "{label}: invalid IEEE-754 hex bits {:?}",
                self.bits
            ));
        }
        let raw = u64::from_str_radix(&self.bits, 16)
            .map_err(|_| format!("{label}: unparseable hex bits {:?}", self.bits))?;
        let val = f64::from_bits(raw);
        match self.kind.as_str() {
            "finite" => {
                let Some(v) = self.value else {
                    return Err(format!("{label}: finite observation missing value"));
                };
                if !val.is_finite() || !v.is_finite() || v.to_bits() != raw {
                    return Err(format!(
                        "{label}: finite value {v:?} disagrees with bits {}",
                        self.bits
                    ));
                }
                Ok(val)
            }
            "+inf" => {
                if self.value.is_some() || !(val.is_infinite() && val.is_sign_positive()) {
                    return Err(format!("{label}: inconsistent +inf observation"));
                }
                Ok(val)
            }
            "-inf" => {
                if self.value.is_some() || !(val.is_infinite() && val.is_sign_negative()) {
                    return Err(format!("{label}: inconsistent -inf observation"));
                }
                Ok(val)
            }
            "nan" => {
                if self.value.is_some() || !val.is_nan() {
                    return Err(format!("{label}: inconsistent nan observation"));
                }
                Ok(val)
            }
            other => Err(format!("{label}: unsupported float kind {other:?}")),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct DtwLocalObs {
    id: String,
    mode: String,
    forward: F64Obs,
    grad1: Vec<F64Obs>,
    hvp_radial: Vec<F64Obs>,
    hvp_tangent: Vec<F64Obs>,
    detached_grad_norm: Option<F64Obs>,
    cost_requires_grad: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct NsimSqrtObs {
    id: String,
    mode: String,
    forward: F64Obs,
    grad1: Vec<F64Obs>,
    rev_over_rev: Vec<F64Obs>,
    functional_hvp: Vec<F64Obs>,
    jvp_of_grad: Vec<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct NsimClampObs {
    id: String,
    region: String,
    forward: F64Obs,
    grad1: F64Obs,
    grad2: F64Obs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MaskedRootObs {
    id: String,
    forward: F64Obs,
    grad1: F64Obs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FinalClampObs {
    id: String,
    forward: F64Obs,
    grad1: F64Obs,
    jvp: F64Obs,
    jacfwd: F64Obs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct TrailingSumObs {
    id: String,
    forward: Vec<F64Obs>,
    vjp: Vec<F64Obs>,
    jvp: Vec<F64Obs>,
    isolated_vjp_prefix: Vec<F64Obs>,
    linear_hvp: Vec<F64Obs>,
    quad_rev_over_rev: Vec<F64Obs>,
    quad_hvp: Vec<F64Obs>,
    quad_vhp: Vec<F64Obs>,
    quad_jvp_of_grad: Vec<F64Obs>,
    squares_jvp_of_grad: F64Obs,
    squares_jvp_of_jvp: F64Obs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct RescaleObs {
    id: String,
    mode: String,
    factor_a: F64Obs,
    factor_b: F64Obs,
    grad_a: Vec<F64Obs>,
    hvp_a: Vec<F64Obs>,
    tie_grad_peak: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MosObs {
    id: String,
    rejected: bool,
    error_type: Option<String>,
    forward: Option<F64Obs>,
    grad1: Option<F64Obs>,
    rev_over_rev: Option<F64Obs>,
    functional_hvp: Option<F64Obs>,
    jvp_of_grad: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "kind")]
enum CaseObs {
    #[serde(rename = "dtw_local_cost")]
    DtwLocal(DtwLocalObs),
    #[serde(rename = "nsim_sqrt_edge")]
    NsimSqrt(NsimSqrtObs),
    #[serde(rename = "nsim_clamp_kink")]
    NsimClamp(NsimClampObs),
    #[serde(rename = "nsim_masked_root")]
    MaskedRoot(MaskedRootObs),
    #[serde(rename = "nsim_final_clamp")]
    FinalClamp(FinalClampObs),
    #[serde(rename = "trailing_sum_second_order")]
    TrailingSum(TrailingSumObs),
    #[serde(rename = "rescale_energy_peaks")]
    Rescale(RescaleObs),
    #[serde(rename = "zimtohrli_to_mos_edge")]
    Mos(MosObs),
}

impl CaseObs {
    fn id(&self) -> &str {
        match self {
            Self::DtwLocal(x) => &x.id,
            Self::NsimSqrt(x) => &x.id,
            Self::NsimClamp(x) => &x.id,
            Self::MaskedRoot(x) => &x.id,
            Self::FinalClamp(x) => &x.id,
            Self::TrailingSum(x) => &x.id,
            Self::Rescale(x) => &x.id,
            Self::Mos(x) => &x.id,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct AutogradEdgesObservation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchzimtohrli_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wheel_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    observer_sha256: Option<String>,
    results: Vec<CaseObs>,
}

// ---------------------------------------------------------------------------
// Independent IEEE-754 binary64 exponent-splitting helpers
// ---------------------------------------------------------------------------

/// Exact IEEE-754 binary64 decomposition `x = m * 2^e` with `|m| in [0.5, 1.0)`.
fn frexp_f64(x: f64) -> (f64, i32) {
    assert!(x.is_finite());
    if x == 0.0 {
        return (0.0, 0);
    }
    let sign = x < 0.0;
    let abs = x.abs();
    let bits = abs.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let (mant_bits, exp) = if raw_exp == 0 {
        let scaled = abs * f64::from_bits((1023u64 + 54) << 52);
        let sbits = scaled.to_bits();
        let sexp = ((sbits >> 52) & 0x7ff) as i32 - 1022 - 54;
        ((sbits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52), sexp)
    } else {
        (
            (bits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52),
            raw_exp - 1022,
        )
    };
    let m = f64::from_bits(mant_bits);
    (if sign { -m } else { m }, exp)
}

/// Exact power-of-two scaling `x * 2^exp` in normal chunks without `0 * inf`.
fn ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    while exp > 1000 {
        x *= f64::from_bits((1023u64 + 1000) << 52);
        exp -= 1000;
    }
    while exp < -1000 {
        x *= f64::from_bits((1023u64 - 1000) << 52);
        exp += 1000;
    }
    let factor = f64::from_bits(((1023 + exp) as u64) << 52);
    x * factor
}

/// Evaluate `x^alpha` for finite `x > 0` without intermediate overflow/underflow
/// by splitting `x = m * 2^e` (`m in [0.5, 1.0)`): `x^alpha = m^alpha * 2^(alpha * e)`.
fn pow_positive_split(x: f64, alpha: f64) -> f64 {
    assert!(x > 0.0 && x.is_finite());
    let (m, e) = frexp_f64(x);
    let prod = alpha * (e as f64);
    let k = prod.floor() as i32;
    let frac = prod - (k as f64);
    let mant = m.powf(alpha) * 2.0_f64.powf(frac);
    ldexp_f64(mant, k)
}

/// Evaluate `(num / den)` using exponent splitting so subnormal/extreme scales cancel cleanly.
fn ratio_split(num: f64, den: f64) -> f64 {
    assert!(num.is_finite() && den.is_finite() && den != 0.0);
    if num == 0.0 {
        return 0.0;
    }
    let (mn, en) = frexp_f64(num);
    let (md, ed) = frexp_f64(den);
    ldexp_f64(mn / md, en - ed)
}

/// Norm `||d||_2` using max-component exponent scaling to prevent underflow/overflow
/// down to binary64 subnormals.
fn norm2_scaled(d: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in d {
        // A lone NaN among zeros would otherwise take the zero-norm shortcut.
        assert!(x.is_finite(), "norm2_scaled requires finite components");
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let (_, e) = frexp_f64(max_abs);
    let mut sum_sq = 0.0_f64;
    for &x in d {
        let s = ldexp_f64(x, -e);
        sum_sq += s * s;
    }
    ldexp_f64(sum_sq.sqrt(), e)
}

// ---------------------------------------------------------------------------
// Site 1: DTW local cost ||a_i - b_j||_2^(2p) (2p ~= 0.645 < 1)
// ---------------------------------------------------------------------------

/// Closed-form forward, 1st-order gradient, and 2nd-order HVP along `v` for
/// `f(d) = ||d||_2^(2p)` at `d != 0`, evaluated with exponent splitting.
fn dtw_local_cost_derivs(d: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    assert_eq!(d.len(), v.len());
    let r = norm2_scaled(d);
    assert!(r > 0.0, "dtw_local_cost_derivs requires nonzero d");
    let u: Vec<f64> = d.iter().map(|&x| ratio_split(x, r)).collect();
    let f = pow_positive_split(r, DTW_TWO_P);
    let grad_scale = DTW_TWO_P * pow_positive_split(r, DTW_TWO_P - 1.0);
    let grad: Vec<f64> = u.iter().map(|&ui| grad_scale * ui).collect();

    let hess_scale = DTW_TWO_P * pow_positive_split(r, DTW_TWO_P - 2.0);
    let uv: f64 = u.iter().zip(v).map(|(&ui, &vi)| ui * vi).sum();
    let hvp: Vec<f64> = u
        .iter()
        .zip(v)
        .map(|(&ui, &vi)| hess_scale * (vi + (DTW_TWO_P - 2.0) * uv * ui))
        .collect();
    (f, grad, hvp)
}

/// Closed-form forward, 1st-order gradient, and 2nd-order HVP for the smoothed
/// `eps`-guarded DTW cost `f_eps(d) = (||d||_2^2 + eps^2)^p` (`eps > 0`).
fn dtw_eps_cost_derivs(d: &[f64], eps: f64, v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    assert!(eps > 0.0 && eps.is_finite());
    assert_eq!(d.len(), v.len());
    let r = norm2_scaled(d);
    let q = r * r + eps * eps;
    let f = pow_positive_split(q, DTW_POWER);
    let g_coeff = 2.0 * DTW_POWER * pow_positive_split(q, DTW_POWER - 1.0);
    let grad: Vec<f64> = d.iter().map(|&di| g_coeff * di).collect();

    let h_diag = g_coeff;
    let h_rank1 = 4.0 * DTW_POWER * (DTW_POWER - 1.0) * pow_positive_split(q, DTW_POWER - 2.0);
    let dv: f64 = d.iter().zip(v).map(|(&di, &vi)| di * vi).sum();
    let hvp: Vec<f64> = d
        .iter()
        .zip(v)
        .map(|(&di, &vi)| h_diag * vi + h_rank1 * dv * di)
        .collect();
    (f, grad, hvp)
}

// ---------------------------------------------------------------------------
// Site 2: NSIM _sqrt(a * b) and _sqrt(var_a) * _sqrt(var_b)
// ---------------------------------------------------------------------------

/// Independent closed-form oracle for `torchzimtohrli._nsim._sqrt`:
/// - `x <= 0.0` -> `(0.0, 0.0, 0.0)` (masked before sqrt; no `0 * inf = NaN`).
/// - `x > 0.0` -> `(sqrt(x), 1 / (2 sqrt(x)), -1 / (4 x^(3/2)))` via exponent splitting.
fn safe_sqrt_derivs(x: f64) -> (f64, f64, f64) {
    assert!(!x.is_nan());
    if x <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let val = pow_positive_split(x, 0.5);
    let d1 = 0.5 * pow_positive_split(x, -0.5);
    let d2 = -0.25 * pow_positive_split(x, -1.5);
    (val, d1, d2)
}

/// Independent closed-form forward, gradient `[dI/da, dI/db]`, and 2x2 Hessian for
/// `I(a, b) = ((2 * _sqrt(a * b) + C1) / (|a| + |b| + C1))^P_int`.
///
/// Exact on smooth interior (`a != 0, b != 0`) and on the zero-luminance edge
/// (`a = 0, b > 0`) where PyTorch assigns subgradient `0` to `|a|` at `0` and
/// `_sqrt(a * b)` masks `u = a * b <= 0` with zero 1st and 2nd derivatives.
fn nsim_intensity_derivs(a: f64, b: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let u = a * b;
    let (s, sp, spp) = safe_sqrt_derivs(u);
    let n = 2.0 * s + NSIM_C1;
    let d = a.abs() + b.abs() + NSIM_C1;

    // 1st derivatives of N = 2 * _sqrt(a * b) + C1:
    let na = 2.0 * sp * b;
    let nb = 2.0 * sp * a;
    // 2nd derivatives of N:
    let naa = 2.0 * spp * b * b;
    let nab = 2.0 * (sp + spp * a * b);
    let nbb = 2.0 * spp * a * a;

    // 1st derivatives of D = |a| + |b| + C1 (PyTorch abs subgrad at 0 is 0):
    let sgn = |x: f64| {
        if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let da = sgn(a);
    let db = sgn(b);

    // Quotient Q = N / D and its 1st & 2nd derivatives (D is piecewise linear -> D_ij = 0):
    let q = n / d;
    let d2 = d * d;
    let d3 = d2 * d;
    let qa = (na * d - n * da) / d2;
    let qb = (nb * d - n * db) / d2;

    let qaa = (naa * d2 - 2.0 * na * d * da + 2.0 * n * da * da) / d3;
    let qab = (nab * d2 - (na * db + nb * da) * d + 2.0 * n * da * db) / d3;
    let qbb = (nbb * d2 - 2.0 * nb * d * db + 2.0 * n * db * db) / d3;

    // Power I = Q^p:
    let p = NSIM_INTENSITY_POWER;
    let val = q.powf(p);
    let fp = p * q.powf(p - 1.0);
    let fpp = p * (p - 1.0) * q.powf(p - 2.0);

    let grad = [fp * qa, fp * qb];
    let hess = [
        [fpp * qa * qa + fp * qaa, fpp * qa * qb + fp * qab],
        [fpp * qb * qa + fp * qab, fpp * qb * qb + fp * qbb],
    ];
    (val, grad, hess)
}

/// Independent closed-form forward, gradient `[dS/dva, dS/dvb, dS/dcov]`, and 3x3 Hessian
/// for `S_base(va, vb, cov) = (cov + C3) / (_sqrt(va) * _sqrt(vb) + C3)`.
fn nsim_structure_base_derivs(va: f64, vb: f64, cov: f64) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let (sa, sap, sapp) = safe_sqrt_derivs(va);
    let (sb, sbp, sbpp) = safe_sqrt_derivs(vb);
    let n = cov + NSIM_C3;
    let d = sa * sb + NSIM_C3;

    // Derivatives of D = sa * sb + C3 w.r.t. (va, vb, cov):
    let d1 = [sap * sb, sa * sbp, 0.0];
    let d2 = [
        [sapp * sb, sap * sbp, 0.0],
        [sap * sbp, sa * sbpp, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let n1 = [0.0, 0.0, 1.0];

    let val = n / d;
    let denom2 = d * d;
    let denom3 = denom2 * d;

    let mut grad = [0.0; 3];
    for i in 0..3 {
        grad[i] = (n1[i] * d - n * d1[i]) / denom2;
    }

    let mut hess = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            // d/dx_j [ (n1_i * d - n * d1_i) / d^2 ]
            // = (-n1_i * d1_j - n1_j * d1_i - n * d2_ij) / d^2 + 2 * n * d1_i * d1_j / d^3
            hess[i][j] = (-n1[i] * d1[j] - n1[j] * d1[i] - n * d2[i][j]) / denom2
                + (2.0 * n * d1[i] * d1[j]) / denom3;
        }
    }
    (val, grad, hess)
}

// ---------------------------------------------------------------------------
// Site 3: NSIM clamp_min(C_8).pow(P_1) kink at C_8
// ---------------------------------------------------------------------------

/// Closed-form forward, left/right 1st derivatives, and left/right 2nd derivatives
/// of `phi(s) = max(s, C_8)^P_1`.
fn nsim_clamp_pow_derivs(s: f64) -> (f64, f64, f64, f64, f64) {
    let c8 = NSIM_STRUCTURE_FLOOR;
    let p1 = NSIM_STRUCTURE_POWER;
    if s < c8 {
        (c8.powf(p1), 0.0, 0.0, 0.0, 0.0)
    } else if s > c8 {
        let val = s.powf(p1);
        let d1 = p1 * s.powf(p1 - 1.0);
        let d2 = p1 * (p1 - 1.0) * s.powf(p1 - 2.0);
        (val, d1, d1, d2, d2)
    } else {
        // Exact kink s == C_8: left deriv = 0, right deriv = P_1 * C_8^(P_1 - 1).
        let val = c8.powf(p1);
        let d1_right = p1 * c8.powf(p1 - 1.0);
        let d2_right = p1 * (p1 - 1.0) * c8.powf(p1 - 2.0);
        (val, 0.0, d1_right, 0.0, d2_right)
    }
}

// ---------------------------------------------------------------------------
// Site 4: _TrailingSum custom autograd.Function (torchzimtohrli#337)
// ---------------------------------------------------------------------------

fn trailing_sum_forward(x: &[f64], width: usize) -> Vec<f64> {
    let n = x.len();
    if width == 0 {
        return vec![0.0; n];
    }
    (0..n)
        .map(|t| {
            let start = t.saturating_sub(width - 1);
            x[start..=t].iter().sum()
        })
        .collect()
}

/// Exact `n x n` lower-triangular banded Jacobian `J[t][s] = 1` iff `t + 1 - w <= s <= t`.
fn trailing_sum_jacobian(n: usize, width: usize) -> Vec<Vec<f64>> {
    let mut j = vec![vec![0.0; n]; n];
    if width == 0 {
        return j;
    }
    for (t, row) in j.iter_mut().enumerate() {
        let start = t.saturating_sub(width - 1);
        for cell in &mut row[start..=t] {
            *cell = 1.0;
        }
    }
    j
}

/// Exact VJP `J^T g_out` = strictly local leading window sum `_window_sum(g_out, width, leading=True)`.
fn trailing_sum_vjp(g_out: &[f64], width: usize) -> Vec<f64> {
    let n = g_out.len();
    if width == 0 {
        return vec![0.0; n];
    }
    (0..n)
        .map(|s| {
            let end = (s + width).min(n);
            g_out[s..end].iter().sum()
        })
        .collect()
}

/// Exact JVP `J v` = strictly local trailing window sum `_window_sum(v, width, leading=False)`.
fn trailing_sum_jvp(v: &[f64], width: usize) -> Vec<f64> {
    trailing_sum_forward(v, width)
}

/// Exact closed-form HVP for quadratic loss `L(x) = sum_t (_trailing_sum(x, w)[t])^2`:
/// `H v = 2 * J^T (J v)`.
fn trailing_sum_quad_hvp(v: &[f64], width: usize) -> Vec<f64> {
    let jv = trailing_sum_jvp(v, width);
    trailing_sum_vjp(&jv, width)
        .into_iter()
        .map(|x| 2.0 * x)
        .collect()
}

/// Exact `v^T H v` for `L(x) = g . J(x * x)`: `2 * sum_s (J^T g)[s] * v[s]^2`.
fn trailing_sum_squares_curvature(g_out: &[f64], v: &[f64], width: usize) -> f64 {
    let vjp = trailing_sum_vjp(g_out, width);
    2.0 * vjp.iter().zip(v).map(|(g, v)| g * v * v).sum::<f64>()
}

/// Exact closed-form Hessian `H = 2 * J^T J` for `L(x) = sum_t (_trailing_sum(x, w)[t])^2`.
fn trailing_sum_quad_hessian(n: usize, width: usize) -> Vec<Vec<f64>> {
    let mut h = vec![vec![0.0; n]; n];
    if width == 0 {
        return h;
    }
    for (i, row) in h.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let lo = i.max(j);
            let hi = (i.min(j) + width).min(n);
            *cell = if lo < hi {
                2.0 * ((hi - lo) as f64)
            } else {
                0.0
            };
        }
    }
    h
}

// ---------------------------------------------------------------------------
// Site 5a: RescaleToMatchEnergy (_factors / scale_pair)
// ---------------------------------------------------------------------------

/// Independent exponent-splitting closed-form oracle for `f_a(a, b) = (b / a)^p`
/// and its 1st & 2nd derivatives w.r.t. `(a, b)` for active `a > 0, b > 0`,
/// and exact `(1.0, [0, 0], [[0, 0], [0, 0]])` for inactive `a <= 0 || b <= 0`.
fn rescale_factor_derivs(a: f64, b: f64) -> (f64, f64, [f64; 2], [[f64; 2]; 2]) {
    if a <= 0.0 || b <= 0.0 {
        return (1.0, 1.0, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]);
    }
    let (p_a, p_b) = if a > b {
        (SCALE_DOWN, SCALE_UP)
    } else if a < b {
        (SCALE_UP, SCALE_DOWN)
    } else {
        (SCALE_MID, SCALE_MID)
    };
    let ratio_ba = ratio_split(b, a);
    let ratio_ab = ratio_split(a, b);
    let fa = pow_positive_split(ratio_ba, p_a);
    let fb = pow_positive_split(ratio_ab, p_b);

    // 1st and 2nd derivatives of fa = (b / a)^p_a w.r.t. (a, b):
    let g_a = -p_a * ratio_split(fa, a);
    let g_b = p_a * ratio_split(fa, b);
    let h_aa = p_a * (p_a + 1.0) * ratio_split(ratio_split(fa, a), a);
    let h_ab = -p_a * p_a * ratio_split(ratio_split(fa, a), b);
    let h_bb = p_a * (p_a - 1.0) * ratio_split(ratio_split(fa, b), b);
    (fa, fb, [g_a, g_b], [[h_aa, h_ab], [h_ab, h_bb]])
}

// ---------------------------------------------------------------------------
// Site 5b: zimtohrli_to_mos at d = 0, interior, and d > 1.37
// ---------------------------------------------------------------------------

/// Independent closed-form forward, 1st derivative, and 2nd derivative of
/// `M(d) = 1 + 4 * ((1 + b) * exp(-c * d)) / (1 + b * exp(-c * d))` for `d >= 0`.
fn mos_derivs(d: f64) -> Result<(f64, f64, f64), String> {
    if !d.is_finite() || d < 0.0 {
        return Err(format!("distance must be finite and non-negative, got {d}"));
    }
    let e = (-MOS_C * d).exp();
    let q = 1.0 + MOS_B * e;
    let val = 1.0 + 4.0 * (MOS_ZCR * e) / q;
    let d1 = -4.0 * MOS_C * MOS_ZCR * e / (q * q);
    let d2 = 4.0 * MOS_C * MOS_C * MOS_ZCR * e * (1.0 - MOS_B * e) / (q * q * q);
    Ok((val, d1, d2))
}

// ---------------------------------------------------------------------------
// Canonical recipe & verifier
// ---------------------------------------------------------------------------

const CLAMP_WORDS: [&str; 6] = [
    "80000001", "00000000", "00000001", "3f7fffff", "3f800000", "3f800001",
];
const ROOT_CASES: [(&str, f64); 2] = [
    ("root-least-subnormal", f64::from_bits(1)),
    ("root-negative", -1.0),
];

fn canonical_recipe_value() -> Value {
    let mut recipe = json!({
        "schema": RECIPE_SCHEMA,
        "cases": [
            {
                "id": "dtw-interior-r1",
                "kind": "dtw_local_cost",
                "mode": "raw",
                "diff": [0.6, 0.8],
                "v_radial": [0.6, 0.8],
                "v_tangent": [-0.8, 0.6]
            },
            {
                "id": "dtw-near-zero-r1e-6",
                "kind": "dtw_local_cost",
                "mode": "raw",
                "diff": [6.0e-7, 8.0e-7],
                "v_radial": [0.6, 0.8],
                "v_tangent": [-0.8, 0.6]
            },
            {
                "id": "dtw-smoothed-eps-zero",
                "kind": "dtw_local_cost",
                "mode": "eps_smoothed",
                "diff": [0.0, 0.0],
                "eps": 1.0e-6,
                "v_radial": [1.0, 0.0],
                "v_tangent": [0.0, 1.0]
            },
            {
                "id": "dtw-detached-identical-frames",
                "kind": "dtw_local_cost",
                "mode": "detached_route",
                "diff": [0.0, 0.0],
                "v_radial": [1.0, 0.0],
                "v_tangent": [0.0, 1.0]
            },
            {
                "id": "nsim-sqrt-zero-luminance",
                "kind": "nsim_sqrt_edge",
                "mode": "intensity",
                "a": 0.0,
                "b": 2.5,
                "tangent": [1.0, 1.0]
            },
            {
                "id": "nsim-sqrt-subnormal-luminance",
                "kind": "nsim_sqrt_edge",
                "mode": "intensity",
                "a": 1.0e-20,
                "b": 4.0e-20,
                "tangent": [1.0, -0.5]
            },
            {
                "id": "nsim-sqrt-zero-variance",
                "kind": "nsim_sqrt_edge",
                "mode": "structure_base",
                "var_a": 0.0,
                "var_b": 2.5,
                "cov": 0.0,
                "tangent": [1.0, 1.0, 1.0]
            },
            {
                "id": "nsim-sqrt-normal-variance",
                "kind": "nsim_sqrt_edge",
                "mode": "structure_base",
                "var_a": 1.5,
                "var_b": 2.5,
                "cov": 1.2,
                "tangent": [0.5, -0.25, 1.0]
            },
            {
                "id": "nsim-clamp-left",
                "kind": "nsim_clamp_kink",
                "region": "left",
                "s": 0.6324126087671703
            },
            {
                "id": "nsim-clamp-kink",
                "kind": "nsim_clamp_kink",
                "region": "kink",
                "s": NSIM_STRUCTURE_FLOOR
            },
            {
                "id": "nsim-clamp-right",
                "kind": "nsim_clamp_kink",
                "region": "right",
                "s": 0.6326126087671703
            },
            {
                "id": "trailing-sum-w8-n20",
                "kind": "trailing_sum_second_order",
                "width": 8,
                "x": [0.5, -0.25, 1.0, 0.125, -0.5, 0.75, 0.25, -0.125, 0.5, 0.25, -0.75, 0.125, 0.5, -0.25, 1.0, 0.25, -0.5, 0.125, 0.75, -0.25],
                "g_out": [1.0, 0.5, -0.5, 0.25, 0.0, 0.75, -0.25, 0.5, 0.25, -0.5, 1.0, 0.0, -0.25, 0.5, 0.25, 0.125, -0.5, 0.25, 0.5, -0.25],
                "v": [0.25, -0.5, 0.75, 0.125, -0.25, 0.5, -0.75, 0.25, 0.5, -0.125, 0.25, -0.5, 0.75, 0.25, -0.5, 0.125, 0.5, -0.25, 0.25, -0.5],
                "poison_index": 15,
                "prefix_len": 8
            },
            {
                "id": "rescale-tiny-peaks",
                "kind": "rescale_energy_peaks",
                "mode": "tiny",
                "a": 1.0e-38,
                "b": 2.0e-38,
                "tangent": [1.0e-38, -0.5e-38]
            },
            {
                "id": "rescale-zero-peak-inactive",
                "kind": "rescale_energy_peaks",
                "mode": "inactive_zero",
                "a": 0.0,
                "b": 3.0,
                "tangent": [1.0, 1.0]
            },
            {
                "id": "rescale-peak-tie-clarke",
                "kind": "rescale_energy_peaks",
                "mode": "tie",
                "a": 1.0,
                "b": 1.0,
                "tangent": [1.0, -1.0],
                "rest_sum": 5.6
            },
            {
                "id": "mos-at-zero",
                "kind": "zimtohrli_to_mos_edge",
                "d": 0.0
            },
            {
                "id": "mos-past-f32-overflow",
                "kind": "zimtohrli_to_mos_edge",
                "d": 1.37
            },
            {
                "id": "mos-far-tail-10",
                "kind": "zimtohrli_to_mos_edge",
                "d": 10.0
            },
            {
                "id": "mos-far-tail-100",
                "kind": "zimtohrli_to_mos_edge",
                "d": 100.0
            },
            {
                "id": "mos-reject-negative",
                "kind": "zimtohrli_to_mos_edge",
                "d": -1.0e-6
            }
        ]
    });
    let cases = recipe["cases"].as_array_mut().unwrap();
    for (id, x) in ROOT_CASES {
        cases.push(json!({"kind":"nsim_masked_root","id":id,"x":x}));
    }
    for word in CLAMP_WORDS {
        cases.push(json!({"kind":"nsim_final_clamp","id":format!("clamp-{word}"),"word":word}));
    }
    recipe
}

fn canonical_recipe_bytes() -> Vec<u8> {
    let mut s = serde_json::to_string(&canonical_recipe_value()).expect("serialize recipe");
    s.push('\n');
    s.into_bytes()
}

fn canonical_recipe_sha256() -> String {
    sha256_hex(&canonical_recipe_bytes())
}

fn check_close(
    label: &str,
    actual: f64,
    expected: f64,
    rtol: f64,
    atol: f64,
) -> Result<(), String> {
    if !actual.is_finite() || !expected.is_finite() {
        return Err(format!(
            "{label}: expected finite {expected:e}, observed {actual:e}"
        ));
    }
    let err = (actual - expected).abs();
    let bound = atol + rtol * expected.abs();
    if err > bound {
        return Err(format!(
            "{label}: expected {expected:.12e}, observed {actual:.12e} (abs_err={err:.3e} > bound={bound:.3e})"
        ));
    }
    Ok(())
}

fn check_vec_close(
    label: &str,
    obs: &[F64Obs],
    expected: &[f64],
    rtol: f64,
    atol: f64,
) -> Result<(), String> {
    if obs.len() != expected.len() {
        return Err(format!(
            "{label}: length mismatch (expected {}, observed {})",
            expected.len(),
            obs.len()
        ));
    }
    for (i, (o, &e)) in obs.iter().zip(expected).enumerate() {
        let v = o.decode(&format!("{label}[{i}]"))?;
        check_close(&format!("{label}[{i}]"), v, e, rtol, atol)?;
    }
    Ok(())
}

fn mat_vec_2(m: &[[f64; 2]; 2], v: &[f64; 2]) -> [f64; 2] {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}

fn mat_vec_3(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

// Read the verifier's recipe, never parameters supplied by the observed implementation.
fn operand<T: serde::de::DeserializeOwned>(spec: &Value, key: &str) -> T {
    serde_json::from_value(spec[key].clone()).expect("typed canonical recipe operand")
}

fn verify_case(case: &CaseObs, spec: &Value, torch: &str, version: &str) -> Result<(), String> {
    let id = case.id();
    let scalar = |key| operand::<f64>(spec, key);
    let vector = |key| operand::<Vec<f64>>(spec, key);
    let check = |field: &str, value: &F64Obs, expected: f64, rel: f64, abs: f64| {
        let key = format!("{id}.{field}");
        check_close(&key, value.decode(&key)?, expected, rel, abs)
    };
    let check_vec = |field: &str, values: &[F64Obs], expected: &[f64], rel: f64, abs: f64| {
        check_vec_close(&format!("{id}.{field}"), values, expected, rel, abs)
    };
    match (spec["kind"].as_str().unwrap(), case) {
        ("dtw_local_cost", CaseObs::DtwLocal(obs)) if spec["mode"] == obs.mode => {
            let d = vector("diff");
            let detached = obs.mode == "detached_route";
            if detached {
                if obs.cost_requires_grad != Some(false) {
                    return Err(format!("{id}: expected cost_requires_grad=false"));
                }
                let g = obs
                    .detached_grad_norm
                    .as_ref()
                    .ok_or_else(|| format!("{id}: missing detached_grad_norm"))?;
                check("detached_grad_norm", g, 0., 0., 0.)?;
            } else if obs.cost_requires_grad.is_some() || obs.detached_grad_norm.is_some() {
                return Err(format!(
                    "{id}: analytical references have no route observations"
                ));
            }
            let predict = |v: &[f64]| match obs.mode.as_str() {
                "raw" => dtw_local_cost_derivs(&d, v),
                "eps_smoothed" => dtw_eps_cost_derivs(&d, scalar("eps"), v),
                "detached_route" => (
                    norm2_scaled(&d).powf(DTW_TWO_P),
                    vec![0.; d.len()],
                    vec![0.; d.len()],
                ),
                _ => unreachable!(),
            };
            let (f, g, r) = predict(&vector("v_radial"));
            let (_, _, t) = predict(&vector("v_tangent"));
            let rel = if id == "dtw-interior-r1" {
                1e-11
            } else {
                1e-10
            };
            check("forward", &obs.forward, f, rel, 0.)?;
            check_vec("grad1", &obs.grad1, &g, rel, 0.)?;
            check_vec("hvp_radial", &obs.hvp_radial, &r, 1e-10, 0.)?;
            check_vec("hvp_tangent", &obs.hvp_tangent, &t, 1e-10, 0.)
        }
        ("nsim_sqrt_edge", CaseObs::NsimSqrt(obs)) if spec["mode"] == obs.mode => {
            let (f, g, hv) = match obs.mode.as_str() {
                "intensity" => {
                    let (f, g, h) = nsim_intensity_derivs(scalar("a"), scalar("b"));
                    (
                        f,
                        g.to_vec(),
                        mat_vec_2(&h, &operand(spec, "tangent")).to_vec(),
                    )
                }
                "structure_base" => {
                    let (f, g, h) =
                        nsim_structure_base_derivs(scalar("var_a"), scalar("var_b"), scalar("cov"));
                    (
                        f,
                        g.to_vec(),
                        mat_vec_3(&h, &operand(spec, "tangent")).to_vec(),
                    )
                }
                _ => unreachable!(),
            };
            check("forward", &obs.forward, f, 1e-12, 1e-15)?;
            let (g_tol, h_tol, abs) = match id {
                "nsim-sqrt-subnormal-luminance" => (1e-10, 1e-10, 1e-14),
                "nsim-sqrt-normal-variance" => (1e-11, 1e-11, 1e-14),
                "nsim-sqrt-zero-luminance" => (1e-12, 1e-11, 1e-15),
                _ => (1e-12, 1e-12, 1e-15),
            };
            check_vec("grad1", &obs.grad1, &g, g_tol, abs)?;
            check_vec("rev_over_rev", &obs.rev_over_rev, &hv, h_tol, abs)?;
            check_vec("functional_hvp", &obs.functional_hvp, &hv, h_tol, abs)?;
            check_vec("jvp_of_grad", &obs.jvp_of_grad, &hv, h_tol, abs)
        }
        ("nsim_masked_root", CaseObs::MaskedRoot(obs)) => {
            let (f, g, _) = safe_sqrt_derivs(scalar("x"));
            check("forward", &obs.forward, f, 1e-14, 0.)?;
            check("grad1", &obs.grad1, g, 1e-14, 0.)
        }
        ("nsim_clamp_kink", CaseObs::NsimClamp(obs)) if spec["region"] == obs.region => {
            let s = scalar("s");
            let (val, lo, hi, d2, _) = nsim_clamp_pow_derivs(s);
            check("forward", &obs.forward, val, 1e-12, 1e-15)?;
            if s == NSIM_STRUCTURE_FLOOR {
                let g = obs.grad1.decode("grad1")?;
                if !(lo - 1e-12..=hi + 1e-12).contains(&g) {
                    return Err(format!(
                        "{id}.grad1: {g} outside Clarke subdifferential [{lo}, {hi}]"
                    ));
                }
                if !obs.grad2.decode("grad2")?.is_finite() {
                    return Err(format!("{id}.grad2: expected finite"));
                }
                Ok(())
            } else {
                check("grad1", &obs.grad1, lo, 1e-11, 0.)?;
                check("grad2", &obs.grad2, d2, 1e-11, 0.)
            }
        }
        ("nsim_final_clamp", CaseObs::FinalClamp(obs)) => {
            let word = spec["word"].as_str().unwrap();
            let x = f32::from_bits(u32::from_str_radix(word, 16).unwrap()) as f64;
            let mut version = torch.split('.');
            let major = version.next().and_then(|part| part.parse::<u32>().ok());
            let minor = version.next().and_then(|part| part.parse::<u32>().ok());
            let Some(version) = major.zip(minor) else {
                return Err(format!("{id}: invalid Torch version {torch}"));
            };
            let active = if version < (2, 14) {
                (0.0..=1.0).contains(&x)
            } else {
                x > 0.0 && x < 1.0
            };
            check("forward", &obs.forward, x.clamp(0., 1.), 0., 0.)?;
            for (key, value) in [
                ("grad1", &obs.grad1),
                ("jvp", &obs.jvp),
                ("jacfwd", &obs.jacfwd),
            ] {
                check(key, value, if active { 1.0 } else { 0.0 }, 0., 0.)?;
            }
            Ok(())
        }
        ("trailing_sum_second_order", CaseObs::TrailingSum(obs)) => {
            let x = vector("x");
            let g_out = vector("g_out");
            let v = vector("v");
            let w = operand(spec, "width");
            let prefix: usize = operand(spec, "prefix_len");
            assert!(prefix + w - 1 <= operand::<usize>(spec, "poison_index"));
            let fwd = trailing_sum_forward(&x, w);
            let vjp = trailing_sum_vjp(&g_out, w);
            let jvp = trailing_sum_jvp(&v, w);
            let quad = trailing_sum_quad_hvp(&v, w);
            check_vec("forward", &obs.forward, &fwd, 1e-12, 1e-14)?;
            check_vec("vjp", &obs.vjp, &vjp, 1e-12, 1e-14)?;
            check_vec("jvp", &obs.jvp, &jvp, 1e-12, 1e-14)?;
            check_vec(
                "isolated_vjp_prefix",
                &obs.isolated_vjp_prefix,
                &vjp[..prefix],
                1e-12,
                1e-14,
            )?;
            check_vec("linear_hvp", &obs.linear_hvp, &vec![0.; x.len()], 0., 1e-15)?;
            for (name, values) in [
                ("quad_rev_over_rev", &obs.quad_rev_over_rev),
                ("quad_hvp", &obs.quad_hvp),
                ("quad_vhp", &obs.quad_vhp),
                ("quad_jvp_of_grad", &obs.quad_jvp_of_grad),
            ] {
                check_vec(name, values, &quad, 1e-12, 1e-14)?;
            }
            let curvature = trailing_sum_squares_curvature(&g_out, &v, w);
            // This right order keeps a broken probe from looking like the known failure.
            check(
                "squares_jvp_of_grad",
                &obs.squares_jvp_of_grad,
                curvature,
                1e-12,
                0.,
            )?;
            let nested = if NESTED_FORWARD_WRONG.contains(&version) {
                0.
            } else {
                curvature
            };
            check(
                "squares_jvp_of_jvp",
                &obs.squares_jvp_of_jvp,
                nested,
                1e-12,
                0.,
            )
        }
        ("rescale_energy_peaks", CaseObs::Rescale(obs)) if spec["mode"] == obs.mode => {
            let a = scalar("a");
            let (fa, fb, g, h) = rescale_factor_derivs(a, scalar("b"));
            let hv = mat_vec_2(&h, &operand(spec, "tangent"));
            // _factors returns binary32, but differentiates through the double-precision power.
            check("factor_a", &obs.factor_a, fa as f32 as f64, 0., 0.)?;
            check("factor_b", &obs.factor_b, fb as f32 as f64, 0., 0.)?;
            let rel = if obs.mode == "tiny" { 1e-10 } else { 1e-11 };
            check_vec("grad_a", &obs.grad_a, &g, rel, 0.)?;
            check_vec("hvp_a", &obs.hvp_a, &hv, rel, 0.)?;
            if obs.mode == "tie" {
                let tie = obs
                    .tie_grad_peak
                    .as_ref()
                    .ok_or_else(|| format!("{id}: missing tie_grad_peak"))?
                    .decode("tie_grad_peak")?;
                let scale = scalar("rest_sum") / a;
                let (lo, hi) = (-scale * SCALE_UP, -scale * SCALE_DOWN);
                if !(lo - 1e-6..=hi + 1e-6).contains(&tie) {
                    return Err(format!("{id}: {tie} outside Clarke interval [{lo}, {hi}]"));
                }
            } else if obs.tie_grad_peak.is_some() {
                return Err(format!("{id}: unexpected tie gradient"));
            }
            Ok(())
        }
        ("zimtohrli_to_mos_edge", CaseObs::Mos(obs)) => {
            let d = scalar("d");
            if d < 0. {
                if !obs.rejected
                    || obs.error_type.as_deref() != Some("ValueError")
                    || obs.forward.is_some()
                    || obs.grad1.is_some()
                    || obs.rev_over_rev.is_some()
                    || obs.functional_hvp.is_some()
                    || obs.jvp_of_grad.is_some()
                {
                    return Err(format!(
                        "{id}: expected rejection with ValueError and no numerical outputs"
                    ));
                }
                return Ok(());
            }
            if obs.rejected || obs.error_type.is_some() {
                return Err(format!("{id}: unexpectedly rejected"));
            }
            let (f, g, h) = mos_derivs(d)?;
            for (key, value, expected) in [
                ("forward", &obs.forward, f),
                ("grad1", &obs.grad1, g),
                ("rev_over_rev", &obs.rev_over_rev, h),
                ("functional_hvp", &obs.functional_hvp, h),
                ("jvp_of_grad", &obs.jvp_of_grad, h),
            ] {
                // Tiny nonzero tail derivatives must not silently round to zero.
                check(
                    key,
                    value
                        .as_ref()
                        .ok_or_else(|| format!("{id}: missing {key}"))?,
                    expected,
                    if key == "forward" { 1e-12 } else { 1e-11 },
                    0.,
                )?;
            }
            Ok(())
        }
        _ => Err(format!("{id}: wrong result kind, region or mode")),
    }
}

/// Whether every record in `raw` is an object, judged by the decoded record written back out.
///
/// Serde buffers a tagged enum such as [`CaseObs`] before decoding it, so
/// `record_from_value` cannot refuse a positional array inside one.
fn named(raw: &Value, written: &Value) -> bool {
    match (raw, written) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| named(x, y))
        }
        // The written record may omit an empty optional field.
        (Value::Object(a), Value::Object(b)) => a
            .iter()
            .all(|(key, x)| b.get(key).is_none_or(|y| named(x, y))),
        (Value::Array(_), _) => false,
        _ => true,
    }
}

fn verify_observation_json(
    raw_json: &str,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<String, String> {
    let parsed =
        parse_unique_str(raw_json).map_err(|e| format!("invalid observation JSON: {e}"))?;
    let obs: AutogradEdgesObservation =
        record_from_value(parsed.clone()).map_err(|e| format!("schema decode failed: {e}"))?;
    let written = serde_json::to_value(&obs).map_err(|e| format!("schema encode failed: {e}"))?;
    if !named(&parsed, &written) {
        return Err("schema decode failed: expected named fields, found an array".into());
    }

    if obs.schema != OBSERVATION_SCHEMA {
        return Err(format!(
            "schema mismatch: expected {OBSERVATION_SCHEMA:?}, observed {:?}",
            obs.schema
        ));
    }
    let expected_recipe_sha = canonical_recipe_sha256();
    if obs.recipe_sha256 != expected_recipe_sha {
        return Err(format!(
            "recipe_sha256 mismatch: expected {expected_recipe_sha}, observed {}",
            obs.recipe_sha256
        ));
    }
    if obs.python.is_empty() || obs.torch.is_empty() || obs.torchzimtohrli_version.is_empty() {
        return Err(
            "missing runtime provenance field (python / torch / torchzimtohrli_version)".into(),
        );
    }

    verify_provenance(
        &obs.torchzimtohrli_version,
        obs.wheel_sha256.as_deref(),
        obs.observer_sha256.as_deref(),
        cli,
        pin_policy,
    )?;

    let recipe = canonical_recipe_value();
    let cases = recipe["cases"].as_array().unwrap();
    if obs.results.len() != cases.len() {
        return Err(format!(
            "results count mismatch: expected {}, observed {}",
            cases.len(),
            obs.results.len()
        ));
    }
    for (idx, (case, spec)) in obs.results.iter().zip(cases).enumerate() {
        let expected_id = spec["id"].as_str().unwrap();
        if case.id() != expected_id {
            return Err(format!(
                "results[{idx}]: expected case id {expected_id:?}, observed {:?}",
                case.id()
            ));
        }
        verify_case(case, spec, &obs.torch, &obs.torchzimtohrli_version)?;
    }
    let version = &obs.torchzimtohrli_version;
    let known = if NESTED_FORWARD_WRONG.contains(&version.as_str()) {
        format!(
            "\nKNOWN FAILURE in torchzimtohrli {version}: jvp of jvp through the trailing sum returns zero."
        )
    } else {
        String::new()
    };
    let wheel = cli.wheel_sha256.as_deref().or(obs.wheel_sha256.as_deref()).unwrap_or("not named");
    Ok(format!(
        "Verified {OBSERVATION_SCHEMA} ({} cases, policy={pin_policy:?}).{known}\non torchzimtohrli {version:?}, wheel {wheel}",
        cases.len()
    ))
}

// ---------------------------------------------------------------------------
// Synthetic oracle observation builder and planted-mistake negative controls
// ---------------------------------------------------------------------------

fn enc_vec(xs: &[f64]) -> Vec<F64Obs> {
    xs.iter().map(|&x| F64Obs::from_f64(x)).collect()
}

fn synthetic_valid_observation(observer_sha256: &str) -> AutogradEdgesObservation {
    let d1 = [0.6, 0.8];
    let vr = [0.6, 0.8];
    let vt = [-0.8, 0.6];
    let (dtw1_f, dtw1_g, dtw1_hr) = dtw_local_cost_derivs(&d1, &vr);
    let (_, _, dtw1_ht) = dtw_local_cost_derivs(&d1, &vt);

    let d2 = [6.0e-7, 8.0e-7];
    let (dtw2_f, dtw2_g, dtw2_hr) = dtw_local_cost_derivs(&d2, &vr);
    let (_, _, dtw2_ht) = dtw_local_cost_derivs(&d2, &vt);

    let (dtw3_f, dtw3_g, dtw3_hr) = dtw_eps_cost_derivs(&[0.0, 0.0], 1.0e-6, &[1.0, 0.0]);
    let (_, _, dtw3_ht) = dtw_eps_cost_derivs(&[0.0, 0.0], 1.0e-6, &[0.0, 1.0]);

    let (i0_f, i0_g, i0_h) = nsim_intensity_derivs(0.0, 2.5);
    let i0_hv = mat_vec_2(&i0_h, &[1.0, 1.0]);

    let (is_f, is_g, is_h) = nsim_intensity_derivs(1.0e-20, 4.0e-20);
    let is_hv = mat_vec_2(&is_h, &[1.0, -0.5]);

    let (s0_f, s0_g, s0_h) = nsim_structure_base_derivs(0.0, 2.5, 0.0);
    let s0_hv = mat_vec_3(&s0_h, &[1.0, 1.0, 1.0]);

    let (sn_f, sn_g, sn_h) = nsim_structure_base_derivs(1.5, 2.5, 1.2);
    let sn_hv = mat_vec_3(&sn_h, &[0.5, -0.25, 1.0]);

    let (cl_f, cl_g1, _, cl_g2, _) = nsim_clamp_pow_derivs(NSIM_STRUCTURE_FLOOR - 1.0e-4);
    let (ck_f, ck_g1_l, _, _, _) = nsim_clamp_pow_derivs(NSIM_STRUCTURE_FLOOR);
    let (cr_f, _, cr_g1, _, cr_g2) = nsim_clamp_pow_derivs(NSIM_STRUCTURE_FLOOR + 1.0e-4);

    let x = [
        0.5, -0.25, 1.0, 0.125, -0.5, 0.75, 0.25, -0.125, 0.5, 0.25, -0.75, 0.125, 0.5, -0.25, 1.0,
        0.25, -0.5, 0.125, 0.75, -0.25,
    ];
    let g_out = [
        1.0, 0.5, -0.5, 0.25, 0.0, 0.75, -0.25, 0.5, 0.25, -0.5, 1.0, 0.0, -0.25, 0.5, 0.25, 0.125,
        -0.5, 0.25, 0.5, -0.25,
    ];
    let v = [
        0.25, -0.5, 0.75, 0.125, -0.25, 0.5, -0.75, 0.25, 0.5, -0.125, 0.25, -0.5, 0.75, 0.25,
        -0.5, 0.125, 0.5, -0.25, 0.25, -0.5,
    ];
    let ts_fwd = trailing_sum_forward(&x, 8);
    let ts_vjp = trailing_sum_vjp(&g_out, 8);
    let ts_jvp = trailing_sum_jvp(&v, 8);
    let ts_quad = trailing_sum_quad_hvp(&v, 8);
    let ts_squares = trailing_sum_squares_curvature(&g_out, &v, 8);

    let (rt_fa, rt_fb, rt_g, rt_h) = rescale_factor_derivs(1.0e-38, 2.0e-38);
    let rt_hv = mat_vec_2(&rt_h, &[1.0e-38, -0.5e-38]);
    let (_, _, rk_g, rk_h) = rescale_factor_derivs(1.0, 1.0);
    let rk_hv = mat_vec_2(&rk_h, &[1.0, -1.0]);

    let make_mos = |id: &str, d: f64| -> CaseObs {
        let (f, d1, d2) = mos_derivs(d).unwrap();
        CaseObs::Mos(MosObs {
            id: id.into(),
            rejected: false,
            error_type: None,
            forward: Some(F64Obs::from_f64(f)),
            grad1: Some(F64Obs::from_f64(d1)),
            rev_over_rev: Some(F64Obs::from_f64(d2)),
            functional_hvp: Some(F64Obs::from_f64(d2)),
            jvp_of_grad: Some(F64Obs::from_f64(d2)),
        })
    };

    let mut baseline = AutogradEdgesObservation {
        schema: OBSERVATION_SCHEMA.into(),
        recipe_sha256: canonical_recipe_sha256(),
        python: "3.13.18".into(),
        torch: "2.14.1+cpu".into(),
        torchzimtohrli_version: PINNED_VERSION.into(),
        wheel_sha256: Some(PINNED_WHEEL_SHA256.into()),
        observer_sha256: Some(observer_sha256.into()),
        results: vec![
            CaseObs::DtwLocal(DtwLocalObs {
                id: "dtw-interior-r1".into(),
                mode: "raw".into(),
                forward: F64Obs::from_f64(dtw1_f),
                grad1: enc_vec(&dtw1_g),
                hvp_radial: enc_vec(&dtw1_hr),
                hvp_tangent: enc_vec(&dtw1_ht),
                detached_grad_norm: None,
                cost_requires_grad: None,
            }),
            CaseObs::DtwLocal(DtwLocalObs {
                id: "dtw-near-zero-r1e-6".into(),
                mode: "raw".into(),
                forward: F64Obs::from_f64(dtw2_f),
                grad1: enc_vec(&dtw2_g),
                hvp_radial: enc_vec(&dtw2_hr),
                hvp_tangent: enc_vec(&dtw2_ht),
                detached_grad_norm: None,
                cost_requires_grad: None,
            }),
            CaseObs::DtwLocal(DtwLocalObs {
                id: "dtw-smoothed-eps-zero".into(),
                mode: "eps_smoothed".into(),
                forward: F64Obs::from_f64(dtw3_f),
                grad1: enc_vec(&dtw3_g),
                hvp_radial: enc_vec(&dtw3_hr),
                hvp_tangent: enc_vec(&dtw3_ht),
                detached_grad_norm: None,
                cost_requires_grad: None,
            }),
            CaseObs::DtwLocal(DtwLocalObs {
                id: "dtw-detached-identical-frames".into(),
                mode: "detached_route".into(),
                forward: F64Obs::from_f64(0.0),
                grad1: enc_vec(&[0.0, 0.0]),
                hvp_radial: enc_vec(&[0.0, 0.0]),
                hvp_tangent: enc_vec(&[0.0, 0.0]),
                detached_grad_norm: Some(F64Obs::from_f64(0.0)),
                cost_requires_grad: Some(false),
            }),
            CaseObs::NsimSqrt(NsimSqrtObs {
                id: "nsim-sqrt-zero-luminance".into(),
                mode: "intensity".into(),
                forward: F64Obs::from_f64(i0_f),
                grad1: enc_vec(&i0_g),
                rev_over_rev: enc_vec(&i0_hv),
                functional_hvp: enc_vec(&i0_hv),
                jvp_of_grad: enc_vec(&i0_hv),
            }),
            CaseObs::NsimSqrt(NsimSqrtObs {
                id: "nsim-sqrt-subnormal-luminance".into(),
                mode: "intensity".into(),
                forward: F64Obs::from_f64(is_f),
                grad1: enc_vec(&is_g),
                rev_over_rev: enc_vec(&is_hv),
                functional_hvp: enc_vec(&is_hv),
                jvp_of_grad: enc_vec(&is_hv),
            }),
            CaseObs::NsimSqrt(NsimSqrtObs {
                id: "nsim-sqrt-zero-variance".into(),
                mode: "structure_base".into(),
                forward: F64Obs::from_f64(s0_f),
                grad1: enc_vec(&s0_g),
                rev_over_rev: enc_vec(&s0_hv),
                functional_hvp: enc_vec(&s0_hv),
                jvp_of_grad: enc_vec(&s0_hv),
            }),
            CaseObs::NsimSqrt(NsimSqrtObs {
                id: "nsim-sqrt-normal-variance".into(),
                mode: "structure_base".into(),
                forward: F64Obs::from_f64(sn_f),
                grad1: enc_vec(&sn_g),
                rev_over_rev: enc_vec(&sn_hv),
                functional_hvp: enc_vec(&sn_hv),
                jvp_of_grad: enc_vec(&sn_hv),
            }),
            CaseObs::NsimClamp(NsimClampObs {
                id: "nsim-clamp-left".into(),
                region: "left".into(),
                forward: F64Obs::from_f64(cl_f),
                grad1: F64Obs::from_f64(cl_g1),
                grad2: F64Obs::from_f64(cl_g2),
            }),
            CaseObs::NsimClamp(NsimClampObs {
                id: "nsim-clamp-kink".into(),
                region: "kink".into(),
                forward: F64Obs::from_f64(ck_f),
                grad1: F64Obs::from_f64(ck_g1_l),
                grad2: F64Obs::from_f64(0.0),
            }),
            CaseObs::NsimClamp(NsimClampObs {
                id: "nsim-clamp-right".into(),
                region: "right".into(),
                forward: F64Obs::from_f64(cr_f),
                grad1: F64Obs::from_f64(cr_g1),
                grad2: F64Obs::from_f64(cr_g2),
            }),
            CaseObs::TrailingSum(TrailingSumObs {
                id: "trailing-sum-w8-n20".into(),
                forward: enc_vec(&ts_fwd),
                vjp: enc_vec(&ts_vjp),
                jvp: enc_vec(&ts_jvp),
                isolated_vjp_prefix: enc_vec(&ts_vjp[..8]),
                linear_hvp: enc_vec(&vec![0.0; 20]),
                quad_rev_over_rev: enc_vec(&ts_quad),
                quad_hvp: enc_vec(&ts_quad),
                quad_vhp: enc_vec(&ts_quad),
                quad_jvp_of_grad: enc_vec(&ts_quad),
                squares_jvp_of_grad: F64Obs::from_f64(ts_squares),
                // The pinned release returns zero.
                squares_jvp_of_jvp: F64Obs::from_f64(0.0),
            }),
            CaseObs::Rescale(RescaleObs {
                id: "rescale-tiny-peaks".into(),
                mode: "tiny".into(),
                factor_a: F64Obs::from_f64(rt_fa as f32 as f64),
                factor_b: F64Obs::from_f64(rt_fb as f32 as f64),
                grad_a: enc_vec(&rt_g),
                hvp_a: enc_vec(&rt_hv),
                tie_grad_peak: None,
            }),
            CaseObs::Rescale(RescaleObs {
                id: "rescale-zero-peak-inactive".into(),
                mode: "inactive_zero".into(),
                factor_a: F64Obs::from_f64(1.0),
                factor_b: F64Obs::from_f64(1.0),
                grad_a: enc_vec(&[0.0, 0.0]),
                hvp_a: enc_vec(&[0.0, 0.0]),
                tie_grad_peak: None,
            }),
            CaseObs::Rescale(RescaleObs {
                id: "rescale-peak-tie-clarke".into(),
                mode: "tie".into(),
                // Equal peaks give the exact binary32 unit factors returned by _factors.
                factor_a: F64Obs::from_f64(1.0),
                factor_b: F64Obs::from_f64(1.0),
                grad_a: enc_vec(&rk_g),
                hvp_a: enc_vec(&rk_hv),
                tie_grad_peak: Some(F64Obs::from_f64(-5.6 * SCALE_MID)),
            }),
            make_mos("mos-at-zero", 0.0),
            make_mos("mos-past-f32-overflow", 1.37),
            make_mos("mos-far-tail-10", 10.0),
            make_mos("mos-far-tail-100", 100.0),
            CaseObs::Mos(MosObs {
                id: "mos-reject-negative".into(),
                rejected: true,
                error_type: Some("ValueError".into()),
                forward: None,
                grad1: None,
                rev_over_rev: None,
                functional_hvp: None,
                jvp_of_grad: None,
            }),
        ],
    };
    for (id, x) in ROOT_CASES {
        let y = x.max(0.0).sqrt();
        baseline.results.push(CaseObs::MaskedRoot(MaskedRootObs {
            id: id.into(),
            forward: F64Obs::from_f64(y),
            grad1: F64Obs::from_f64(if x > 0.0 { 0.5 / y } else { 0.0 }),
        }));
    }
    for (word, slope) in CLAMP_WORDS.into_iter().zip([0., 0., 1., 1., 0., 0.]) {
        let x = f32::from_bits(u32::from_str_radix(word, 16).unwrap());
        baseline.results.push(CaseObs::FinalClamp(FinalClampObs {
            id: format!("clamp-{word}"),
            forward: F64Obs::from_f64(x.clamp(0., 1.) as f64),
            grad1: F64Obs::from_f64(slope),
            jvp: F64Obs::from_f64(slope),
            jacfwd: F64Obs::from_f64(slope),
        }));
    }
    baseline
}

/// Independent central finite-difference verification of all 5 closed-form oracles,
/// mathematical scaling laws, and planted-mistake negative controls.
fn run_controls() -> Result<(usize, usize), String> {
    let mut positive = 0usize;
    let mut negative = 0usize;

    // -----------------------------------------------------------------------
    // 1. DTW ||a_i - b_j||_2^(2p): finite-difference check & blow-up scaling
    // -----------------------------------------------------------------------
    {
        let d = [0.6_f64, 0.8_f64];
        let v = [0.3_f64, -0.7_f64];
        let (_, g, hv) = dtw_local_cost_derivs(&d, &v);
        let h = 1.0e-6;
        let dp = [d[0] + h * v[0], d[1] + h * v[1]];
        let dm = [d[0] - h * v[0], d[1] - h * v[1]];
        let (fp, gp, _) = dtw_local_cost_derivs(&dp, &v);
        let (fm, gm, _) = dtw_local_cost_derivs(&dm, &v);
        let fd_dir = (fp - fm) / (2.0 * h);
        let an_dir = g[0] * v[0] + g[1] * v[1];
        check_close("dtw.fd_1st", an_dir, fd_dir, 1e-8, 1e-12)?;
        for k in 0..2 {
            let fd_hvp = (gp[k] - gm[k]) / (2.0 * h);
            check_close(&format!("dtw.fd_hvp[{k}]"), hv[k], fd_hvp, 1e-8, 1e-12)?;
        }

        // Exact asymptotic blow-up laws down to r = 1e-120:
        // halving r scales ||grad|| by 2^(1 - 2p) and ||H v|| by 2^(2 - 2p).
        let (_, g_big, hr_big) = dtw_local_cost_derivs(&[1.0e-120, 0.0], &[1.0, 0.0]);
        let (_, g_half, hr_half) = dtw_local_cost_derivs(&[0.5e-120, 0.0], &[1.0, 0.0]);
        let (_, _, ht_big) = dtw_local_cost_derivs(&[1.0e-120, 0.0], &[0.0, 1.0]);
        check_close(
            "dtw.grad_blowup_ratio",
            ratio_split(g_half[0], g_big[0]),
            2.0_f64.powf(1.0 - DTW_TWO_P),
            1e-13,
            0.0,
        )?;
        check_close(
            "dtw.hess_blowup_ratio",
            ratio_split(hr_half[0], hr_big[0]),
            2.0_f64.powf(2.0 - DTW_TWO_P),
            1e-13,
            0.0,
        )?;
        // Radial curvature is strictly negative while tangential curvature is positive.
        if !(hr_big[0] < 0.0 && ht_big[1] > 0.0) {
            return Err("dtw radial/tangential curvature signs wrong".into());
        }
        check_close(
            "dtw.eig_ratio",
            ratio_split(hr_big[0], ht_big[1]),
            DTW_TWO_P - 1.0,
            1e-13,
            0.0,
        )?;

        // Smoothed eps Hessian at d = 0 matches finite difference of grad.
        let eps = 1.0e-4;
        let v_eps = [1.0, -0.5];
        let (_, _, hvp_eps) = dtw_eps_cost_derivs(&[0.0, 0.0], eps, &v_eps);
        let h_eps = 1.0e-8;
        let (_, gp_e, _) = dtw_eps_cost_derivs(&[h_eps * v_eps[0], h_eps * v_eps[1]], eps, &v_eps);
        let (_, gm_e, _) =
            dtw_eps_cost_derivs(&[-h_eps * v_eps[0], -h_eps * v_eps[1]], eps, &v_eps);
        for k in 0..2 {
            check_close(
                &format!("dtw_eps.fd_hvp[{k}]"),
                hvp_eps[k],
                (gp_e[k] - gm_e[k]) / (2.0 * h_eps),
                1e-7,
                1e-10,
            )?;
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 2. NSIM _sqrt(a * b) and _sqrt(var_a) * _sqrt(var_b)
    // -----------------------------------------------------------------------
    {
        // Masked nonpositive values give exact 0 value, 1st, 2nd derivative.
        for x in [-4.0, -1e-30, -0.0, 0.0] {
            if safe_sqrt_derivs(x) != (0.0, 0.0, 0.0) {
                return Err(format!("safe_sqrt_derivs({x}) did not return (0,0,0)"));
            }
        }
        // Binary32 smallest subnormal x = 2^-149: exact finite f64 value, d1, d2,
        // while d2 overflows binary32 (|d2| > f32::MAX).
        let f32_sub = f64::from(f32::from_bits(1));
        let (sv, sd1, sd2) = safe_sqrt_derivs(f32_sub);
        if !(sv.is_finite()
            && sv > 0.0
            && sd1.is_finite()
            && sd1 > 0.0
            && sd2.is_finite()
            && sd2 < 0.0)
        {
            return Err("safe_sqrt_derivs failed on binary32 smallest subnormal".into());
        }
        if sd2.abs() <= f64::from(f32::MAX) {
            return Err(
                "expected 2nd derivative of sqrt at f32::from_bits(1) to exceed f32::MAX".into(),
            );
        }
        // Binary64 central finite-difference check for intensity and structure_base.
        let h = 1.0e-5;
        let (a0, b0) = (2.5, 3.0);
        let (_, ig, ih) = nsim_intensity_derivs(a0, b0);
        let va = [0.7, -0.4];
        let (ip, igp, _) = nsim_intensity_derivs(a0 + h * va[0], b0 + h * va[1]);
        let (im, igm, _) = nsim_intensity_derivs(a0 - h * va[0], b0 - h * va[1]);
        check_close(
            "nsim_int.fd_1st",
            ig[0] * va[0] + ig[1] * va[1],
            (ip - im) / (2.0 * h),
            1e-7,
            1e-10,
        )?;
        let ihv = mat_vec_2(&ih, &va);
        for k in 0..2 {
            check_close(
                &format!("nsim_int.fd_hvp[{k}]"),
                ihv[k],
                (igp[k] - igm[k]) / (2.0 * h),
                1e-7,
                1e-10,
            )?;
        }

        let (va0, vb0, cov0) = (1.5, 2.5, 1.2);
        let (_, sg, sh) = nsim_structure_base_derivs(va0, vb0, cov0);
        let vs = [0.5, -0.25, 0.8];
        let (sp, sgp, _) =
            nsim_structure_base_derivs(va0 + h * vs[0], vb0 + h * vs[1], cov0 + h * vs[2]);
        let (sm, sgm, _) =
            nsim_structure_base_derivs(va0 - h * vs[0], vb0 - h * vs[1], cov0 - h * vs[2]);
        check_close(
            "nsim_struct.fd_1st",
            sg[0] * vs[0] + sg[1] * vs[1] + sg[2] * vs[2],
            (sp - sm) / (2.0 * h),
            1e-7,
            1e-10,
        )?;
        let shv = mat_vec_3(&sh, &vs);
        for k in 0..3 {
            check_close(
                &format!("nsim_struct.fd_hvp[{k}]"),
                shv[k],
                (sgp[k] - sgm[k]) / (2.0 * h),
                1e-7,
                1e-10,
            )?;
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 3. NSIM clamp_min(C_8).pow(P_1) kink
    // -----------------------------------------------------------------------
    {
        let (_, dl, dr, _, _) = nsim_clamp_pow_derivs(NSIM_STRUCTURE_FLOOR);
        if !(dl == 0.0 && dr > 0.36 && dr < 0.37) {
            return Err(format!("unexpected clamp kink jump: left={dl}, right={dr}"));
        }
        let h = 1.0e-5;
        let s_r = NSIM_STRUCTURE_FLOOR + 1.0e-3;
        let (fr, d1r, _, d2r, _) = nsim_clamp_pow_derivs(s_r);
        let (frp, d1rp, _, _, _) = nsim_clamp_pow_derivs(s_r + h);
        let (frm, d1rm, _, _, _) = nsim_clamp_pow_derivs(s_r - h);
        check_close(
            "nsim_clamp.right_d1_fd",
            d1r,
            (frp - frm) / (2.0 * h),
            1e-7,
            1e-10,
        )?;
        check_close(
            "nsim_clamp.right_d2_fd",
            d2r,
            (d1rp - d1rm) / (2.0 * h),
            1e-7,
            1e-10,
        )?;
        if !(fr > NSIM_STRUCTURE_FLOOR.powf(NSIM_STRUCTURE_POWER) && d2r < 0.0) {
            return Err("nsim clamp right concavity/value check failed".into());
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 4. _TrailingSum Jacobian, adjoint, causal isolation, and quadratic H = 2 J^T J
    // -----------------------------------------------------------------------
    {
        let n = 20;
        let w = 8;
        let j = trailing_sum_jacobian(n, w);
        let h_quad = trailing_sum_quad_hessian(n, w);
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let g_out: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.61).cos()).collect();
        let jv = trailing_sum_jvp(&v, w);
        let jtg = trailing_sum_vjp(&g_out, w);
        // Adjoint identity <J v, g_out> == <v, J^T g_out>.
        let lhs: f64 = jv.iter().zip(&g_out).map(|(a, b)| a * b).sum();
        let rhs: f64 = v.iter().zip(&jtg).map(|(a, b)| a * b).sum();
        check_close("trailing_sum.adjoint", lhs, rhs, 1e-13, 1e-15)?;

        // Matrix-vector product 2 J^T J v matches trailing_sum_quad_hvp(v, w) and explicit H v.
        let hvp_fn = trailing_sum_quad_hvp(&v, w);
        for i in 0..n {
            let mut explicit_hv = 0.0;
            for k in 0..n {
                // Verify H[i][k] == 2 * sum_t J[t][i] * J[t][k] and symmetry H[i][k] == H[k][i].
                let jt_j: f64 = (0..n).map(|t| j[t][i] * j[t][k]).sum();
                check_close("trailing_sum.H_entry", h_quad[i][k], 2.0 * jt_j, 0.0, 1e-15)?;
                check_close("trailing_sum.H_sym", h_quad[i][k], h_quad[k][i], 0.0, 0.0)?;
                explicit_hv += h_quad[i][k] * v[k];
            }
            check_close(
                &format!("trailing_sum.hvp[{i}]"),
                hvp_fn[i],
                explicit_hv,
                1e-13,
                1e-15,
            )?;
        }

        // Causal isolation: poisoning g_out[15] with NaN/Inf/1e8 leaves vjp[0..8] unchanged.
        for poison in [1.0e8, f64::INFINITY, f64::NAN] {
            let mut g_poisoned = g_out.clone();
            g_poisoned[15] = poison;
            let vjp_poisoned = trailing_sum_vjp(&g_poisoned, w);
            for s in 0..8 {
                if vjp_poisoned[s].to_bits() != jtg[s].to_bits() {
                    return Err(format!(
                        "trailing_sum causal isolation failed at s={s} for {poison}"
                    ));
                }
            }
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 5a. RescaleToMatchEnergy: Euler homogeneity, subnormal peaks, finite diffs
    // -----------------------------------------------------------------------
    {
        for (a, b) in [
            (2.0, 1.0),
            (1.0, 3.0),
            (1.0e-38, 2.0e-38),
            (1.0e-140, 3.0e-140),
        ] {
            let (fa, fb, g, h) = rescale_factor_derivs(a, b);
            if !(fa.is_finite() && fb.is_finite() && g.iter().all(|x| x.is_finite())) {
                return Err(format!("nonfinite rescale oracle at ({a:e}, {b:e})"));
            }
            // Euler degree-0 homogeneity: a*g_a + b*g_b == 0.
            let euler1 = a * g[0] + b * g[1];
            check_close("rescale.euler1", euler1, 0.0, 0.0, 1e-13 * fa)?;
            // 2nd-order Euler identity: a^2*h_aa + 2ab*h_ab + b^2*h_bb == 0.
            let euler2 = a * a * h[0][0] + 2.0 * a * b * h[0][1] + b * b * h[1][1];
            check_close("rescale.euler2", euler2, 0.0, 0.0, 1e-12 * fa)?;
        }
        // Extreme 1st-order subnormal-range homogeneity check where a^2 underflows f64.
        let (fa_ext, fb_ext, g_ext, _) = rescale_factor_derivs(1.0e-300, 3.0e-300);
        if !(fa_ext.is_finite() && fb_ext.is_finite() && g_ext.iter().all(|x| x.is_finite())) {
            return Err("nonfinite 1st-order rescale oracle at (1e-300, 3e-300)".into());
        }
        check_close(
            "rescale.extreme_euler1",
            1.0e-300 * g_ext[0] + 3.0e-300 * g_ext[1],
            0.0,
            0.0,
            1e-13 * fa_ext,
        )?;
        // Central finite-difference check at interior (2.0, 1.0).
        let (a0, b0) = (2.0, 1.0);
        let (_, _, g, hmat) = rescale_factor_derivs(a0, b0);
        let v = [0.4, -0.3];
        let h = 1.0e-6;
        let (fp, _, gp, _) = rescale_factor_derivs(a0 + h * v[0], b0 + h * v[1]);
        let (fm, _, gm, _) = rescale_factor_derivs(a0 - h * v[0], b0 - h * v[1]);
        check_close(
            "rescale.fd_1st",
            g[0] * v[0] + g[1] * v[1],
            (fp - fm) / (2.0 * h),
            1e-8,
            1e-12,
        )?;
        let hv = mat_vec_2(&hmat, &v);
        for k in 0..2 {
            check_close(
                &format!("rescale.fd_hvp[{k}]"),
                hv[k],
                (gp[k] - gm[k]) / (2.0 * h),
                1e-7,
                1e-12,
            )?;
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 5b. zimtohrli_to_mos: d = 0, interior finite diffs, d > 1.37 overflow guard
    // -----------------------------------------------------------------------
    {
        let (m0, d1_0, d2_0) = mos_derivs(0.0)?;
        check_close("mos.at_0.val", m0, 5.0, 0.0, 0.0)?;
        check_close("mos.at_0.d1", d1_0, -4.0 * MOS_C / MOS_ZCR, 1e-14, 0.0)?;
        check_close(
            "mos.at_0.d2",
            d2_0,
            4.0 * MOS_C * MOS_C * (1.0 - MOS_B) / (MOS_ZCR * MOS_ZCR),
            1e-14,
            0.0,
        )?;
        // Central finite-difference check at interior d = 0.02.
        let d0 = 0.02;
        let (_, g1, g2) = mos_derivs(d0)?;
        let h = 1.0e-7;
        let (mp, g1p, _) = mos_derivs(d0 + h)?;
        let (mm, g1m, _) = mos_derivs(d0 - h)?;
        check_close("mos.fd_1st", g1, (mp - mm) / (2.0 * h), 1e-8, 1e-10)?;
        check_close("mos.fd_2nd", g2, (g1p - g1m) / (2.0 * h), 1e-7, 1e-8)?;
        // Confirm binary32 positive-exp overflows at d = 1.37 while negative-exp stays finite.
        if !(64.87_f32 * 1.37_f32).exp().is_infinite() {
            return Err("expected binary32 exp(64.87 * 1.37) to overflow".into());
        }
        let (m137, d1_137, d2_137) = mos_derivs(1.37)?;
        if !(m137.is_finite()
            && d1_137.is_finite()
            && d1_137 < 0.0
            && d2_137.is_finite()
            && d2_137 > 0.0)
        {
            return Err("mos_derivs(1.37) expected finite negative d1 and positive d2".into());
        }
        if mos_derivs(-1.0e-6).is_ok()
            || mos_derivs(f64::NAN).is_ok()
            || mos_derivs(f64::INFINITY).is_ok()
        {
            return Err("mos_derivs must reject negative and nonfinite distances".into());
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 6. Full JSON schema round-trip + planted-mistake negative controls
    // -----------------------------------------------------------------------
    let synth_obs_sha = PINNED_OBSERVER_SHA256.to_owned();
    let baseline = synthetic_valid_observation(&synth_obs_sha);
    let baseline_json = serde_json::to_string(&baseline).expect("serialize baseline");
    let prov = ProvenanceInput {
        wheel_sha256: Some(PINNED_WHEEL_SHA256.into()),
        observer_sha256: Some(synth_obs_sha.clone()),
        installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
    };
    verify_observation_json(&baseline_json, &prov, PinPolicy::PinnedRelease)?;
    verify_observation_json(
        &baseline_json,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )?;
    positive += 1;

    let mut expect_reject = |label: &str,
                             raw: &str,
                             cli: &ProvenanceInput,
                             policy: PinPolicy,
                             needle: &str|
     -> Result<(), String> {
        match verify_observation_json(raw, cli, policy) {
            Ok(_) => Err(format!(
                "planted negative control '{label}' unexpectedly passed"
            )),
            Err(err) => {
                if !needle.is_empty() && !err.contains(needle) {
                    return Err(format!(
                        "planted negative control '{label}' failed with unexpected error {err:?} (expected {needle:?})"
                    ));
                }
                negative += 1;
                Ok(())
            }
        }
    };

    // Neg 1: DTW radial HVP sign flip (missing concave 2p - 2 term).
    let mut bad = baseline.clone();
    if let CaseObs::DtwLocal(ref mut x) = bad.results[0] {
        x.hvp_radial[0] = F64Obs::from_f64(-x.hvp_radial[0].decode("x").unwrap());
    }
    expect_reject(
        "dtw_radial_sign_flip",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "dtw-interior-r1.hvp_radial",
    )?;

    // Neg 2: DTW detached identical frames leaking nonzero gradient.
    let mut bad = baseline.clone();
    if let CaseObs::DtwLocal(ref mut x) = bad.results[3] {
        x.detached_grad_norm = Some(F64Obs::from_f64(1.0e-6));
    }
    expect_reject(
        "dtw_detached_leak",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "dtw-detached-identical-frames.detached_grad_norm",
    )?;

    // Neg 3: NSIM zero luminance producing NaN in HVP (unmasked 0 * inf).
    let mut bad = baseline.clone();
    if let CaseObs::NsimSqrt(ref mut x) = bad.results[4] {
        x.functional_hvp[0] = F64Obs::from_f64(f64::NAN);
    }
    expect_reject(
        "nsim_zero_lum_nan",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "nsim-sqrt-zero-luminance.functional_hvp",
    )?;

    // Neg 4: NSIM zero variance leaking nonzero variance gradient.
    let mut bad = baseline.clone();
    if let CaseObs::NsimSqrt(ref mut x) = bad.results[6] {
        x.grad1[0] = F64Obs::from_f64(1.0e-3);
    }
    expect_reject(
        "nsim_zero_var_grad",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "nsim-sqrt-zero-variance.grad1",
    )?;

    // Neg 5: NSIM clamp kink subgradient outside [0, P_1 * C_8^(P_1 - 1)].
    let mut bad = baseline.clone();
    if let CaseObs::NsimClamp(ref mut x) = bad.results[9] {
        x.grad1 = F64Obs::from_f64(0.5);
    }
    expect_reject(
        "nsim_clamp_kink_oob",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "Clarke subdifferential",
    )?;

    // Neg 6: NSIM clamp left region leaking nonzero 2nd derivative.
    let mut bad = baseline.clone();
    if let CaseObs::NsimClamp(ref mut x) = bad.results[8] {
        x.grad2 = F64Obs::from_f64(-1.0e-5);
    }
    expect_reject(
        "nsim_clamp_left_nonzero_d2",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "nsim-clamp-left.grad2",
    )?;

    // Neg 7: _TrailingSum linear HVP violating zero-Hessian property.
    let mut bad = baseline.clone();
    if let CaseObs::TrailingSum(ref mut x) = bad.results[11] {
        x.linear_hvp[0] = F64Obs::from_f64(1.0e-6);
    }
    expect_reject(
        "trailing_sum_nonzero_lin_hvp",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "trailing-sum-w8-n20.linear_hvp",
    )?;

    // Neg 8: _TrailingSum causal isolation poisoned by NaN at t = 15.
    let mut bad = baseline.clone();
    if let CaseObs::TrailingSum(ref mut x) = bad.results[11] {
        x.isolated_vjp_prefix[0] = F64Obs::from_f64(f64::NAN);
    }
    expect_reject(
        "trailing_sum_poisoned_vjp",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "trailing-sum-w8-n20.isolated_vjp_prefix",
    )?;

    // Neg 9: _TrailingSum jvp(grad) disagreeing with rev-over-rev on quadratic loss.
    let mut bad = baseline.clone();
    if let CaseObs::TrailingSum(ref mut x) = bad.results[11] {
        x.quad_jvp_of_grad[3] = F64Obs::from_f64(x.quad_jvp_of_grad[3].decode("q").unwrap() + 0.01);
    }
    expect_reject(
        "trailing_sum_quad_jvp_mismatch",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "trailing-sum-w8-n20.quad_jvp_of_grad",
    )?;

    // The known wrong jvp(jvp) of the trailing sum: a later release must be right, and
    // an affected release must still show it.
    let mut later = baseline.clone();
    later.torchzimtohrli_version = "0.9.6".into();
    let candidate = ProvenanceInput::default();
    expect_reject(
        "trailing_sum_nested_forward_lost",
        &serde_json::to_string(&later).unwrap(),
        &candidate,
        PinPolicy::CandidateFormat,
        "trailing-sum-w8-n20.squares_jvp_of_jvp",
    )?;
    let mut right = baseline.clone();
    for case in [&mut later.results[11], &mut right.results[11]] {
        if let CaseObs::TrailingSum(x) = case {
            x.squares_jvp_of_jvp = x.squares_jvp_of_grad.clone();
        }
    }
    verify_observation_json(
        &serde_json::to_string(&later).unwrap(),
        &candidate,
        PinPolicy::CandidateFormat,
    )?;
    expect_reject(
        "trailing_sum_nested_forward_no_longer_wrong",
        &serde_json::to_string(&right).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "trailing-sum-w8-n20.squares_jvp_of_jvp",
    )?;

    // Neg 10: Rescale peak tie outside Clarke generalized Jacobian.
    let mut bad = baseline.clone();
    if let CaseObs::Rescale(ref mut x) = bad.results[14] {
        x.tie_grad_peak = Some(F64Obs::from_f64(0.0));
    }
    expect_reject(
        "rescale_tie_outside_clarke",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "Clarke interval",
    )?;

    // Neg 11: Rescale inactive zero peak producing NaN gradient.
    let mut bad = baseline.clone();
    if let CaseObs::Rescale(ref mut x) = bad.results[13] {
        x.grad_a[0] = F64Obs::from_f64(f64::NAN);
    }
    expect_reject(
        "rescale_zero_nan",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "rescale-zero-peak-inactive.grad_a",
    )?;

    // Neg 12: zimtohrli_to_mos at d = 1.37 producing NaN backward (naive exp(+c d) overflow).
    let mut bad = baseline.clone();
    if let CaseObs::Mos(ref mut x) = bad.results[16] {
        x.grad1 = Some(F64Obs::from_f64(f64::NAN));
    }
    expect_reject(
        "mos_137_nan_grad",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "mos-past-f32-overflow.grad1",
    )?;

    // Neg 13: zimtohrli_to_mos silently accepting negative distance.
    let mut bad = baseline.clone();
    if let CaseObs::Mos(ref mut x) = bad.results[19] {
        x.rejected = false;
    }
    expect_reject(
        "mos_accept_negative",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        PinPolicy::PinnedRelease,
        "mos-reject-negative",
    )?;

    // Neg 14: Tampered installation helper sha256 rejected under PinnedRelease.
    let mut bad_prov = prov.clone();
    bad_prov.installation_helper_sha256 = Some("0".repeat(64));
    expect_reject(
        "tampered_installation_helper",
        &baseline_json,
        &bad_prov,
        PinPolicy::PinnedRelease,
        "installation helper sha256 mismatch",
    )?;

    // Neg 15: Tampered wheel_sha256 rejected under PinnedRelease.
    let mut bad_prov = prov.clone();
    bad_prov.wheel_sha256 = Some("0".repeat(64));
    expect_reject(
        "tampered_wheel_sha",
        &baseline_json,
        &bad_prov,
        PinPolicy::PinnedRelease,
        "wheel_sha256 mismatch",
    )?;

    // Neg 16: Duplicate JSON key rejected.
    let dup = baseline_json.replacen(
        r#""schema":"#,
        r#""schema":"autograd-edges-observation-v1","schema":"#,
        1,
    );
    expect_reject(
        "duplicate_json_key",
        &dup,
        &prov,
        PinPolicy::PinnedRelease,
        "duplicate JSON key",
    )?;

    // Distinguish disagreement from matching CLI + JSON for the wrong release.
    let policy = PinPolicy::PinnedRelease;
    let mut bad = baseline.clone();
    bad.wheel_sha256 = bad_prov.wheel_sha256.clone();
    expect_reject(
        "wrong_release_wheel",
        &serde_json::to_string(&bad).unwrap(),
        &bad_prov,
        policy,
        "wheel_sha256 mismatch: expected pinned",
    )?;
    let mut bad_prov = prov.clone();
    bad_prov.observer_sha256 = Some("0".repeat(64));
    expect_reject(
        "observer_disagreement",
        &baseline_json,
        &bad_prov,
        policy,
        "observer_sha256 mismatch between CLI",
    )?;
    let mut bad = baseline.clone();
    bad.observer_sha256 = bad_prov.observer_sha256.clone();
    expect_reject(
        "wrong_observer",
        &serde_json::to_string(&bad).unwrap(),
        &bad_prov,
        policy,
        "observer_sha256 mismatch: expected pinned",
    )?;

    let baseline_value = serde_json::to_value(&baseline).unwrap();
    for (field, replacement, needle) in [
        (
            "torchzimtohrli_version",
            "0.9.3",
            "torchzimtohrli_version mismatch",
        ),
        (
            "recipe_sha256",
            PINNED_WHEEL_SHA256,
            "recipe_sha256 mismatch",
        ),
        ("schema", RECIPE_SCHEMA, "schema mismatch"),
    ] {
        let mut bad = baseline_value.clone();
        bad[field] = json!(replacement);
        expect_reject(field, &bad.to_string(), &prov, policy, needle)?;
    }
    for field in ["wheel_sha256", "observer_sha256"] {
        let mut bad = baseline_value.clone();
        bad.as_object_mut().unwrap().remove(field);
        expect_reject(
            field,
            &bad.to_string(),
            &prov,
            policy,
            "missing observation",
        )?;
    }
    let mut bad = baseline.clone();
    bad.results.swap(0, 1);
    expect_reject(
        "wrong_order",
        &serde_json::to_string(&bad).unwrap(),
        &prov,
        policy,
        "results[0]: expected case id",
    )?;

    let number = |v| serde_json::to_value(F64Obs::from_f64(v)).unwrap();
    let (unrounded, ..) = rescale_factor_derivs(1e-38, 2e-38);
    for (id, field, replacement, needle) in [
        (
            "dtw-detached-identical-frames",
            "cost_requires_grad",
            json!(true),
            "cost_requires_grad=false",
        ),
        (
            "rescale-tiny-peaks",
            "factor_a",
            number(unrounded),
            "rescale-tiny-peaks.factor_a",
        ),
        (
            "mos-past-f32-overflow",
            "grad1",
            number(0.),
            "mos-past-f32-overflow.grad1",
        ),
        (
            "mos-far-tail-10",
            "functional_hvp",
            number(0.),
            "mos-far-tail-10.functional_hvp",
        ),
        (
            "mos-far-tail-100",
            "rev_over_rev",
            number(f64::from_bits(1)),
            "mos-far-tail-100.rev_over_rev",
        ),
        (
            "root-least-subnormal",
            "forward",
            number(0.),
            "root-least-subnormal.forward",
        ),
        ("root-negative", "grad1", number(1.), "root-negative.grad1"),
        (
            "clamp-00000000",
            "grad1",
            number(1.),
            "clamp-00000000.grad1",
        ),
        ("clamp-3f800000", "jvp", number(1.), "clamp-3f800000.jvp"),
        (
            "clamp-00000001",
            "jacfwd",
            number(0.),
            "clamp-00000001.jacfwd",
        ),
    ] {
        let mut bad = baseline_value.clone();
        let row = bad["results"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|row| row["id"] == id)
            .unwrap();
        row[field] = replacement;
        expect_reject(id, &bad.to_string(), &prov, policy, needle)?;
    }

    // Positive 8: Restoring baseline passes cleanly.
    verify_observation_json(&baseline_json, &prov, PinPolicy::PinnedRelease)?;
    positive += 1;

    Ok((positive, negative))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    match arg_refs.as_slice() {
        ["inputs"] => {
            if let Err(err) = io::stdout().write_all(&canonical_recipe_bytes()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["zero-gradient-inputs"] => {
            if let Err(err) = io::stdout().write_all(&audio_zero_gradient::recipe()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["zero-gradient-check", rest @ ..] => {
            let result = parse_check_args("autograd-edges-claims", rest).and_then(|opts| {
                let prov = resolve_cli_provenance(&opts)?;
                let mut buf = String::new();
                io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|err| format!("read stdin failed: {err}"))?;
                audio_zero_gradient::check(&buf, &prov, opts.pin_policy)
            });
            match result {
                Ok(message) => {
                    println!("{message}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("autograd-edges-claims zero-gradient-check failed: {err}");
                    ExitCode::from(1)
                }
            }
        }
        ["compiled-inputs"] => {
            if let Err(err) = io::stdout().write_all(&compiled_jacobian::recipe()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["compiled-check", rest @ ..] => {
            let result = parse_check_args("autograd-edges-claims", rest).and_then(|opts| {
                let prov = resolve_cli_provenance(&opts)?;
                let mut buf = String::new();
                io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|err| format!("read stdin failed: {err}"))?;
                compiled_jacobian::check(&buf, &prov, opts.pin_policy)
            });
            match result {
                Ok(message) => {
                    println!("{message}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("autograd-edges-claims compiled-check failed: {err}");
                    ExitCode::from(1)
                }
            }
        }
        ["--controls"] => match run_controls().and_then(|(pos, neg)| {
            Ok((
                pos,
                neg + compiled_jacobian::controls()? + audio_zero_gradient::controls()?,
            ))
        }) {
            Ok((pos, neg)) => {
                println!(
                    "Autograd-edges claim controls passed: {pos} positive controls, {neg} planted negative controls."
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("autograd-edges-claims --controls failed: {err}");
                ExitCode::from(1)
            }
        },
        ["check", rest @ ..] => {
            let opts = match parse_check_args("autograd-edges-claims", rest) {
                Ok(o) => o,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let prov = match resolve_cli_provenance(&opts) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("read stdin failed: {err}");
                return ExitCode::from(1);
            }
            match verify_observation_json(&buf, &prov, opts.pin_policy) {
                Ok(message) => {
                    println!("{message}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("autograd-edges-claims check failed: {err}");
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!(
                "usage: autograd-edges-claims <inputs | compiled-inputs | compiled-check [check options] | zero-gradient-inputs | zero-gradient-check [check options] | --controls | check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex>] [--installation-helper <path>|--installation-sha256 <hex>] [--allow-candidate-pins]>"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "norm2_scaled requires finite components")]
    fn scaled_norm_rejects_a_nan_hidden_by_maximum() {
        assert_eq!(norm2_scaled(&[0.0, 0.0]), 0.0);
        assert_eq!(0.0_f64.max(f64::NAN), 0.0);
        norm2_scaled(&[0.0, f64::NAN]);
    }

    #[test]
    fn autograd_edges_controls_pass_cleanly() {
        let (pos, neg) = run_controls().expect("autograd-edges controls must pass");
        assert_eq!(pos, 8);
        assert_eq!(neg, 37);
    }

    #[test]
    fn workflow_uses_the_pinned_observer_checkout_and_files() {
        let workflow = include_str!("../.github/workflows/pinned-claims.yml");
        assert!(workflow.contains(&format!("ref: {PINNED_OBSERVER_COMMIT}")));
        assert!(workflow.contains(&format!(
            "{PINNED_OBSERVER_SHA256}  edge-observer/tools/autograd_edges.py"
        )));
        assert!(workflow.contains(&format!(
            "{PINNED_INSTALLATION_HELPER_SHA256}  metric-observer/tools/verification/verify_wheel.py"
        )));
    }

    #[test]
    fn each_published_wheel_answers_for_its_own_nested_forward_result() {
        let judge = |obs: &AutogradEdgesObservation, wheel: &str, helper: &str| {
            let cli = ProvenanceInput {
                wheel_sha256: Some(wheel.into()),
                observer_sha256: Some(PINNED_OBSERVER_SHA256.into()),
                installation_helper_sha256: Some(helper.into()),
            };
            let raw = serde_json::to_string(obs).unwrap();
            verify_observation_json(&raw, &cli, PinPolicy::PinnedRelease)
        };
        let known = synthetic_valid_observation(PINNED_OBSERVER_SHA256);
        let passed = judge(&known, PINNED_WHEEL_SHA256, PINNED_INSTALLATION_HELPER_SHA256).unwrap();
        assert!(passed.contains("KNOWN FAILURE in torchzimtohrli 0.9.4"), "{passed}");
        let mut fixed = known.clone();
        fixed.torchzimtohrli_version = FIXED_VERSION.into();
        fixed.wheel_sha256 = Some(FIXED_WHEEL.into());
        // The published fix may not lose the outer tangent.
        let lost = judge(&fixed, FIXED_WHEEL, FIXED_INSTALLATION_HELPER_SHA256).unwrap_err();
        assert!(lost.contains("squares_jvp_of_jvp"), "{lost}");
        for case in &mut fixed.results {
            if let CaseObs::TrailingSum(x) = case {
                x.squares_jvp_of_jvp = x.squares_jvp_of_grad.clone();
            }
        }
        let passed = judge(&fixed, FIXED_WHEEL, FIXED_INSTALLATION_HELPER_SHA256).unwrap();
        assert!(!passed.contains("KNOWN FAILURE"), "{passed}");
        assert!(passed.ends_with(&format!("on torchzimtohrli {FIXED_VERSION:?}, wheel {FIXED_WHEEL}")), "{passed}");
        // The pins of 0.9.4 do not vouch for the published fix, nor the other way round.
        let helper = judge(&fixed, FIXED_WHEEL, PINNED_INSTALLATION_HELPER_SHA256).unwrap_err();
        assert!(helper.starts_with("installation helper sha256 mismatch"), "{helper}");
        for (mut obs, wheel) in [(fixed, PINNED_WHEEL_SHA256), (known, FIXED_WHEEL)] {
            obs.wheel_sha256 = Some(wheel.into());
            let error = judge(&obs, wheel, FIXED_INSTALLATION_HELPER_SHA256).unwrap_err();
            assert!(error.starts_with("wheel_sha256 mismatch"), "{error}");
        }
    }

    #[test]
    fn minimum_subnormal_survives_exponent_splitting() {
        let x = f64::from_bits(1);
        let (m, e) = frexp_f64(x);
        assert_eq!((m, e), (0.5, -1073));
        assert_eq!(ldexp_f64(m, e).to_bits(), 1);
    }

    #[test]
    fn both_clamp_boundaries_were_inclusive_before_torch_2_14() {
        let mut old = synthetic_valid_observation(PINNED_OBSERVER_SHA256);
        old.torch = "2.13.0+cpu".into();
        for row in &mut old.results {
            if let CaseObs::FinalClamp(clamp) = row
                && matches!(clamp.id.as_str(), "clamp-00000000" | "clamp-3f800000")
            {
                clamp.grad1 = F64Obs::from_f64(1.);
                clamp.jvp = clamp.grad1.clone();
                clamp.jacfwd = clamp.grad1.clone();
            }
        }
        verify_observation_json(
            &serde_json::to_string(&old).unwrap(),
            &ProvenanceInput::default(),
            PinPolicy::CandidateFormat,
        )
        .unwrap();
    }

    #[test]
    fn records_inside_a_tagged_case_need_named_fields() {
        let verify = |doc: &Value| {
            verify_observation_json(
                &doc.to_string(),
                &ProvenanceInput::default(),
                PinPolicy::CandidateFormat,
            )
        };
        let observation = synthetic_valid_observation(PINNED_OBSERVER_SHA256);
        let good = serde_json::to_value(&observation).unwrap();
        verify(&good).unwrap();
        let row = observation
            .results
            .iter()
            .position(|case| matches!(case, CaseObs::MaskedRoot(_)))
            .unwrap();
        // Serde reads the tag first, then the fields in declaration order.
        for (path, fields) in [
            (
                format!("/results/{row}"),
                &["kind", "id", "forward", "grad1"][..],
            ),
            (
                format!("/results/{row}/forward"),
                &["value", "bits", "kind"][..],
            ),
        ] {
            let mut bad = good.clone();
            let record = bad.pointer_mut(&path).unwrap();
            let values: Value = fields.iter().map(|name| record[*name].clone()).collect();
            *record = values;
            // Decoding alone still accepts the array, so the comparison must refuse it.
            let decoded: AutogradEdgesObservation = record_from_value(bad.clone()).unwrap();
            assert_eq!(decoded, observation, "{path}");
            let error = verify(&bad).unwrap_err();
            assert!(error.contains("expected named fields"), "{path}: {error}");
        }
    }

    #[test]
    fn recipe_is_valid_unique_key_json_with_all_cases() {
        let raw = String::from_utf8(canonical_recipe_bytes()).unwrap();
        let parsed = parse_unique_str(&raw).unwrap();
        assert_eq!(parsed["schema"], RECIPE_SCHEMA);
        assert_eq!(parsed["cases"].as_array().unwrap().len(), 28);
    }
}
