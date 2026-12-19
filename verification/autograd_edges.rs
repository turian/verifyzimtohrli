#![forbid(unsafe_code)]
//! Independent Rust closed-form 1st- and 2nd-order autograd oracles, JSON observer
//! verifier CLI, and planted-mistake negative controls for `torchzimtohrli`'s five
//! singular and second-order autograd sites:
//! 1. DTW local cost `||a_i - b_j||_2^(2p)` (`2p ~= 0.645 < 1`) blow-up as `r^(2p-1)`
//!    and `r^(2p-2)` near identical frames `a_i == b_j`, smoothed-eps Hessian, and
//!    `torchzimtohrli`'s detached-route defense (`_alignment.py` `@torch.no_grad()`).
//! 2. NSIM `_sqrt(mean_a * mean_b)` and `_sqrt(var_a) * _sqrt(var_b)` at zero,
//!    negative, subnormal, and normal luminance/variance (`_nsim.py`).
//! 3. NSIM `clamp_min(C_8).pow(P_1)` kink at `C_8 = STRUCTURE_FLOOR` (`_nsim.py`).
//! 4. `_TrailingSum` custom `autograd.Function` (`torchzimtohrli#337`) exact Jacobian,
//!    VJP, JVP, causal isolation under non-finite upstream gradients, zero-Hessian
//!    linearity, and quadratic HVP / `jvp(grad)` symmetry (`_nsim.py`).
//! 5. `RescaleToMatchEnergy` (`scale_pair` / `_factors`) `(other / own)^p` at tiny,
//!    subnormal, zero, and tied peaks (`_perceptual.py`), plus `zimtohrli_to_mos` at
//!    `d = 0`, interior, and `d > 1.37` (`functional.py`).
//!
//! Tracked in <https://github.com/turian/verifyzimtohrli/issues/398>.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use verifyzimtohrli::json::parse_unique_str;

const RECIPE_SCHEMA: &str = "autograd-edges-recipe-v1";
const OBSERVATION_SCHEMA: &str = "autograd-edges-observation-v1";

const PINNED_VERSION: &str = "0.9.3";
const PINNED_WHEEL_SHA256: &str =
    "534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c";
const PINNED_INSTALLATION_HELPER_SHA256: &str =
    "37378fab58afa182f42a425715e311781dd1d1f54ebcf235986147abe05658bd";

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinPolicy {
    PinnedRelease,
    CandidateFormat,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ProvenanceInput {
    wheel_sha256: Option<String>,
    observer_sha256: Option<String>,
    installation_helper_sha256: Option<String>,
}

#[derive(Clone, Debug)]
struct CheckCliOptions {
    wheel_path: Option<PathBuf>,
    wheel_sha256: Option<String>,
    observer_path: Option<PathBuf>,
    observer_sha256: Option<String>,
    installation_helper_path: Option<PathBuf>,
    installation_sha256: Option<String>,
    pin_policy: PinPolicy,
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn discover_installation_helper(observer_path: &Path) -> Option<PathBuf> {
    let parent = observer_path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    for candidate in [
        parent.join("installation.py"),
        parent.join("verify_wheel.py"),
        parent.join("verification/verify_wheel.py"),
    ] {
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

fn parse_check_args(args: &[&str]) -> Result<CheckCliOptions, String> {
    let mut wheel_path: Option<PathBuf> = None;
    let mut wheel_sha256: Option<String> = None;
    let mut observer_path: Option<PathBuf> = None;
    let mut observer_sha256: Option<String> = None;
    let mut installation_helper_path: Option<PathBuf> = None;
    let mut installation_sha256: Option<String> = None;
    let mut allow_candidate_pins = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--wheel" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --wheel".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_path = Some(PathBuf::from(val));
            }
            "--wheel-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --wheel-sha256".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_sha256 = Some((*val).to_owned());
            }
            "--observer" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --observer".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_path = Some(PathBuf::from(val));
            }
            "--observer-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --observer-sha256".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_sha256 = Some((*val).to_owned());
            }
            "--installation-helper" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --installation-helper".into());
                };
                if installation_helper_path.is_some() || installation_sha256.is_some() {
                    return Err("duplicate --installation-helper / --installation-sha256 option".into());
                }
                installation_helper_path = Some(PathBuf::from(val));
            }
            "--installation-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --installation-sha256".into());
                };
                if installation_helper_path.is_some() || installation_sha256.is_some() {
                    return Err("duplicate --installation-helper / --installation-sha256 option".into());
                }
                installation_sha256 = Some((*val).to_owned());
            }
            "--allow-candidate-pins" => {
                allow_candidate_pins = true;
            }
            other => {
                return Err(format!(
                    "unsupported check option {other:?}; usage: autograd-edges-claims check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex>] [--installation-helper <path>|--installation-sha256 <hex>] [--allow-candidate-pins]"
                ));
            }
        }
        i += 1;
    }

    Ok(CheckCliOptions {
        wheel_path,
        wheel_sha256,
        observer_path,
        observer_sha256,
        installation_helper_path,
        installation_sha256,
        pin_policy: if allow_candidate_pins {
            PinPolicy::CandidateFormat
        } else {
            PinPolicy::PinnedRelease
        },
    })
}

fn resolve_cli_provenance(opts: &CheckCliOptions) -> Result<ProvenanceInput, String> {
    let wheel_sha256 = match (&opts.wheel_path, &opts.wheel_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => return Err("duplicate --wheel / --wheel-sha256 option".into()),
    };

    let observer_sha256 = match (&opts.observer_path, &opts.observer_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => return Err("duplicate --observer / --observer-sha256 option".into()),
    };

    let installation_helper_sha256 = match (
        &opts.installation_helper_path,
        &opts.installation_sha256,
        &opts.observer_path,
    ) {
        (Some(path), None, _) => Some(sha256_file(path)?),
        (None, Some(hex), _) => Some(hex.clone()),
        (None, None, Some(obs_path)) => {
            if let Some(helper) = discover_installation_helper(obs_path) {
                Some(sha256_file(&helper)?)
            } else if opts.pin_policy == PinPolicy::PinnedRelease {
                return Err(format!(
                    "missing sibling installation helper (installation.py or verify_wheel.py) beside observer {}",
                    obs_path.display()
                ));
            } else {
                None
            }
        }
        (None, None, None) => None,
        (Some(_), Some(_), _) => {
            return Err("duplicate --installation-helper / --installation-sha256 option".into());
        }
    };

    Ok(ProvenanceInput {
        wheel_sha256,
        observer_sha256,
        installation_helper_sha256,
    })
}

fn check_digest_pair(
    label: &str,
    cli: Option<&str>,
    obs: Option<&str>,
    require_cli: bool,
) -> Result<Option<String>, String> {
    if let Some(c) = cli
        && !is_lower_hex_64(c)
    {
        return Err(format!("invalid {label} (expected 64 lowercase hex): {c:?}"));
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
    let _observer_sha256 = check_digest_pair(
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
        if obs_version != PINNED_VERSION {
            return Err(format!(
                "torchzimtohrli_version mismatch: expected pinned {PINNED_VERSION:?}, observed {obs_version:?}"
            ));
        }
        let wheel = wheel_sha256
            .as_deref()
            .expect("require_cli guarantees Some(wheel_sha256)");
        if wheel != PINNED_WHEEL_SHA256 {
            return Err(format!(
                "wheel_sha256 mismatch: expected pinned {PINNED_WHEEL_SHA256}, observed {wheel}"
            ));
        }
        let Some(helper) = cli.installation_helper_sha256.as_deref() else {
            return Err(
                "missing CLI installation helper sha256 provenance (pass --installation-helper, --installation-sha256, or sibling installation.py/verify_wheel.py)"
                    .into(),
            );
        };
        if helper != PINNED_INSTALLATION_HELPER_SHA256 {
            return Err(format!(
                "installation helper sha256 mismatch: expected pinned {PINNED_INSTALLATION_HELPER_SHA256}, observed {helper}"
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
            return Err(format!("{label}: invalid IEEE-754 hex bits {:?}", self.bits));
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
        ((bits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52), raw_exp - 1022)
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
    if exp < -1022 {
        // Split once more so the power-of-two multiplier itself stays normal.
        x *= f64::from_bits((1023u64 - 512) << 52);
        exp += 512;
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
    let sgn = |x: f64| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 };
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
            *cell = if lo < hi { 2.0 * ((hi - lo) as f64) } else { 0.0 };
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

fn canonical_recipe_value() -> Value {
    json!({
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
    })
}

fn canonical_recipe_bytes() -> Vec<u8> {
    let mut s = serde_json::to_string(&canonical_recipe_value()).expect("serialize recipe");
    s.push('\n');
    s.into_bytes()
}

fn canonical_recipe_sha256() -> String {
    sha256_hex(&canonical_recipe_bytes())
}

fn check_close(label: &str, actual: f64, expected: f64, rtol: f64, atol: f64) -> Result<(), String> {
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

fn verify_case(case: &CaseObs) -> Result<(), String> {
    match case {
        CaseObs::DtwLocal(obs) => match (obs.id.as_str(), obs.mode.as_str()) {
            ("dtw-interior-r1", "raw") => {
                let d = [0.6, 0.8];
                let vr = [0.6, 0.8];
                let vt = [-0.8, 0.6];
                let (f, g, hr) = dtw_local_cost_derivs(&d, &vr);
                let (_, _, ht) = dtw_local_cost_derivs(&d, &vt);
                check_close("dtw-interior-r1.forward", obs.forward.decode("fwd")?, f, 1e-11, 1e-14)?;
                check_vec_close("dtw-interior-r1.grad1", &obs.grad1, &g, 1e-11, 1e-14)?;
                check_vec_close("dtw-interior-r1.hvp_radial", &obs.hvp_radial, &hr, 1e-10, 1e-14)?;
                check_vec_close("dtw-interior-r1.hvp_tangent", &obs.hvp_tangent, &ht, 1e-10, 1e-14)?;
                Ok(())
            }
            ("dtw-near-zero-r1e-6", "raw") => {
                let d = [6.0e-7, 8.0e-7];
                let vr = [0.6, 0.8];
                let vt = [-0.8, 0.6];
                let (f, g, hr) = dtw_local_cost_derivs(&d, &vr);
                let (_, _, ht) = dtw_local_cost_derivs(&d, &vt);
                check_close("dtw-near-zero.forward", obs.forward.decode("fwd")?, f, 1e-10, 1e-14)?;
                check_vec_close("dtw-near-zero.grad1", &obs.grad1, &g, 1e-10, 1e-14)?;
                check_vec_close("dtw-near-zero.hvp_radial", &obs.hvp_radial, &hr, 1e-10, 1e-14)?;
                check_vec_close("dtw-near-zero.hvp_tangent", &obs.hvp_tangent, &ht, 1e-10, 1e-14)?;
                Ok(())
            }
            ("dtw-smoothed-eps-zero", "eps_smoothed") => {
                let d = [0.0, 0.0];
                let vr = [1.0, 0.0];
                let vt = [0.0, 1.0];
                let (f, g, hr) = dtw_eps_cost_derivs(&d, 1.0e-6, &vr);
                let (_, _, ht) = dtw_eps_cost_derivs(&d, 1.0e-6, &vt);
                check_close("dtw-eps.forward", obs.forward.decode("fwd")?, f, 1e-10, 1e-14)?;
                check_vec_close("dtw-eps.grad1", &obs.grad1, &g, 1e-12, 1e-15)?;
                check_vec_close("dtw-eps.hvp_radial", &obs.hvp_radial, &hr, 1e-10, 1e-12)?;
                check_vec_close("dtw-eps.hvp_tangent", &obs.hvp_tangent, &ht, 1e-10, 1e-12)?;
                Ok(())
            }
            ("dtw-detached-identical-frames", "detached_route") => {
                check_close("dtw-detached.forward", obs.forward.decode("fwd")?, 0.0, 0.0, 0.0)?;
                check_vec_close("dtw-detached.grad1", &obs.grad1, &[0.0, 0.0], 0.0, 0.0)?;
                check_vec_close("dtw-detached.hvp_radial", &obs.hvp_radial, &[0.0, 0.0], 0.0, 0.0)?;
                check_vec_close("dtw-detached.hvp_tangent", &obs.hvp_tangent, &[0.0, 0.0], 0.0, 0.0)?;
                let Some(norm_obs) = &obs.detached_grad_norm else {
                    return Err("dtw-detached-identical-frames: missing detached_grad_norm".into());
                };
                check_close(
                    "dtw-detached.grad_norm",
                    norm_obs.decode("detached_grad_norm")?,
                    0.0,
                    0.0,
                    0.0,
                )?;
                Ok(())
            }
            (other_id, other_mode) => {
                Err(format!("unexpected DTW case id/mode ({other_id:?}, {other_mode:?})"))
            }
        },
        CaseObs::NsimSqrt(obs) => match (obs.id.as_str(), obs.mode.as_str()) {
            ("nsim-sqrt-zero-luminance", "intensity") => {
                let (val, g, h) = nsim_intensity_derivs(0.0, 2.5);
                let hv = mat_vec_2(&h, &[1.0, 1.0]);
                check_close("nsim-zero-lum.forward", obs.forward.decode("fwd")?, val, 1e-12, 1e-15)?;
                check_vec_close("nsim-zero-lum.grad1", &obs.grad1, &g, 1e-12, 1e-15)?;
                check_vec_close("nsim-zero-lum.rev2", &obs.rev_over_rev, &hv, 1e-11, 1e-15)?;
                check_vec_close("nsim-zero-lum.hvp", &obs.functional_hvp, &hv, 1e-11, 1e-15)?;
                check_vec_close("nsim-zero-lum.jvp_grad", &obs.jvp_of_grad, &hv, 1e-11, 1e-15)?;
                Ok(())
            }
            ("nsim-sqrt-subnormal-luminance", "intensity") => {
                let (val, g, h) = nsim_intensity_derivs(1.0e-20, 4.0e-20);
                let hv = mat_vec_2(&h, &[1.0, -0.5]);
                check_close("nsim-sub-lum.forward", obs.forward.decode("fwd")?, val, 1e-12, 1e-15)?;
                check_vec_close("nsim-sub-lum.grad1", &obs.grad1, &g, 1e-10, 1e-14)?;
                check_vec_close("nsim-sub-lum.rev2", &obs.rev_over_rev, &hv, 1e-10, 1e-14)?;
                check_vec_close("nsim-sub-lum.hvp", &obs.functional_hvp, &hv, 1e-10, 1e-14)?;
                check_vec_close("nsim-sub-lum.jvp_grad", &obs.jvp_of_grad, &hv, 1e-10, 1e-14)?;
                Ok(())
            }
            ("nsim-sqrt-zero-variance", "structure_base") => {
                let (val, g, h) = nsim_structure_base_derivs(0.0, 2.5, 0.0);
                let hv = mat_vec_3(&h, &[1.0, 1.0, 1.0]);
                check_close("nsim-zero-var.forward", obs.forward.decode("fwd")?, val, 1e-12, 1e-15)?;
                check_vec_close("nsim-zero-var.grad1", &obs.grad1, &g, 1e-12, 1e-15)?;
                check_vec_close("nsim-zero-var.rev2", &obs.rev_over_rev, &hv, 1e-12, 1e-15)?;
                check_vec_close("nsim-zero-var.hvp", &obs.functional_hvp, &hv, 1e-12, 1e-15)?;
                check_vec_close("nsim-zero-var.jvp_grad", &obs.jvp_of_grad, &hv, 1e-12, 1e-15)?;
                Ok(())
            }
            ("nsim-sqrt-normal-variance", "structure_base") => {
                let (val, g, h) = nsim_structure_base_derivs(1.5, 2.5, 1.2);
                let hv = mat_vec_3(&h, &[0.5, -0.25, 1.0]);
                check_close("nsim-norm-var.forward", obs.forward.decode("fwd")?, val, 1e-12, 1e-15)?;
                check_vec_close("nsim-norm-var.grad1", &obs.grad1, &g, 1e-11, 1e-14)?;
                check_vec_close("nsim-norm-var.rev2", &obs.rev_over_rev, &hv, 1e-11, 1e-14)?;
                check_vec_close("nsim-norm-var.hvp", &obs.functional_hvp, &hv, 1e-11, 1e-14)?;
                check_vec_close("nsim-norm-var.jvp_grad", &obs.jvp_of_grad, &hv, 1e-11, 1e-14)?;
                Ok(())
            }
            (other_id, other_mode) => {
                Err(format!("unexpected NSIM sqrt case id/mode ({other_id:?}, {other_mode:?})"))
            }
        },
        CaseObs::NsimClamp(obs) => match (obs.id.as_str(), obs.region.as_str()) {
            ("nsim-clamp-left", "left") => {
                let (val, d1_l, _, d2_l, _) = nsim_clamp_pow_derivs(NSIM_STRUCTURE_FLOOR - 1.0e-4);
                check_close("nsim-clamp-left.forward", obs.forward.decode("fwd")?, val, 1e-12, 1e-15)?;
                check_close("nsim-clamp-left.grad1", obs.grad1.decode("g1")?, d1_l, 0.0, 0.0)?;
                check_close("nsim-clamp-left.grad2", obs.grad2.decode("g2")?, d2_l, 0.0, 0.0)?;
                Ok(())
            }
            ("nsim-clamp-kink", "kink") => {
                let (val, d1_l, d1_r, _, _) = nsim_clamp_pow_derivs(NSIM_STRUCTURE_FLOOR);
                check_close("nsim-clamp-kink.forward", obs.forward.decode("fwd")?, val, 1e-12, 1e-15)?;
                let g1 = obs.grad1.decode("g1")?;
                if !g1.is_finite() || g1 < d1_l - 1e-12 || g1 > d1_r + 1e-12 {
                    return Err(format!(
                        "nsim-clamp-kink.grad1: {g1} outside Clarke subdifferential [{d1_l}, {d1_r}]"
                    ));
                }
                let g2 = obs.grad2.decode("g2")?;
                if !g2.is_finite() {
                    return Err(format!("nsim-clamp-kink.grad2: expected finite, got {g2}"));
                }
                Ok(())
            }
            ("nsim-clamp-right", "right") => {
                let (val, _, d1_r, _, d2_r) = nsim_clamp_pow_derivs(NSIM_STRUCTURE_FLOOR + 1.0e-4);
                check_close("nsim-clamp-right.forward", obs.forward.decode("fwd")?, val, 1e-12, 1e-15)?;
                check_close("nsim-clamp-right.grad1", obs.grad1.decode("g1")?, d1_r, 1e-11, 1e-14)?;
                check_close("nsim-clamp-right.grad2", obs.grad2.decode("g2")?, d2_r, 1e-11, 1e-14)?;
                Ok(())
            }
            (other_id, other_region) => {
                Err(format!("unexpected NSIM clamp case id/region ({other_id:?}, {other_region:?})"))
            }
        },
        CaseObs::TrailingSum(obs) => {
            if obs.id != "trailing-sum-w8-n20" {
                return Err(format!("unexpected trailing_sum case id {:?}", obs.id));
            }
            let x = [
                0.5, -0.25, 1.0, 0.125, -0.5, 0.75, 0.25, -0.125, 0.5, 0.25, -0.75, 0.125, 0.5,
                -0.25, 1.0, 0.25, -0.5, 0.125, 0.75, -0.25,
            ];
            let g_out = [
                1.0, 0.5, -0.5, 0.25, 0.0, 0.75, -0.25, 0.5, 0.25, -0.5, 1.0, 0.0, -0.25, 0.5,
                0.25, 0.125, -0.5, 0.25, 0.5, -0.25,
            ];
            let v = [
                0.25, -0.5, 0.75, 0.125, -0.25, 0.5, -0.75, 0.25, 0.5, -0.125, 0.25, -0.5, 0.75,
                0.25, -0.5, 0.125, 0.5, -0.25, 0.25, -0.5,
            ];
            let w = 8;
            let fwd = trailing_sum_forward(&x, w);
            let vjp = trailing_sum_vjp(&g_out, w);
            let jvp = trailing_sum_jvp(&v, w);
            let zeros = vec![0.0; x.len()];
            let quad_hvp = trailing_sum_quad_hvp(&v, w);

            check_vec_close("trailing-sum.forward", &obs.forward, &fwd, 1e-12, 1e-14)?;
            check_vec_close("trailing-sum.vjp", &obs.vjp, &vjp, 1e-12, 1e-14)?;
            check_vec_close("trailing-sum.jvp", &obs.jvp, &jvp, 1e-12, 1e-14)?;
            check_vec_close(
                "trailing-sum.isolated_vjp_prefix",
                &obs.isolated_vjp_prefix,
                &vjp[..8],
                1e-12,
                1e-14,
            )?;
            check_vec_close("trailing-sum.linear_hvp", &obs.linear_hvp, &zeros, 0.0, 1e-15)?;
            check_vec_close("trailing-sum.quad_rev2", &obs.quad_rev_over_rev, &quad_hvp, 1e-12, 1e-14)?;
            check_vec_close("trailing-sum.quad_hvp", &obs.quad_hvp, &quad_hvp, 1e-12, 1e-14)?;
            check_vec_close("trailing-sum.quad_vhp", &obs.quad_vhp, &quad_hvp, 1e-12, 1e-14)?;
            check_vec_close("trailing-sum.quad_jvp_grad", &obs.quad_jvp_of_grad, &quad_hvp, 1e-12, 1e-14)?;
            Ok(())
        }
        CaseObs::Rescale(obs) => match (obs.id.as_str(), obs.mode.as_str()) {
            ("rescale-tiny-peaks", "tiny") => {
                let (fa, fb, g, h) = rescale_factor_derivs(1.0e-38, 2.0e-38);
                let hv = mat_vec_2(&h, &[1.0e-38, -0.5e-38]);
                check_close("rescale-tiny.fa", obs.factor_a.decode("fa")?, fa, 1e-11, 1e-15)?;
                check_close("rescale-tiny.fb", obs.factor_b.decode("fb")?, fb, 1e-11, 1e-15)?;
                check_vec_close("rescale-tiny.grad_a", &obs.grad_a, &g, 1e-10, 1e-15)?;
                check_vec_close("rescale-tiny.hvp_a", &obs.hvp_a, &hv, 1e-10, 1e-15)?;
                Ok(())
            }
            ("rescale-zero-peak-inactive", "inactive_zero") => {
                check_close("rescale-zero.fa", obs.factor_a.decode("fa")?, 1.0, 0.0, 0.0)?;
                check_close("rescale-zero.fb", obs.factor_b.decode("fb")?, 1.0, 0.0, 0.0)?;
                check_vec_close("rescale-zero.grad_a", &obs.grad_a, &[0.0, 0.0], 0.0, 0.0)?;
                check_vec_close("rescale-zero.hvp_a", &obs.hvp_a, &[0.0, 0.0], 0.0, 0.0)?;
                Ok(())
            }
            ("rescale-peak-tie-clarke", "tie") => {
                let (fa, fb, g, h) = rescale_factor_derivs(1.0, 1.0);
                let hv = mat_vec_2(&h, &[1.0, -1.0]);
                check_close("rescale-tie.fa", obs.factor_a.decode("fa")?, fa, 1e-12, 1e-15)?;
                check_close("rescale-tie.fb", obs.factor_b.decode("fb")?, fb, 1e-12, 1e-15)?;
                check_vec_close("rescale-tie.grad_a", &obs.grad_a, &g, 1e-11, 1e-14)?;
                check_vec_close("rescale-tie.hvp_a", &obs.hvp_a, &hv, 1e-11, 1e-14)?;
                let Some(tie_obs) = &obs.tie_grad_peak else {
                    return Err("rescale-peak-tie-clarke: missing tie_grad_peak".into());
                };
                let tie_g = tie_obs.decode("tie_grad_peak")?;
                let lo = -5.6 * SCALE_UP;
                let hi = -5.6 * SCALE_DOWN;
                if !tie_g.is_finite() || tie_g < lo - 1e-6 || tie_g > hi + 1e-6 {
                    return Err(format!(
                        "rescale-peak-tie-clarke.tie_grad_peak: {tie_g} outside Clarke interval [{lo}, {hi}]"
                    ));
                }
                Ok(())
            }
            (other_id, other_mode) => {
                Err(format!("unexpected rescale case id/mode ({other_id:?}, {other_mode:?})"))
            }
        },
        CaseObs::Mos(obs) => match obs.id.as_str() {
            "mos-reject-negative" => {
                if !obs.rejected {
                    return Err("mos-reject-negative: expected negative distance to be rejected".into());
                }
                if obs.error_type.as_deref() != Some("ValueError") {
                    return Err(format!(
                        "mos-reject-negative: expected ValueError, got {:?}",
                        obs.error_type
                    ));
                }
                Ok(())
            }
            id @ ("mos-at-zero" | "mos-past-f32-overflow" | "mos-far-tail-10" | "mos-far-tail-100") => {
                if obs.rejected {
                    return Err(format!("{id}: unexpectedly rejected"));
                }
                let d = match id {
                    "mos-at-zero" => 0.0,
                    "mos-past-f32-overflow" => 1.37,
                    "mos-far-tail-10" => 10.0,
                    "mos-far-tail-100" => 100.0,
                    _ => unreachable!(),
                };
                let (val, d1, d2) = mos_derivs(d)?;
                let fwd = obs.forward.as_ref().ok_or_else(|| format!("{id}: missing forward"))?.decode("fwd")?;
                let g1 = obs.grad1.as_ref().ok_or_else(|| format!("{id}: missing grad1"))?.decode("g1")?;
                let r2 = obs.rev_over_rev.as_ref().ok_or_else(|| format!("{id}: missing rev2"))?.decode("rev2")?;
                let hvp = obs.functional_hvp.as_ref().ok_or_else(|| format!("{id}: missing hvp"))?.decode("hvp")?;
                let jg = obs.jvp_of_grad.as_ref().ok_or_else(|| format!("{id}: missing jvp_grad"))?.decode("jg")?;

                check_close(&format!("{id}.forward"), fwd, val, 1e-12, 1e-15)?;
                check_close(&format!("{id}.grad1"), g1, d1, 1e-11, 1e-15)?;
                check_close(&format!("{id}.rev2"), r2, d2, 1e-11, 1e-15)?;
                check_close(&format!("{id}.hvp"), hvp, d2, 1e-11, 1e-15)?;
                check_close(&format!("{id}.jvp_grad"), jg, d2, 1e-11, 1e-15)?;
                Ok(())
            }
            other => Err(format!("unexpected MOS case id {other:?}")),
        },
    }
}

fn expected_case_ids() -> [&'static str; 20] {
    [
        "dtw-interior-r1",
        "dtw-near-zero-r1e-6",
        "dtw-smoothed-eps-zero",
        "dtw-detached-identical-frames",
        "nsim-sqrt-zero-luminance",
        "nsim-sqrt-subnormal-luminance",
        "nsim-sqrt-zero-variance",
        "nsim-sqrt-normal-variance",
        "nsim-clamp-left",
        "nsim-clamp-kink",
        "nsim-clamp-right",
        "trailing-sum-w8-n20",
        "rescale-tiny-peaks",
        "rescale-zero-peak-inactive",
        "rescale-peak-tie-clarke",
        "mos-at-zero",
        "mos-past-f32-overflow",
        "mos-far-tail-10",
        "mos-far-tail-100",
        "mos-reject-negative",
    ]
}

fn verify_observation_json(
    raw_json: &str,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<(), String> {
    let parsed = parse_unique_str(raw_json).map_err(|e| format!("invalid observation JSON: {e}"))?;
    let obs: AutogradEdgesObservation =
        serde_json::from_value(parsed).map_err(|e| format!("schema decode failed: {e}"))?;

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
        return Err("missing runtime provenance field (python / torch / torchzimtohrli_version)".into());
    }

    verify_provenance(
        &obs.torchzimtohrli_version,
        obs.wheel_sha256.as_deref(),
        obs.observer_sha256.as_deref(),
        cli,
        pin_policy,
    )?;

    let expected_ids = expected_case_ids();
    if obs.results.len() != expected_ids.len() {
        return Err(format!(
            "results count mismatch: expected {}, observed {}",
            expected_ids.len(),
            obs.results.len()
        ));
    }
    for (idx, (case, expected_id)) in obs.results.iter().zip(expected_ids).enumerate() {
        if case.id() != expected_id {
            return Err(format!(
                "results[{idx}]: expected case id {expected_id:?}, observed {:?}",
                case.id()
            ));
        }
        verify_case(case)?;
    }
    Ok(())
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
        0.5, -0.25, 1.0, 0.125, -0.5, 0.75, 0.25, -0.125, 0.5, 0.25, -0.75, 0.125, 0.5, -0.25,
        1.0, 0.25, -0.5, 0.125, 0.75, -0.25,
    ];
    let g_out = [
        1.0, 0.5, -0.5, 0.25, 0.0, 0.75, -0.25, 0.5, 0.25, -0.5, 1.0, 0.0, -0.25, 0.5, 0.25,
        0.125, -0.5, 0.25, 0.5, -0.25,
    ];
    let v = [
        0.25, -0.5, 0.75, 0.125, -0.25, 0.5, -0.75, 0.25, 0.5, -0.125, 0.25, -0.5, 0.75, 0.25,
        -0.5, 0.125, 0.5, -0.25, 0.25, -0.5,
    ];
    let ts_fwd = trailing_sum_forward(&x, 8);
    let ts_vjp = trailing_sum_vjp(&g_out, 8);
    let ts_jvp = trailing_sum_jvp(&v, 8);
    let ts_quad = trailing_sum_quad_hvp(&v, 8);

    let (rt_fa, rt_fb, rt_g, rt_h) = rescale_factor_derivs(1.0e-38, 2.0e-38);
    let rt_hv = mat_vec_2(&rt_h, &[1.0e-38, -0.5e-38]);
    let (rk_fa, rk_fb, rk_g, rk_h) = rescale_factor_derivs(1.0, 1.0);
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

    AutogradEdgesObservation {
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
            }),
            CaseObs::DtwLocal(DtwLocalObs {
                id: "dtw-near-zero-r1e-6".into(),
                mode: "raw".into(),
                forward: F64Obs::from_f64(dtw2_f),
                grad1: enc_vec(&dtw2_g),
                hvp_radial: enc_vec(&dtw2_hr),
                hvp_tangent: enc_vec(&dtw2_ht),
                detached_grad_norm: None,
            }),
            CaseObs::DtwLocal(DtwLocalObs {
                id: "dtw-smoothed-eps-zero".into(),
                mode: "eps_smoothed".into(),
                forward: F64Obs::from_f64(dtw3_f),
                grad1: enc_vec(&dtw3_g),
                hvp_radial: enc_vec(&dtw3_hr),
                hvp_tangent: enc_vec(&dtw3_ht),
                detached_grad_norm: None,
            }),
            CaseObs::DtwLocal(DtwLocalObs {
                id: "dtw-detached-identical-frames".into(),
                mode: "detached_route".into(),
                forward: F64Obs::from_f64(0.0),
                grad1: enc_vec(&[0.0, 0.0]),
                hvp_radial: enc_vec(&[0.0, 0.0]),
                hvp_tangent: enc_vec(&[0.0, 0.0]),
                detached_grad_norm: Some(F64Obs::from_f64(0.0)),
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
            }),
            CaseObs::Rescale(RescaleObs {
                id: "rescale-tiny-peaks".into(),
                mode: "tiny".into(),
                factor_a: F64Obs::from_f64(rt_fa),
                factor_b: F64Obs::from_f64(rt_fb),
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
                factor_a: F64Obs::from_f64(rk_fa),
                factor_b: F64Obs::from_f64(rk_fb),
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
    }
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
        let (_, gm_e, _) = dtw_eps_cost_derivs(&[-h_eps * v_eps[0], -h_eps * v_eps[1]], eps, &v_eps);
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
        if !(sv.is_finite() && sv > 0.0 && sd1.is_finite() && sd1 > 0.0 && sd2.is_finite() && sd2 < 0.0)
        {
            return Err("safe_sqrt_derivs failed on binary32 smallest subnormal".into());
        }
        if sd2.abs() <= f64::from(f32::MAX) {
            return Err("expected 2nd derivative of sqrt at f32::from_bits(1) to exceed f32::MAX".into());
        }
        // Binary64 central finite-difference check for intensity and structure_base.
        let h = 1.0e-5;
        let (a0, b0) = (2.5, 3.0);
        let (_, ig, ih) = nsim_intensity_derivs(a0, b0);
        let va = [0.7, -0.4];
        let (ip, igp, _) = nsim_intensity_derivs(a0 + h * va[0], b0 + h * va[1]);
        let (im, igm, _) = nsim_intensity_derivs(a0 - h * va[0], b0 - h * va[1]);
        check_close("nsim_int.fd_1st", ig[0] * va[0] + ig[1] * va[1], (ip - im) / (2.0 * h), 1e-7, 1e-10)?;
        let ihv = mat_vec_2(&ih, &va);
        for k in 0..2 {
            check_close(&format!("nsim_int.fd_hvp[{k}]"), ihv[k], (igp[k] - igm[k]) / (2.0 * h), 1e-7, 1e-10)?;
        }

        let (va0, vb0, cov0) = (1.5, 2.5, 1.2);
        let (_, sg, sh) = nsim_structure_base_derivs(va0, vb0, cov0);
        let vs = [0.5, -0.25, 0.8];
        let (sp, sgp, _) = nsim_structure_base_derivs(va0 + h * vs[0], vb0 + h * vs[1], cov0 + h * vs[2]);
        let (sm, sgm, _) = nsim_structure_base_derivs(va0 - h * vs[0], vb0 - h * vs[1], cov0 - h * vs[2]);
        check_close(
            "nsim_struct.fd_1st",
            sg[0] * vs[0] + sg[1] * vs[1] + sg[2] * vs[2],
            (sp - sm) / (2.0 * h),
            1e-7,
            1e-10,
        )?;
        let shv = mat_vec_3(&sh, &vs);
        for k in 0..3 {
            check_close(&format!("nsim_struct.fd_hvp[{k}]"), shv[k], (sgp[k] - sgm[k]) / (2.0 * h), 1e-7, 1e-10)?;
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
        check_close("nsim_clamp.right_d1_fd", d1r, (frp - frm) / (2.0 * h), 1e-7, 1e-10)?;
        check_close("nsim_clamp.right_d2_fd", d2r, (d1rp - d1rm) / (2.0 * h), 1e-7, 1e-10)?;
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
            check_close(&format!("trailing_sum.hvp[{i}]"), hvp_fn[i], explicit_hv, 1e-13, 1e-15)?;
        }

        // Causal isolation: poisoning g_out[15] with NaN/Inf/1e8 leaves vjp[0..8] unchanged.
        for poison in [1.0e8, f64::INFINITY, f64::NAN] {
            let mut g_poisoned = g_out.clone();
            g_poisoned[15] = poison;
            let vjp_poisoned = trailing_sum_vjp(&g_poisoned, w);
            for s in 0..8 {
                if vjp_poisoned[s].to_bits() != jtg[s].to_bits() {
                    return Err(format!("trailing_sum causal isolation failed at s={s} for {poison}"));
                }
            }
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 5a. RescaleToMatchEnergy: Euler homogeneity, subnormal peaks, finite diffs
    // -----------------------------------------------------------------------
    {
        for (a, b) in [(2.0, 1.0), (1.0, 3.0), (1.0e-38, 2.0e-38), (1.0e-140, 3.0e-140)] {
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
        check_close("rescale.fd_1st", g[0] * v[0] + g[1] * v[1], (fp - fm) / (2.0 * h), 1e-8, 1e-12)?;
        let hv = mat_vec_2(&hmat, &v);
        for k in 0..2 {
            check_close(&format!("rescale.fd_hvp[{k}]"), hv[k], (gp[k] - gm[k]) / (2.0 * h), 1e-7, 1e-12)?;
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
        if !(m137.is_finite() && d1_137.is_finite() && d1_137 < 0.0 && d2_137.is_finite() && d2_137 > 0.0) {
            return Err("mos_derivs(1.37) expected finite negative d1 and positive d2".into());
        }
        if mos_derivs(-1.0e-6).is_ok() || mos_derivs(f64::NAN).is_ok() || mos_derivs(f64::INFINITY).is_ok() {
            return Err("mos_derivs must reject negative and nonfinite distances".into());
        }
        positive += 1;
    }

    // -----------------------------------------------------------------------
    // 6. Full JSON schema round-trip + planted-mistake negative controls
    // -----------------------------------------------------------------------
    let synth_obs_sha = "a".repeat(64);
    let baseline = synthetic_valid_observation(&synth_obs_sha);
    let baseline_json = serde_json::to_string(&baseline).expect("serialize baseline");
    let prov = ProvenanceInput {
        wheel_sha256: Some(PINNED_WHEEL_SHA256.into()),
        observer_sha256: Some(synth_obs_sha.clone()),
        installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
    };
    verify_observation_json(&baseline_json, &prov, PinPolicy::PinnedRelease)?;
    verify_observation_json(&baseline_json, &ProvenanceInput::default(), PinPolicy::CandidateFormat)?;
    positive += 1;

    let mut expect_reject = |label: &str, raw: &str, cli: &ProvenanceInput, policy: PinPolicy, needle: &str| -> Result<(), String> {
        match verify_observation_json(raw, cli, policy) {
            Ok(()) => Err(format!("planted negative control '{label}' unexpectedly passed")),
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
    expect_reject("dtw_radial_sign_flip", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "dtw-interior-r1.hvp_radial")?;

    // Neg 2: DTW detached identical frames leaking nonzero gradient.
    let mut bad = baseline.clone();
    if let CaseObs::DtwLocal(ref mut x) = bad.results[3] {
        x.detached_grad_norm = Some(F64Obs::from_f64(1.0e-6));
    }
    expect_reject("dtw_detached_leak", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "dtw-detached.grad_norm")?;

    // Neg 3: NSIM zero luminance producing NaN in HVP (unmasked 0 * inf).
    let mut bad = baseline.clone();
    if let CaseObs::NsimSqrt(ref mut x) = bad.results[4] {
        x.functional_hvp[0] = F64Obs::from_f64(f64::NAN);
    }
    expect_reject("nsim_zero_lum_nan", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "nsim-zero-lum.hvp")?;

    // Neg 4: NSIM zero variance leaking nonzero variance gradient.
    let mut bad = baseline.clone();
    if let CaseObs::NsimSqrt(ref mut x) = bad.results[6] {
        x.grad1[0] = F64Obs::from_f64(1.0e-3);
    }
    expect_reject("nsim_zero_var_grad", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "nsim-zero-var.grad1")?;

    // Neg 5: NSIM clamp kink subgradient outside [0, P_1 * C_8^(P_1 - 1)].
    let mut bad = baseline.clone();
    if let CaseObs::NsimClamp(ref mut x) = bad.results[9] {
        x.grad1 = F64Obs::from_f64(0.5);
    }
    expect_reject("nsim_clamp_kink_oob", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "Clarke subdifferential")?;

    // Neg 6: NSIM clamp left region leaking nonzero 2nd derivative.
    let mut bad = baseline.clone();
    if let CaseObs::NsimClamp(ref mut x) = bad.results[8] {
        x.grad2 = F64Obs::from_f64(-1.0e-5);
    }
    expect_reject("nsim_clamp_left_nonzero_d2", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "nsim-clamp-left.grad2")?;

    // Neg 7: _TrailingSum linear HVP violating zero-Hessian property.
    let mut bad = baseline.clone();
    if let CaseObs::TrailingSum(ref mut x) = bad.results[11] {
        x.linear_hvp[0] = F64Obs::from_f64(1.0e-6);
    }
    expect_reject("trailing_sum_nonzero_lin_hvp", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "trailing-sum.linear_hvp")?;

    // Neg 8: _TrailingSum causal isolation poisoned by NaN at t = 15.
    let mut bad = baseline.clone();
    if let CaseObs::TrailingSum(ref mut x) = bad.results[11] {
        x.isolated_vjp_prefix[0] = F64Obs::from_f64(f64::NAN);
    }
    expect_reject("trailing_sum_poisoned_vjp", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "trailing-sum.isolated_vjp_prefix")?;

    // Neg 9: _TrailingSum jvp(grad) disagreeing with rev-over-rev on quadratic loss.
    let mut bad = baseline.clone();
    if let CaseObs::TrailingSum(ref mut x) = bad.results[11] {
        x.quad_jvp_of_grad[3] = F64Obs::from_f64(x.quad_jvp_of_grad[3].decode("q").unwrap() + 0.01);
    }
    expect_reject("trailing_sum_quad_jvp_mismatch", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "trailing-sum.quad_jvp_grad")?;

    // Neg 10: Rescale peak tie outside Clarke generalized Jacobian.
    let mut bad = baseline.clone();
    if let CaseObs::Rescale(ref mut x) = bad.results[14] {
        x.tie_grad_peak = Some(F64Obs::from_f64(0.0));
    }
    expect_reject("rescale_tie_outside_clarke", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "Clarke interval")?;

    // Neg 11: Rescale inactive zero peak producing NaN gradient.
    let mut bad = baseline.clone();
    if let CaseObs::Rescale(ref mut x) = bad.results[13] {
        x.grad_a[0] = F64Obs::from_f64(f64::NAN);
    }
    expect_reject("rescale_zero_nan", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "rescale-zero.grad_a")?;

    // Neg 12: zimtohrli_to_mos at d = 1.37 producing NaN backward (naive exp(+c d) overflow).
    let mut bad = baseline.clone();
    if let CaseObs::Mos(ref mut x) = bad.results[16] {
        x.grad1 = Some(F64Obs::from_f64(f64::NAN));
    }
    expect_reject("mos_137_nan_grad", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "mos-past-f32-overflow.grad1")?;

    // Neg 13: zimtohrli_to_mos silently accepting negative distance.
    let mut bad = baseline.clone();
    if let CaseObs::Mos(ref mut x) = bad.results[19] {
        x.rejected = false;
    }
    expect_reject("mos_accept_negative", &serde_json::to_string(&bad).unwrap(), &prov, PinPolicy::PinnedRelease, "mos-reject-negative")?;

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
    expect_reject("tampered_wheel_sha", &baseline_json, &bad_prov, PinPolicy::PinnedRelease, "wheel_sha256 mismatch")?;

    // Neg 16: Duplicate JSON key rejected.
    let dup = baseline_json.replacen(
        r#""schema":"#,
        r#""schema":"autograd-edges-observation-v1","schema":"#,
        1,
    );
    expect_reject("duplicate_json_key", &dup, &prov, PinPolicy::PinnedRelease, "duplicate JSON key")?;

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
        ["--controls"] => match run_controls() {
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
            let opts = match parse_check_args(rest) {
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
                Ok(()) => {
                    println!(
                        "Verified autograd-edges-observation-v1 ({} cases, policy={:?}).",
                        expected_case_ids().len(),
                        opts.pin_policy
                    );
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
                "usage: autograd-edges-claims <inputs | --controls | check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex>] [--installation-helper <path>|--installation-sha256 <hex>] [--allow-candidate-pins]>"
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
        assert_eq!(neg, 16);
    }

    #[test]
    fn recipe_is_valid_unique_key_json_with_twenty_cases() {
        let raw = String::from_utf8(canonical_recipe_bytes()).unwrap();
        let parsed = parse_unique_str(&raw).unwrap();
        assert_eq!(parsed["schema"], RECIPE_SCHEMA);
        assert_eq!(parsed["cases"].as_array().unwrap().len(), 20);
    }
}
