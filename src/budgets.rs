//! Validate both device decisions and keep the exact policies we authenticated.
use crate::{
    holdout::read_pinned,
    json::parse_record,
    odaq::{ScorePolicy, score_policy, validate_manifest},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, path::Path};

/// Exact binary32 representation of `2^-24` (`5.960464477539063e-8_f32`), the
/// single-ULP quantum below `1.0_f32` exposed by `1.0f - NSIM` on identical
/// silence or near-zero pairs under cross-ISA/FMA perturbations and stochastic
/// rounding.
pub const SILENCE_CANCELLATION_FLOOR_BITS: u32 = 0x3380_0000;

/// Value of [`SILENCE_CANCELLATION_FLOOR_BITS`] (`2^-24_f32`).
pub const SILENCE_CANCELLATION_FLOOR: f32 = f32::from_bits(SILENCE_CANCELLATION_FLOOR_BITS);

/// Stock Highway cross-ISA / FMA dispersion measured on unpinned builds
/// (`verifyzimtohrli#307`), kept strictly separate from our pinned `0 ULP`
/// static `HWY_SSE2` (`-ffp-contract=off`) build parity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StockCrossIsaDispersion {
    /// Pinned production baseline target (`HWY_STATIC_TARGET == HWY_SSE2`, `-ffp-contract=off`).
    pub pinned_baseline_target: &'static str,
    /// Pinned production build parity across repeated runs and GCC/Clang SSE2-SSE4 builds (`0` ULP).
    pub pinned_sse2_ulp_spread: u32,
    /// Step size of observed finite cross-ISA / FMA divergences (`2^-24`, `0x33800000`).
    pub stock_quantum_bits: u32,
    /// Maximum observed integer multiple of `2^-24` across stock AVX2/AVX3/EMU128/FMA-fast sweeps.
    pub stock_max_quantum_steps: u32,
}

/// Measured separation between pinned `0 ULP` SSE2 parity and stock cross-ISA/FMA dispersion.
pub const STOCK_CROSS_ISA_DISPERSION: StockCrossIsaDispersion = StockCrossIsaDispersion {
    pinned_baseline_target: "SSE2",
    pinned_sse2_ulp_spread: 0,
    stock_quantum_bits: SILENCE_CANCELLATION_FLOOR_BITS,
    stock_max_quantum_steps: 2,
};

/// Result of comparing Google C++ `WindowMean` / `torchzimtohrli::_TrailingSum`
/// prefix-sum variance against an independent direct active-window oracle on a
/// 1-channel leading-spike sequence (`torchzimtohrli#289`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefixSumParityObservation {
    /// Post-spike variance computed by binary32 prefix-sum subtraction (shared by Google C++ and torchzimtohrli).
    pub prefix_sum_variance: f32,
    /// Post-spike variance computed by direct active-window binary32 summation (oracle).
    pub direct_window_variance: f32,
    /// Exact binary64 active-window variance (reference oracle).
    pub exact_f64_variance: f64,
}

/// Evaluate step-axis binary32 prefix-sum subtraction matching Google C++
/// `WindowMean` (`cpp/zimt/zimtohrli.h`) and `torchzimtohrli::_TrailingSum`.
pub fn prefix_sum_window_means(values: &[f32], window: usize) -> Vec<f32> {
    assert!(window > 0 && window <= values.len());
    let scale = (1.0_f64 / window as f64) as f32;
    let mut prefix = Vec::with_capacity(values.len());
    let mut running = 0.0_f32;
    for &value in values {
        running += value;
        prefix.push(running);
    }
    let mut means = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        let sum = if i < window {
            prefix[i]
        } else {
            prefix[i] - prefix[i - window]
        };
        means.push(sum * scale);
    }
    means
}

/// Evaluate direct active-window means without subtracting an expired prefix.
pub fn direct_window_means(values: &[f32], window: usize) -> Vec<f32> {
    assert!(window > 0 && window <= values.len());
    let scale = (1.0_f64 / window as f64) as f32;
    (0..values.len())
        .map(|i| {
            let start = (i + 1).saturating_sub(window);
            let sum: f32 = values[start..=i].iter().copied().sum();
            sum * scale
        })
        .collect()
}

/// Characterize the shared upstream prefix-sum cancellation at the final step
/// of a 1-channel leading-spike sequence (`values.len() >= 2 * window`),
/// distinguishing shared parity (`T == R`) from exact active-window oracle (`R != O`).
pub fn characterize_prefix_sum_spike(values: &[f32], window: usize) -> PrefixSumParityObservation {
    assert!(window > 0 && values.len() >= 2 * window);
    let last = values.len() - 1;

    let prefix_means = prefix_sum_window_means(values, window);
    let prefix_sq: Vec<f32> = values
        .iter()
        .zip(&prefix_means)
        .map(|(&x, &m)| {
            let d = x - m;
            d * d
        })
        .collect();
    let prefix_vars = prefix_sum_window_means(&prefix_sq, window);

    let direct_means = direct_window_means(values, window);
    let direct_sq: Vec<f32> = values
        .iter()
        .zip(&direct_means)
        .map(|(&x, &m)| {
            let d = x - m;
            d * d
        })
        .collect();
    let direct_vars = direct_window_means(&direct_sq, window);

    let start = values.len() - window;
    let exact_means: Vec<f64> = (0..values.len())
        .map(|i| {
            let s = (i + 1).saturating_sub(window);
            values[s..=i].iter().map(|&v| f64::from(v)).sum::<f64>() / window as f64
        })
        .collect();
    let exact_f64_variance = (start..=last)
        .map(|i| {
            let d = f64::from(values[i]) - exact_means[i];
            d * d
        })
        .sum::<f64>()
        / window as f64;

    PrefixSumParityObservation {
        prefix_sum_variance: prefix_vars[last],
        direct_window_variance: direct_vars[last],
        exact_f64_variance,
    }
}

pub struct CheckedRegistration {
    pub manifest_sha256: String,
    pub distinct_pcm_references: usize,
    pub distinct_pcm_pairs: usize,
    pub cpu: RegisteredPolicy,
    pub cuda: RegisteredPolicy,
}

pub struct RegisteredPolicy {
    pub sha256: String,
    pub policy: ScorePolicy,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    schema: String,
    profile: String,
    pins_sha256: String,
    manifest_sha256: String,
    grants_sha256: String,
    variability_sha256: String,
    cpu_vs_google: Decision,
    cuda_vs_google: Decision,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Decision {
    status: String,
    environment: String,
    justification: String,
    policy_sha256: String,
}

fn policy(dir: &Path, file: &str, decision: Decision) -> Result<RegisteredPolicy, &'static str> {
    if decision.status != "approved"
        || decision.environment.trim().is_empty()
        || decision.justification.trim().is_empty()
    {
        return Err("missing approved device decision");
    }
    let raw = read_pinned(&dir.join(file), &decision.policy_sha256)
        .map_err(|_| "missing or changed score policy")?;
    Ok(RegisteredPolicy {
        sha256: decision.policy_sha256,
        policy: score_policy(&raw)?,
    })
}

pub fn check(dir: &Path, pin: &str) -> Result<CheckedRegistration, &'static str> {
    let raw = read_pinned(&dir.join("registration.json"), pin)
        .map_err(|_| "missing or changed registration")?;
    let r: Registration = parse_record(&raw).map_err(|_| "invalid registration")?;
    let pins = include_bytes!("../adapters/reference/pins.json");
    if r.schema != "forward-budgets-v1"
        || r.profile != "google_latest"
        || r.pins_sha256 != format!("{:x}", Sha256::digest(pins))
    {
        return Err("wrong schema, Google profile or reference build");
    }
    let bytes = read_pinned(&dir.join("manifest.json"), &r.manifest_sha256)
        .map_err(|_| "missing or changed ODAQ manifest")?;
    let manifest = parse_record(&bytes).map_err(|_| "invalid ODAQ manifest")?;
    validate_manifest(&manifest).map_err(|_| "invalid ODAQ manifest")?;
    let mut references = HashSet::new();
    let mut pairs = HashSet::new();
    for pair in &manifest.pairs {
        references.insert(&pair.reference_sha256);
        pairs.insert((&pair.reference_sha256, &pair.estimate_sha256));
    }
    if references.len() != 22 {
        return Err("expected 22 distinct ODAQ PCM references");
    }
    if pairs.len() != 194 {
        return Err("expected 194 distinct ordered ODAQ PCM pairs");
    }
    for (name, hash) in [
        ("grants.json", &r.grants_sha256),
        ("variability", &r.variability_sha256),
    ] {
        let bytes = read_pinned(&dir.join(name), hash)
            .map_err(|_| "missing or changed registration input")?;
        if std::str::from_utf8(&bytes).is_ok_and(|text| text.trim().is_empty()) {
            return Err("empty registration input");
        }
    }
    let cpu = policy(dir, "cpu.json", r.cpu_vs_google)?;
    let cuda = policy(dir, "cuda.json", r.cuda_vs_google)?;
    if cpu.policy.id == cuda.policy.id && cpu.sha256 != cuda.sha256 {
        return Err("different policies reuse an ID");
    }
    Ok(CheckedRegistration {
        manifest_sha256: r.manifest_sha256,
        distinct_pcm_references: references.len(),
        distinct_pcm_pairs: pairs.len(),
        cpu,
        cuda,
    })
}
