//! Recompute the characterization counts from rows we copied out of the linked evidence.

use super::CharacterizationSummary;
use crate::budgets::STOCK_CROSS_ISA_DISPERSION;
use crate::json::parse_record;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

const EVIDENCE: &[u8] =
    include_bytes!("../../adapters/reference/characterization-evidence.json");
const DISAGREES: &str = "characterization counts disagree with the recorded evidence";

#[derive(Deserialize)]
struct Evidence {
    cross_isa_and_fma: CrossIsa,
    sanitizer_fuzz: Fuzz,
    stochastic_rounding: Rounding,
    numerical_stability_sanitizer: Nsan,
    bidirectional_torch_mirror: Mirror,
}

#[derive(Deserialize)]
struct CrossIsa {
    source: String,
    corpus_pairs: usize,
    trapped_pairs: usize,
    identical_pairs: usize,
    identical_pairs_zero: usize,
    builds: Vec<Build>,
    fma_only_differences: BTreeMap<String, usize>,
    failed_targets: Vec<String>,
}

#[derive(Deserialize)]
struct Build {
    target: String,
    different: usize,
    max_abs: f64,
}

#[derive(Deserialize)]
struct Fuzz {
    source: String,
    /// Planted defect and outcome.
    controls: Vec<(String, String)>,
    /// Fuzz target, executions and outcome.
    targets: Vec<(String, usize, String)>,
}

#[derive(Deserialize)]
struct Rounding {
    source: String,
    sse2_operations_millions: f64,
    emu128_operations_millions: f64,
}

#[derive(Deserialize)]
struct Nsan {
    source: String,
    compile_seconds: f64,
    /// Control and outcome. The clean control must give no warnings.
    controls: Vec<(String, String)>,
    /// Case, baseline binary32 word and NSan build's word.
    bit_exact: Vec<(String, String, String)>,
    /// SSE2 case, invalid loads and unknown loads.
    shadow_loads: Vec<(String, usize, usize)>,
}

#[derive(Deserialize)]
struct Mirror {
    source: String,
    /// Device, case, status, and the exception or returned value class.
    cases: Vec<(String, String, String, String)>,
}

/// Name the vector targets of one row. One build enabled FMA without selecting an
/// FMA target, so it counts as no target of its own.
fn targets(build: &Build) -> Vec<String> {
    if build.target.contains('+') {
        return Vec::new();
    }
    build.target.split(" / ").map(str::to_owned).collect()
}

fn decode(bytes: &[u8]) -> Result<Evidence, &'static str> {
    parse_record(bytes).map_err(|_| "invalid characterization evidence")
}

pub(super) fn check(summary: &CharacterizationSummary) -> Result<(), &'static str> {
    let evidence = decode(EVIDENCE)?;
    let lanes = &summary.lanes;

    let (cross, rows) = (&lanes.cross_isa_and_fma, &evidence.cross_isa_and_fma);
    let verified: BTreeSet<String> = rows.builds.iter().flat_map(targets).collect();
    let sse: usize = rows
        .builds
        .iter()
        .filter(|build| targets(build).iter().any(|t| t.contains("SSE")))
        .map(|build| build.different)
        .sum();
    // The evidence rounds each largest difference to three digits of a 2^-24 multiple.
    let steps = rows
        .builds
        .iter()
        .map(|build| (build.max_abs * f64::from(1_u32 << 24)).round() as u32)
        .max();
    let budget = STOCK_CROSS_ISA_DISPERSION;
    let cross_matches = cross.evidence == rows.source
        && cross.verified_targets.len() == verified.len()
        && BTreeSet::from_iter(cross.verified_targets.iter().cloned()) == verified
        && cross.expected_compile_fail_targets == rows.failed_targets
        && cross.identical_pair_zero_count == rows.identical_pairs_zero
        && cross.identical_pair_total == rows.identical_pairs
        && cross.sse2_to_sse4_divergence_count == sse
        && Some(cross.max_finite_step_ulp_of_one) == steps
        && cross.fma_only_divergence_counts == rows.fma_only_differences
        && cross.finite_pairs_without_traps == rows.corpus_pairs - rows.trapped_pairs
        && budget.stock_max_quantum_steps == cross.max_finite_step_ulp_of_one
        && format!("{:08x}", budget.stock_quantum_bits) == cross.silence_cancellation_quantum_bits;

    let (fuzz, rows) = (&lanes.sanitizer_fuzz, &evidence.sanitizer_fuzz);
    let caught = rows.controls.iter().filter(|(_, outcome)| outcome == "CAUGHT").count();
    let executions: usize = rows
        .targets
        .iter()
        .filter(|(_, _, outcome)| outcome == "PASS")
        .map(|(_, runs, _)| runs)
        .sum();
    let fuzz_matches = fuzz.evidence == rows.source
        && fuzz.planted_controls_caught == caught
        && fuzz.planted_controls_total == rows.controls.len()
        && fuzz.guarded_domain_executions == executions;

    let (rounding, rows) = (&lanes.stochastic_rounding, &evidence.stochastic_rounding);
    let (sse2, emu128) = (rows.sse2_operations_millions, rows.emu128_operations_millions);
    let within = ((sse2 - emu128).abs() / emu128 * 1000.0).ceil() / 10.0;
    let rounding_matches = rounding.evidence == rows.source
        && rounding.highway_sse2_ops_matched_emu128_within_pct == within;

    let (nsan, rows) = (
        &lanes.numerical_stability_sanitizer,
        &evidence.numerical_stability_sanitizer,
    );
    let (clean, planted): (Vec<_>, Vec<_>) =
        rows.controls.iter().partition(|(name, _)| name == "clean");
    let caught = planted.iter().filter(|(_, outcome)| outcome == "CAUGHT").count();
    let exact = rows.bit_exact.iter().filter(|(_, base, nsan)| base == nsan).count();
    let invalid: usize = rows.shadow_loads.iter().map(|(_, invalid, _)| invalid).sum();
    let nsan_matches = nsan.evidence == rows.source
        && nsan.compile_seconds == rows.compile_seconds
        && clean.len() == 1
        && clean[0].1 == "0_WARNINGS"
        && nsan.planted_controls_caught == caught
        && nsan.planted_controls_total == planted.len()
        && nsan.invalid_shadow_loads == invalid
        && nsan.bit_exact_cases == exact
        && nsan.bit_exact_total == rows.bit_exact.len();

    let (mirror, rows) = (&lanes.bidirectional_torch_mirror, &evidence.bidirectional_torch_mirror);
    let on = |device: &str| rows.cases.iter().filter(|(d, ..)| d == device).count();
    let public: Vec<_> = rows
        .cases
        .iter()
        .filter(|(_, case, ..)| case.contains("public") || case.ends_with("_metric"))
        .collect();
    let unfinished = public
        .iter()
        .filter(|(_, _, status, _)| status != "RAISED" && status != "RETURNED")
        .count();
    let nans = public.iter().filter(|(.., outcome)| outcome == "NaN").count();
    let mirror_matches = mirror.evidence == rows.source
        && mirror.cases_total == rows.cases.len() as u64
        && mirror.cpu_cases == on("cpu") as u64
        && mirror.cuda_cases == on("cuda") as u64
        && mirror.public_hangs_or_ooms == unfinished
        && mirror.public_unexpected_nans == nans;

    if cross_matches && fuzz_matches && rounding_matches && nsan_matches && mirror_matches {
        Ok(())
    } else {
        Err(DISAGREES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_count_cannot_replace_the_recorded_one() {
        let good = std::str::from_utf8(EVIDENCE).unwrap();
        let counts = |evidence: Evidence| evidence.cross_isa_and_fma.fma_only_differences;
        let recorded = counts(decode(EVIDENCE).unwrap());
        let key = r#""fma_only_differences": {"#;
        assert_eq!(good.matches(key).count(), 1);
        let planted = good.replacen(key, &format!(r#"{key}"AVX2": 9,"#), 1);
        // Serde alone keeps the last count and sees the recorded evidence.
        assert_eq!(counts(serde_json::from_str(&planted).unwrap()), recorded);
        assert!(decode(planted.as_bytes()).is_err());
    }
}
