#![forbid(unsafe_code)]
//! Deterministic executable claims and planted-mistake negative controls for
//! JASA Express Letters 6(10), 105205 (Oct 2026) Claims 4–8 and the binary32
//! unit-interval `[-1, 1]` boundary contract.
//!
//! Authority:
//! - Blind reading of JASA Express Letters 6(10), 105205 (doi:10.1121/10.0046909,
//!   recorded in turian/verifyzimtohrli#367) and frozen arXiv:2509.26133v1
//!   (`docs/publication/specification.md`).
//! - Pinned `google/zimtohrli` `bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`
//!   (`cpp/zimt/zimtohrli.h` and `cpp/zimt/zimtohrli.cc`).
//! - Companion Lean 4 theorems in `VerifyZimtohrli.lean` (checked by Lean
//!   Comparator against frozen `Challenge.lean` via
//!   `VerifyZimtohrli.jasa_and_unit_interval_claims`).
//!
//! Tracked in https://github.com/turian/verifyzimtohrli/issues/367 and
//! https://github.com/turian/verifyzimtohrli/issues/366.

use verifyzimtohrli::alignment::{Position, align, from_costs, nsim, valid_path};
use verifyzimtohrli::reference_claims::validate_reference_waveform;

// Pinned 130-entry center-frequency table from google/zimtohrli bca3c9cd
// (cpp/zimt/zimtohrli.h:85-105), giving 128 interior filterbank channels
// Freq(i) = K_FREQ[i + 1] for i in 0..128.
const K_FREQ: [f64; 130] = [
    17.858, 24.349, 33.199, 42.359, 51.839, 61.651, 71.805, 82.315,
    93.192, 104.449, 116.099, 128.157, 140.636, 153.552, 166.919, 180.754,
    195.072, 209.890, 225.227, 241.099, 257.527, 274.528, 292.124, 310.336,
    329.183, 348.690, 368.879, 389.773, 411.398, 433.778, 456.941, 480.914,
    505.725, 531.403, 557.979, 585.484, 613.950, 643.411, 673.902, 705.459,
    738.119, 771.921, 806.905, 843.111, 880.584, 919.366, 959.503, 1001.04,
    1044.03, 1088.53, 1134.58, 1182.24, 1231.57, 1282.62, 1335.46, 1390.14,
    1446.73, 1505.31, 1565.93, 1628.67, 1693.60, 1760.80, 1830.35, 1902.34,
    1976.84, 2053.94, 2133.74, 2216.33, 2301.81, 2390.27, 2481.83, 2576.58,
    2674.65, 2776.15, 2881.19, 2989.91, 3102.43, 3218.88, 3339.40, 3464.14,
    3593.23, 3726.84, 3865.12, 4008.23, 4156.35, 4309.64, 4468.30, 4632.49,
    4802.43, 4978.31, 5160.34, 5348.72, 5543.70, 5745.49, 5954.34, 6170.48,
    6394.18, 6625.70, 6865.32, 7113.31, 7369.97, 7635.61, 7910.53, 8195.06,
    8489.53, 8794.30, 9109.73, 9436.18, 9774.04, 10123.7, 10485.6, 10860.1,
    11247.8, 11648.9, 12064.2, 12493.9, 12938.7, 13399.0, 13875.3, 14368.4,
    14878.7, 15406.8, 15953.4, 16519.1, 17104.5, 17710.4, 18337.6, 18986.6,
    19658.3, 20352.7,
];

const JASA_WINDOW_BASE: f64 = 0.9996;
const JASA_BW_MAGIC: f64 = 0.7323;
const GOOGLE_WINDOW_BASE: f64 = 0.9996073584827937;
const GOOGLE_BW_MAGIC: f64 = 0.73227703638356523;

const GOOGLE_CORA: f64 = 0.5828284197882053;
const GOOGLE_CORB: f64 = 0.6310239126768997;

const JASA_DTW_P: f64 = 0.323;
const GOOGLE_DTW_P: f64 = 0.32264042946823823;

const JASA_MU_00: f64 = 0.904;
const GOOGLE_MU_00: f64 = 0.90394786214451761;

const JASA_C8: f64 = 0.633;
const JASA_P1: f64 = 0.258;
const GOOGLE_C8: f64 = 0.6325126087671703;
const GOOGLE_P1: f64 = 0.25808223975919764;
const GOOGLE_C1: f32 = 26.426389124321354;
const GOOGLE_C3: f32 = 1.9522719384622791;
const GOOGLE_INTENSITY_POWER: f32 = 1.0500187278772866;

fn glasberg_moore_erb_hz(freq_hz: f64) -> f64 {
    24.7 * (4.37 * freq_hz / 1000.0 + 1.0)
}

fn glasberg_moore_erb_rate(freq_hz: f64) -> f64 {
    21.4 * (4.37 * freq_hz / 1000.0 + 1.0).log10()
}

fn verify_filterbank_ordering(freqs: &[f64; 130], base: f64, magic: f64) -> Result<(), String> {
    let mut prev_freq = 0.0_f64;
    let mut prev_erb = 0.0_f64;
    let mut prev_rate = -1.0_f64;
    let mut prev_bw = 0.0_f64;
    let mut prev_decay = 1.0_f64;

    for i in 0..128 {
        let f_lo = freqs[i];
        let f_c = freqs[i + 1];
        let f_hi = freqs[i + 2];
        if !(f_lo < f_c && f_c < f_hi) {
            return Err(format!("non-monotone center frequencies at channel {i}"));
        }
        let erb = glasberg_moore_erb_hz(f_c);
        let rate = glasberg_moore_erb_rate(f_c);
        let bw = (f_hi * f_c).sqrt() - (f_lo * f_c).sqrt();
        let decay = base.powf(bw * magic);

        if !(decay > 0.0 && decay < 1.0) {
            return Err(format!("decay outside (0, 1) at channel {i}: {decay}"));
        }
        if i > 0 {
            if !(f_c > prev_freq && erb > prev_erb && rate > prev_rate) {
                return Err(format!("ERB ordering violated at channel {i}"));
            }
            if !(bw > prev_bw && decay < prev_decay) {
                return Err(format!(
                    "bandwidth/decay monotonicity violated at channel {i}: bw {prev_bw} -> {bw}, decay {prev_decay} -> {decay}"
                ));
            }
        }
        prev_freq = f_c;
        prev_erb = erb;
        prev_rate = rate;
        prev_bw = bw;
        prev_decay = decay;
    }
    Ok(())
}

#[test]
fn claim4_gammatone_bandwidth_monotonicity_and_erb_ordering() {
    assert_eq!(
        verify_filterbank_ordering(&K_FREQ, JASA_WINDOW_BASE, JASA_BW_MAGIC),
        Ok(())
    );
    assert_eq!(
        verify_filterbank_ordering(&K_FREQ, GOOGLE_WINDOW_BASE, GOOGLE_BW_MAGIC),
        Ok(())
    );

    // Planted-mistake negative control: swapping two adjacent filterbank channels
    // must break the strict ordering and monotonicity check.
    let mut swapped = K_FREQ;
    swapped.swap(24, 25);
    assert!(verify_filterbank_ordering(&swapped, JASA_WINDOW_BASE, JASA_BW_MAGIC).is_err());
    assert!(verify_filterbank_ordering(&swapped, GOOGLE_WINDOW_BASE, GOOGLE_BW_MAGIC).is_err());

    // Planted-mistake negative control: base >= 1.0 breaks decay in (0, 1).
    assert!(verify_filterbank_ordering(&K_FREQ, 1.0004, JASA_BW_MAGIC).is_err());
}

fn linear_gap_contract(a: f64, b: f64, w_a: f64, w_b: f64) -> (f64, f64) {
    (a + w_a * (b - a), b - w_b * (b - a))
}

fn power_rescale_peaks(max_a: f64, max_b: f64, cora: f64, corb: f64) -> (f64, f64) {
    let (ea, eb) = if max_a > max_b {
        (corb, cora)
    } else {
        (cora, corb)
    };
    let new_b = max_b * (max_a / max_b).powf(ea);
    let new_a = max_a * (max_b / max_a).powf(eb);
    (new_a, new_b)
}

fn verify_order_preserved(a: f64, b: f64, a_out: f64, b_out: f64) -> Result<(), &'static str> {
    if (a < b && a_out < b_out) || (a > b && a_out > b_out) {
        Ok(())
    } else {
        Err("peak order was not preserved")
    }
}

fn verify_order_reversed(a: f64, b: f64, a_out: f64, b_out: f64) -> Result<(), &'static str> {
    if (a < b && a_out > b_out) || (a > b && a_out < b_out) {
        Ok(())
    } else {
        Err("peak order was not reversed")
    }
}

#[test]
fn claim5_level_normalization_contraction_vs_google_peak_reversal() {
    for (a, b) in [(1.0_f64, 10.0_f64), (10.0_f64, 1.0_f64), (0.25_f64, 4.0_f64)] {
        // JASA 82% linear gap contraction preserves strict peak order with 0.18 gap.
        let (a_lin, b_lin) = linear_gap_contract(a, b, 0.41, 0.41);
        assert_eq!(verify_order_preserved(a, b, a_lin, b_lin), Ok(()));
        let ratio = (b_lin - a_lin).abs() / (b - a).abs();
        assert!((ratio - 0.18).abs() < 1e-12, "expected 0.18 gap ratio, got {ratio}");

        // Pinned Google bca3c9cd RescaleToMatchEnergy (cora + corb ~= 1.21385 > 1)
        // strictly reverses unequal positive peaks, with asymmetric individual peaks.
        let (a_cpp, b_cpp) = power_rescale_peaks(a, b, GOOGLE_CORA, GOOGLE_CORB);
        assert_eq!(verify_order_reversed(a, b, a_cpp, b_cpp), Ok(()));
        let (expected_a_cpp, expected_b_cpp) = if a < b {
            (
                a * (b / a).powf(GOOGLE_CORB),
                b * (a / b).powf(GOOGLE_CORA),
            )
        } else {
            (
                a * (b / a).powf(GOOGLE_CORA),
                b * (a / b).powf(GOOGLE_CORB),
            )
        };
        assert!(
            (a_cpp - expected_a_cpp).abs() < 1e-12 && (b_cpp - expected_b_cpp).abs() < 1e-12,
            "individual peak mismatch: got ({a_cpp}, {b_cpp}), expected ({expected_a_cpp}, {expected_b_cpp})"
        );
        let log_factor = (b_cpp.ln() - a_cpp.ln()) / (b.ln() - a.ln());
        let expected_log_factor = 1.0 - (GOOGLE_CORA + GOOGLE_CORB);
        assert!(
            (log_factor - expected_log_factor).abs() < 1e-12,
            "expected log separation factor {expected_log_factor}, got {log_factor}"
        );

        // Planted-mistake negative controls:
        // 1. Swapping GOOGLE_CORA and GOOGLE_CORB preserves their sum and order
        //    reversal, yet shifts both individual rescaled peaks and fails exact matching.
        let (a_swapped, b_swapped) = power_rescale_peaks(a, b, GOOGLE_CORB, GOOGLE_CORA);
        assert!((a_swapped - expected_a_cpp).abs() > 1e-2);
        assert!((b_swapped - expected_b_cpp).abs() > 1e-2);
        // 2. Google's overcorrected exponents fail the order-preservation check.
        assert!(verify_order_preserved(a, b, a_cpp, b_cpp).is_err());
        // 3. An 82% power contraction (cora = corb = 0.41) fails the reversal check.
        let (a_82, b_82) = power_rescale_peaks(a, b, 0.41, 0.41);
        assert!(verify_order_reversed(a, b, a_82, b_82).is_err());
        assert_eq!(verify_order_preserved(a, b, a_82, b_82), Ok(()));
    }
}

fn dtw_four_conventions(delta: &[f64], p: f64) -> [f64; 4] {
    let l2_sq: f64 = delta.iter().map(|d| d * d).sum();
    let l2_to_p = l2_sq.sqrt().powf(p);
    let google_l2_sq_to_p = l2_sq.powf(p);
    let lp_pow_sum: f64 = delta.iter().map(|d| d.abs().powf(p)).sum();
    let lp_quasinorm = lp_pow_sum.powf(1.0 / p);
    [l2_to_p, google_l2_sq_to_p, lp_pow_sum, lp_quasinorm]
}

fn lp_quasinorm_dist(x: &[f64], y: &[f64], p: f64) -> f64 {
    let sum: f64 = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| (a - b).abs().powf(p))
        .sum();
    sum.powf(1.0 / p)
}

fn lp_pow_sum_dist(x: &[f64], y: &[f64], p: f64) -> f64 {
    x.iter()
        .zip(y)
        .map(|(&a, &b)| (a - b).abs().powf(p))
        .sum()
}

fn google_delta_norm_dist(x: &[f64], y: &[f64], p: f64) -> f64 {
    let sq: f64 = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum();
    sq.powf(p)
}

#[test]
fn claim6_dtw_sublinear_lp_quasinorm_and_exponent_separation() {
    let delta = [2.0_f64, 2.0_f64];
    for p in [JASA_DTW_P, GOOGLE_DTW_P] {
        // Strict subadditivity (x + y)^p < x^p + y^p for positive x, y and 0 < p < 1.
        for (x_val, y_val) in [(1.0_f64, 1.0_f64), (1.0_f64, 3.0_f64), (2.5_f64, 4.5_f64)] {
            assert!(
                (x_val + y_val).powf(p) < x_val.powf(p) + y_val.powf(p),
                "expected strict subadditivity at p={p} for ({x_val}, {y_val})"
            );
        }
        let [l2_to_p, google_sq_to_p, lp_sum, lp_quasi] = dtw_four_conventions(&delta, p);
        assert!(
            l2_to_p < google_sq_to_p && google_sq_to_p < lp_sum && lp_sum < lp_quasi,
            "expected strict four-way separation for p={p}, got {:?}",
            [l2_to_p, google_sq_to_p, lp_sum, lp_quasi]
        );
        // p vs 2p distinctness on r = 8.0: 8^p != 8^(2p).
        assert!((8.0_f64.powf(p) - 8.0_f64.powf(2.0 * p)).abs() > 1.0);

        // Triangle-inequality separation on x=(0,0), y=(1,0), z=(1,1).
        let x = [0.0, 0.0];
        let y = [1.0, 0.0];
        let z = [1.0, 1.0];
        let q_xz = lp_quasinorm_dist(&x, &z, p);
        let q_xy = lp_quasinorm_dist(&x, &y, p);
        let q_yz = lp_quasinorm_dist(&y, &z, p);
        assert!(
            q_xz > q_xy + q_yz + 1.0,
            "expected L_p quasinorm triangle violation for p={p}: {q_xz} vs {}",
            q_xy + q_yz
        );
        assert!(lp_pow_sum_dist(&x, &z, p) <= lp_pow_sum_dist(&x, &y, p) + lp_pow_sum_dist(&y, &z, p));
        assert!(
            google_delta_norm_dist(&x, &z, p)
                <= google_delta_norm_dist(&x, &y, p) + google_delta_norm_dist(&y, &z, p)
        );
    }

    // Cross-check pinned alignment::align() directly against Google's 8^p convention.
    let frames_a = vec![vec![0.0_f32, 0.0_f32], vec![2.0_f32, 2.0_f32]];
    let frames_b = vec![vec![0.0_f32, 0.0_f32], vec![0.0_f32, 0.0_f32]];
    let trace = align(&frames_a, &frames_b).unwrap();
    let expected_local = 8.0_f64.powf(f64::from(GOOGLE_DTW_P as f32));
    assert_eq!(trace.cells.len(), 1);
    assert_eq!(trace.cells[0].local.to_bits(), expected_local.to_bits());

    // Planted-mistake negative control 1: setting p = 1.0 collapses the quasinorm
    // triangle violation (d(x, z) == d(x, y) + d(y, z)).
    let x = [0.0, 0.0];
    let y = [1.0, 0.0];
    let z = [1.0, 1.0];
    assert!(!(lp_quasinorm_dist(&x, &z, 1.0) > lp_quasinorm_dist(&x, &y, 1.0) + lp_quasinorm_dist(&y, &z, 1.0)));

    // Planted-mistake negative control 2: substituting 2p fails exact local-cost parity.
    let doubled_p = 8.0_f64.powf(2.0 * f64::from(GOOGLE_DTW_P as f32));
    assert_ne!(trace.cells[0].local.to_bits(), doubled_p.to_bits());
}

fn dtw_forward_and_backward_paths(
    rows: usize,
    cols: usize,
    interior: &[f64],
    mu: f64,
) -> (Vec<Position>, Vec<Position>, f64) {
    assert_eq!(interior.len(), (rows - 1) * (cols - 1));
    let mut dp = vec![vec![f64::MAX; cols]; rows];
    dp[0][0] = 0.0;
    let mut idx = 0;
    for i in 1..rows {
        for j in 1..cols {
            let local = interior[idx];
            idx += 1;
            let d = dp[i - 1][j - 1] + mu * local;
            let r = dp[i - 1][j] + local;
            let e = dp[i][j - 1] + local;
            dp[i][j] = d.min(r).min(e);
        }
    }

    let mut fwd = vec![(0, 0)];
    let (mut i, mut j) = (0, 0);
    while i + 1 < rows && j + 1 < cols {
        let d = dp[i + 1][j + 1];
        let r = dp[i + 1][j];
        let e = dp[i][j + 1];
        let next = if r < d {
            if e < r { (i, j + 1) } else { (i + 1, j) }
        } else if e < d {
            (i, j + 1)
        } else {
            (i + 1, j + 1)
        };
        fwd.push(next);
        (i, j) = next;
    }

    let mut bwd = vec![(rows - 1, cols - 1)];
    let (mut bi, mut bj) = (rows - 1, cols - 1);
    while bi > 0 && bj > 0 {
        let local = interior[(bi - 1) * (cols - 1) + (bj - 1)];
        let d = dp[bi - 1][bj - 1] + mu * local;
        let r = dp[bi - 1][bj] + local;
        let e = dp[bi][bj - 1] + local;
        let prev = if r < d {
            if e < r { (bi, bj - 1) } else { (bi - 1, bj) }
        } else if e < d {
            (bi, bj - 1)
        } else {
            (bi - 1, bj - 1)
        };
        bwd.push(prev);
        (bi, bj) = prev;
    }
    bwd.reverse();

    (fwd, bwd, dp[rows - 1][cols - 1])
}

#[test]
fn claim7_dtw_diagonal_discount_uniqueness_and_detour_observability() {
    // Part 1: Uniform positive 4x4 grid has unique diagonal minimizer.
    // Corner-to-corner paths ending at (3, 3) incur excess >= (2 - mu)*c, while
    // first-edge stopping paths such as (0,0)->(1,1)->(2,2)->(2,3) incur the
    // strictly smaller tight excess (1 - mu)*c < (2 - mu)*c.
    let c = 1.5_f64;
    let uniform = vec![c; 9];
    let trace = from_costs(4, 4, &uniform).unwrap();
    let expected_diag = vec![(0, 0), (1, 1), (2, 2), (3, 3)];
    assert_eq!(trace.path, expected_diag);
    assert!(valid_path(4, 4, &expected_diag));
    let uniform_path_cost = |path: &[Position], mu: f64| -> f64 {
        path.windows(2)
            .map(|pair| {
                let [(i, j), (r, k)] = [pair[0], pair[1]];
                if r == i + 1 && k == j + 1 {
                    mu * c
                } else {
                    c
                }
            })
            .sum()
    };
    let diag_cost = uniform_path_cost(&expected_diag, GOOGLE_MU_00);
    assert!((trace.prefix[3][3] - diag_cost).abs() < 1e-12);
    let corner_detour = vec![(0, 0), (1, 1), (1, 2), (2, 2), (3, 3)];
    assert!(valid_path(4, 4, &corner_detour));
    let corner_excess = uniform_path_cost(&corner_detour, GOOGLE_MU_00) - diag_cost;
    assert!((corner_excess - (2.0 - GOOGLE_MU_00) * c).abs() < 1e-12);
    // Under first-edge stopping, (0,0)->(1,1)->(2,2)->(2,3) stops at edge j=3
    // with only 1 axial move and tight excess (1 - mu)*c < (2 - mu)*c, while
    // continuing past edge (2,3) to (3,3) violates valid_path.
    let first_edge_detour = vec![(0, 0), (1, 1), (2, 2), (2, 3)];
    assert!(valid_path(4, 4, &first_edge_detour));
    assert!(!valid_path(4, 4, &[(0, 0), (1, 1), (1, 2), (2, 3), (3, 3)]));
    let first_edge_excess = uniform_path_cost(&first_edge_detour, GOOGLE_MU_00) - diag_cost;
    assert!((first_edge_excess - (1.0 - GOOGLE_MU_00) * c).abs() < 1e-12);
    assert!(first_edge_excess > 0.0 && first_edge_excess < corner_excess);

    // Part 2: 4x4 localized-cost witness where mu_00 in {0.904, 0.903947862...}
    // keeps the straight diagonal while removing the discount (mu_00 = 1.0)
    // forces an observable off-diagonal detour in both forward and backward walks.
    // Interior cells (1..=3) x (1..=3):
    let witness = [
        1.0, 1.0, 10.0, // row 1: (1,1)=1.0,  (1,2)=1.0,  (1,3)=10.0
        10.0, 1.05, 0.04, // row 2: (2,1)=10.0, (2,2)=1.05, (2,3)=0.04
        10.0, 10.0, 0.01, // row 3: (3,1)=10.0, (3,2)=10.0, (3,3)=0.01
    ];
    let probe = from_costs(4, 4, &witness).unwrap();
    assert_eq!(probe.path, expected_diag);

    for mu in [JASA_MU_00, GOOGLE_MU_00] {
        let (fwd, bwd, total) = dtw_forward_and_backward_paths(4, 4, &witness, mu);
        assert_eq!(fwd, expected_diag);
        assert_eq!(bwd, expected_diag);
        assert!((total - 2.06 * mu).abs() < 1e-12);
    }

    // Planted-mistake negative control: setting mu_00 = 1.0 (no diagonal discount)
    // changes the full path coordinates to an off-diagonal detour.
    let expected_bwd_detour = vec![(0, 0), (1, 1), (1, 2), (2, 3), (3, 3)];
    let expected_fwd_detour = vec![(0, 0), (1, 1), (1, 2), (2, 3)];
    let (fwd_unweighted, bwd_unweighted, total_unweighted) =
        dtw_forward_and_backward_paths(4, 4, &witness, 1.0);
    assert_eq!(fwd_unweighted, expected_fwd_detour);
    assert_eq!(bwd_unweighted, expected_bwd_detour);
    assert_ne!(fwd_unweighted, expected_diag);
    assert_ne!(bwd_unweighted, expected_diag);
    assert!((total_unweighted - 2.05).abs() < 1e-12);
}

fn nsim_with_window(
    a: &[Vec<f32>],
    b: &[Vec<f32>],
    max_steps: usize,
    max_channels: usize,
) -> (Vec<f32>, Vec<f32>, f32) {
    let height = a.len();
    let width = a[0].len();
    let steps = height.min(max_steps);
    let channels = width.min(max_channels);
    let factor = (1.0 / (steps * channels) as f64) as f32;

    let mut samples = Vec::with_capacity(height * width);
    for (fa, fb) in a.iter().zip(b) {
        for (&x, &y) in fa.iter().zip(fb) {
            samples.push([x, y]);
        }
    }

    let mut residuals = Vec::with_capacity(samples.len());
    let mut means_b = Vec::with_capacity(samples.len());
    let mut structure_bases = Vec::with_capacity(samples.len());
    let mut sum = 0.0_f64;

    for (index, &sample) in samples.iter().enumerate() {
        let (t, k) = (index / width, index % width);
        let indices = || {
            ((t + 1).saturating_sub(steps)..=t).flat_map(move |s| {
                ((k + 1).saturating_sub(channels)..=k).map(move |c| s * width + c)
            })
        };
        let mean = [0_usize, 1].map(|side| factor * indices().map(|i| samples[i][side]).sum::<f32>());
        means_b.push(mean[1]);
        residuals.push([sample[0] - mean[0], sample[1] - mean[1]]);
        let moment = |x: usize, y: usize| {
            factor * indices().map(|i| residuals[i][x] * residuals[i][y]).sum::<f32>()
        };
        let var_a = moment(0, 0);
        let var_b = moment(1, 1);
        let cov = moment(0, 1);
        let [u, v] = mean;
        let intensity = ((2.0 * (u * v).sqrt() + GOOGLE_C1) / (u.abs() + v.abs() + GOOGLE_C1))
            .powf(GOOGLE_INTENSITY_POWER);
        let structure_base = (cov + GOOGLE_C3) / (var_a.sqrt() * var_b.sqrt() + GOOGLE_C3);
        structure_bases.push(structure_base);
        let structure = structure_base
            .max(GOOGLE_C8 as f32)
            .powf(GOOGLE_P1 as f32);
        sum += f64::from(intensity) * f64::from(structure);
    }

    let similarity = ((sum / samples.len() as f64) as f32).clamp(0.0, 1.0);
    (means_b, structure_bases, similarity)
}

#[test]
fn claim8_nsim_structural_clamp_kink_and_patch_support_observability() {
    // Part 1: Covariance sweep across the C_8 clamp and kink non-differentiability.
    for (c8, p1) in [(JASA_C8, JASA_P1), (GOOGLE_C8, GOOGLE_P1)] {
        let clamped_pow = |s: f64| s.max(c8).powf(p1);
        let floor_val = c8.powf(p1);
        assert!(floor_val.is_finite() && floor_val > 0.0);

        for s_below in [-0.5, -0.1, 0.0, 0.5, c8 - 1e-4, c8] {
            assert_eq!(clamped_pow(s_below).to_bits(), floor_val.to_bits());
        }

        let above = [c8 + 1e-4, 0.7, 0.85, 1.0];
        let mut prev = floor_val;
        for s_above in above {
            let v = clamped_pow(s_above);
            assert!(v > prev, "expected strict increase above C_8 at {s_above}");
            prev = v;
        }

        // Finite-difference left vs right slope separation at the kink s = C_8.
        let h = 1e-6;
        let left_slope = (clamped_pow(c8) - clamped_pow(c8 - h)) / h;
        let right_slope = (clamped_pow(c8 + h) - clamped_pow(c8)) / h;
        let analytic_right = p1 * c8.powf(p1 - 1.0);
        assert_eq!(left_slope, 0.0);
        assert!((right_slope - analytic_right).abs() < 1e-4);
        assert!(right_slope > 0.3);

        // Planted-mistake negative control: removing the C_8 clamp produces NaN
        // on negative structural covariance ratios raised to fractional P_1.
        assert!((-0.1_f64).powf(p1).is_nan());
    }

    // Part 1b: Exercise verifyzimtohrli::alignment::nsim directly on the positive
    // subfloor witness from docs/alignment.md (A = [2, 0], B = [0, 2], diagonal
    // path) and a negative-covariance witness (A = [4, 0], B = [0, 4]).
    let pos_a = vec![vec![2.0_f32], vec![0.0_f32]];
    let pos_b = vec![vec![0.0_f32], vec![2.0_f32]];
    let two_step_diag = vec![(0, 0), (1, 1)];
    let pos_nsim = nsim(&pos_a, &pos_b, &two_step_diag).unwrap();
    assert_eq!(pos_nsim.window, [2, 1]);
    let step0 = &pos_nsim.cells[0];
    let step1 = &pos_nsim.cells[1];
    // Independent closed-form oracle for cell 0 (mean = [1, 0], var = [0.5, 0], cov = 0)
    // and step 1 (mean = [1, 1], var = [1, 0.5], cov = -0.5) with zero reuse of nsim outputs.
    let expected_cell0_intensity =
        (GOOGLE_C1 / (1.0_f32 + GOOGLE_C1)).powf(GOOGLE_INTENSITY_POWER);
    let expected_cell0_structure = 1.0_f32;
    let expected_step1_intensity = 1.0_f32;
    let expected_ratio = (GOOGLE_C3 - 0.5_f32) / (GOOGLE_C3 + 0.5_f32.sqrt());
    assert_eq!(step0.intensity.to_bits(), expected_cell0_intensity.to_bits());
    assert_eq!(step0.structure.to_bits(), expected_cell0_structure.to_bits());
    assert_eq!(step1.intensity.to_bits(), expected_step1_intensity.to_bits());
    assert!(
        step1.structure_base > 0.0_f32 && step1.structure_base < GOOGLE_C8 as f32,
        "expected positive subfloor ratio in (0, C_8), got {}",
        step1.structure_base
    );
    assert_eq!(step1.structure_base.to_bits(), expected_ratio.to_bits());
    let expected_clamped = (GOOGLE_C8 as f32).powf(GOOGLE_P1 as f32);
    let expected_unclamped = expected_ratio.powf(GOOGLE_P1 as f32);
    assert_eq!(step1.structure.to_bits(), expected_clamped.to_bits());
    assert!(step1.structure > expected_unclamped);
    let expected_clamped_sim = ((f64::from(expected_cell0_intensity)
        * f64::from(expected_cell0_structure)
        + f64::from(expected_step1_intensity) * f64::from(expected_clamped))
        / 2.0) as f32;
    let expected_unclamped_sim = ((f64::from(expected_cell0_intensity)
        * f64::from(expected_cell0_structure)
        + f64::from(expected_step1_intensity) * f64::from(expected_unclamped))
        / 2.0) as f32;
    assert_eq!(pos_nsim.similarity.to_bits(), expected_clamped_sim.to_bits());
    assert!(pos_nsim.similarity > expected_unclamped_sim);

    // Negative-covariance witness through nsim: structure_base < 0, yet nsim
    // clamps it to C_8 before fractional power P_1; removing the clamp yields NaN.
    let neg_a = vec![vec![4.0_f32], vec![0.0_f32]];
    let neg_b = vec![vec![0.0_f32], vec![4.0_f32]];
    let neg_nsim = nsim(&neg_a, &neg_b, &two_step_diag).unwrap();
    let neg_step0 = &neg_nsim.cells[0];
    let neg_step1 = &neg_nsim.cells[1];
    let expected_neg_cell0_intensity =
        (GOOGLE_C1 / (2.0_f32 + GOOGLE_C1)).powf(GOOGLE_INTENSITY_POWER);
    let expected_neg_ratio = (-2.0_f32 + GOOGLE_C3) / (4.0_f32.sqrt() * 2.0_f32.sqrt() + GOOGLE_C3);
    assert_eq!(
        neg_step0.intensity.to_bits(),
        expected_neg_cell0_intensity.to_bits()
    );
    assert_eq!(neg_step0.structure.to_bits(), 1.0_f32.to_bits());
    assert_eq!(neg_step1.intensity.to_bits(), 1.0_f32.to_bits());
    assert_eq!(neg_step1.structure_base.to_bits(), expected_neg_ratio.to_bits());
    assert!(
        neg_step1.structure_base < 0.0_f32,
        "expected negative structure_base, got {}",
        neg_step1.structure_base
    );
    assert_eq!(neg_step1.structure.to_bits(), expected_clamped.to_bits());
    let expected_neg_sim = ((f64::from(expected_neg_cell0_intensity) * f64::from(1.0_f32)
        + f64::from(1.0_f32) * f64::from(expected_clamped))
        / 2.0) as f32;
    assert_eq!(neg_nsim.similarity.to_bits(), expected_neg_sim.to_bits());
    assert!(neg_nsim.similarity.is_finite());
    assert!(expected_neg_ratio.powf(GOOGLE_P1 as f32).is_nan());

    // Part 2: Localized impulse distinguishing JASA 5x5 vs pinned Google 8x5 NSIM windows.
    let height = 9;
    let width = 5;
    let a = vec![vec![1.0_f32; width]; height];
    let mut b = vec![vec![1.0_f32; width]; height];
    b[0][2] = 4.0_f32; // Localized impulse at t = 0, band = 2.
    let diag_path: Vec<Position> = (0..height).map(|t| (t, t)).collect();

    let (means_5x5, sb_5x5, sim_5x5) = nsim_with_window(&a, &b, 5, 5);
    let (means_8x5, sb_8x5, sim_8x5) = nsim_with_window(&a, &b, 8, 5);
    let google_probe = nsim(&a, &b, &diag_path).unwrap();

    // Exact cross-check against verifyzimtohrli::alignment::nsim (8x5 window).
    assert_eq!(google_probe.window, [8, 5]);
    assert_eq!(google_probe.similarity.to_bits(), sim_8x5.to_bits());

    // At cell (t = 7, band = 4): trailing 5x5 covers full rows t = 3..=7 (25 cells,
    // all 1.0 -> mean_b = 1.0, missing the t = 0 impulse), while trailing 8x5 covers
    // full rows t = 0..=7 (40 cells including b[0][2] = 4.0 -> mean_b = 43/40 = 1.075).
    let probe_cell = 7 * width + 4;
    assert_eq!(means_5x5[probe_cell], 1.0_f32);
    assert!((means_8x5[probe_cell] - 1.075_f32).abs() < 1e-6);
    assert!(means_8x5[probe_cell] > means_5x5[probe_cell]);
    assert!(sb_5x5[probe_cell].is_finite() && sb_8x5[probe_cell].is_finite());
    assert_ne!(sim_5x5.to_bits(), sim_8x5.to_bits());

    // Planted-mistake negative control: zeroing the impulse collapses 5x5 and 8x5
    // similarity on identical uniform spectrograms.
    let (_, _, sim_5x5_same) = nsim_with_window(&a, &a, 5, 5);
    let (_, _, sim_8x5_same) = nsim_with_window(&a, &a, 8, 5);
    assert_eq!(sim_5x5_same.to_bits(), sim_8x5_same.to_bits());
}

fn is_valid_unit_interval_f32(x: f32) -> bool {
    x.is_finite() && x.abs() <= 1.0_f32
}

fn is_valid_unit_interval_f32_bits(bits: u32) -> bool {
    (bits & 0x7fff_ffff) <= 0x3f80_0000
}

fn buggy_abs_max_guard(samples: &[f32]) -> bool {
    // Classic NaN hole: `v.abs() > m` is false for NaN, and `NaN > 1.0` is false.
    let max_abs = samples
        .iter()
        .copied()
        .fold(0.0_f32, |m, v| if v.abs() > m { v.abs() } else { m });
    !(max_abs > 1.0_f32)
}

#[test]
fn unit_interval_f32_boundary_contract_and_nan_hole_control() {
    let accepted_bits: [u32; 12] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +2^-149 (min positive subnormal)
        0x8000_0001, // -2^-149 (min negative subnormal)
        0x007f_ffff, // +max subnormal
        0x807f_ffff, // -max subnormal
        (32767.0_f32 / 32768.0_f32).to_bits(),
        (-32767.0_f32 / 32768.0_f32).to_bits(),
        0x3f7f_ffff, // +(1 - 2^-24)
        0xbf7f_ffff, // -(1 - 2^-24)
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
    ];
    let mut all_accepted = Vec::with_capacity(accepted_bits.len());
    for bits in accepted_bits {
        let x = f32::from_bits(bits);
        all_accepted.push(x);
        assert!(
            is_valid_unit_interval_f32(x),
            "expected acceptance for 0x{bits:08x} ({x})"
        );
        assert!(is_valid_unit_interval_f32_bits(bits));
        assert_eq!(
            validate_reference_waveform(&[x]),
            Ok(()),
            "validate_reference_waveform must accept 0x{bits:08x} ({x})"
        );
    }
    assert_eq!(validate_reference_waveform(&all_accepted), Ok(()));
    assert!(validate_reference_waveform(&[]).is_err());

    let rejected_bits: [u32; 8] = [
        0x3f80_0001, // +(1 + 2^-23)
        0xbf80_0001, // -(1 + 2^-23)
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_0000, // +qNaN
        0xffc0_0000, // -qNaN
        0x7f80_0001, // +sNaN
        0xff80_0001, // -sNaN
    ];
    for bits in rejected_bits {
        let x = f32::from_bits(bits);
        assert!(
            !is_valid_unit_interval_f32(x),
            "expected rejection for 0x{bits:08x} ({x})"
        );
        assert!(!is_valid_unit_interval_f32_bits(bits));
        assert!(
            validate_reference_waveform(&[x]).is_err(),
            "validate_reference_waveform must reject 0x{bits:08x}"
        );
        assert!(
            validate_reference_waveform(&[0.25_f32, x, -0.5_f32]).is_err(),
            "validate_reference_waveform must reject mixed vector containing 0x{bits:08x}"
        );
    }

    // Planted-mistake negative control: naive `!(abs().max() > 1.0)` silently
    // admits NaN-contaminated inputs, whereas validate_reference_waveform and
    // the bit-exact guard reject them.
    let nan_contaminated = [0.25_f32, f32::from_bits(0x7fc0_0000), -0.5_f32];
    assert!(buggy_abs_max_guard(&nan_contaminated));
    assert!(validate_reference_waveform(&nan_contaminated).is_err());
    assert!(!nan_contaminated.iter().copied().all(is_valid_unit_interval_f32));
    assert!(!nan_contaminated.iter().all(|x| is_valid_unit_interval_f32_bits(x.to_bits())));
}
