#![forbid(unsafe_code)]
//! Executable parity and suboptimality claim for the pinned `google/zimtohrli`
//! (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`, `cpp/zimt/zimtohrli.cc:567-618`)
//! forward greedy DTW walk vs standard backward DTW traceback (`google/zimtohrli#223`).
//!
//! Authority:
//! - Pinned `google/zimtohrli` `bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`
//!   (`cpp/zimt/zimtohrli.cc:567-618`), compiled with `gcc:14.2.0-bookworm`
//!   `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC` (`HWY_STATIC_TARGET == SSE2`).
//! - Companion Lean constructive theorems `VerifyZimtohrli.forward_walk_incomplete_endpoint`
//!   and `VerifyZimtohrli.forward_walk_strictly_suboptimal` (checked by Lean Comparator
//!   against frozen `Challenge.lean`).
//! - Paired `torchzimtohrli` observation at `main` commit
//!   `c02af9efaca15a9768f426093d22194d7b35628f` (wheel SHA-256
//!   `e26205e1cc1d68c5ed95e359c1443ed4d08f6f59b3805ff6fb9eb7bceb38e2f9`,
//!   `torch 2.6.0+cpu`, Python 3.13.17, Modal run `ap-GzPmNTkpMoDtZMmIjxWIrI`).
//!
//! Tracked in https://github.com/turian/verifyzimtohrli/issues/350.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::alignment::{Alignment, Position, align, from_costs, nsim};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_unique_str;

const DISCOUNT: f64 = 0.90394786214451761;
const OBSERVATION_SCHEMA: &str = "dtw-forward-walk-observation-v1";

// Exact integer-scaled weights matching `bca3c9cd` `kMul00 = 0.90394786214451761`.
const BCA3C9CD_DIAG_WEIGHT: u128 = 90_394_786_214_451_761;
const BCA3C9CD_AXIAL_WEIGHT: u128 = 100_000_000_000_000_000;

// Paired Modal observation (`ap-GzPmNTkpMoDtZMmIjxWIrI`) comparing pinned C++ `bca3c9cd` SSE2
// forward greedy DTW, standard backward DTW traceback on the same `bca3c9cd` DP table, and
// `torchzimtohrli` (`c02af9efaca15a9768f426093d22194d7b35628f`, CPU) on two deterministic
// 12-frame (6,768-sample, 141 ms, exact dyadic binary32) synthetic waveform pairs.
const PINNED_WAVEFORM_OBSERVATION_JSON: &str = r#"{"schema":"dtw-forward-walk-observation-v1","google_zimtohrli_rev":"bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94","hwy_static_target":"SSE2","torchzimtohrli_rev":"c02af9efaca15a9768f426093d22194d7b35628f","torchzimtohrli_wheel_sha256":"e26205e1cc1d68c5ed95e359c1443ed4d08f6f59b3805ff6fb9eb7bceb38e2f9","torch_version":"2.6.0+cpu","cases":[{"name":"two_burst_detour_12f","samples":6768,"ref_sha256":"64beae77ea5b23ddfb53e9c36ee458ce4f495754497dc8aeaad48e0b30fcd56e","est_sha256":"05ac49f516e32643fb996d48f4142b849020d2ce4ed573ba95402d1a9dc0d8a3","n_frames_a":12,"n_frames_b":12,"cpp_fwd_dist_bits":"3bb62180","cpp_bwd_dist_bits":"3c42cb80","cpp_fwd_path_cost":75.05601617710681,"cpp_bwd_path_cost":67.83744532690015,"cpp_fwd_path":[[0,0],[1,1],[1,2],[2,2],[2,3],[2,4],[2,5],[3,6],[4,7],[5,8],[6,9],[6,10],[7,10],[7,11]],"cpp_bwd_path":[[0,0],[1,1],[1,2],[1,3],[1,4],[2,5],[3,6],[4,7],[5,8],[6,9],[7,10],[8,10],[9,10],[10,10],[11,11]],"torch_dist_bits":"3bb62180","torch_path":[[0,0],[1,1],[1,2],[2,2],[2,3],[2,4],[2,5],[3,6],[4,7],[5,8],[6,9],[6,10],[7,10],[7,11]]},{"name":"suboptimal_same_endpoint_12f","samples":6768,"ref_sha256":"6b07590d66e360ba6f362975b0dc6cca638d37683cb5b77068a4dd84a32622c7","est_sha256":"9d8d00e534887e2a27c8c8d52d7c0996f84b7b2d8f286bf67f4d454f272a0879","n_frames_a":12,"n_frames_b":12,"cpp_fwd_dist_bits":"3c152e40","cpp_bwd_dist_bits":"3ba2f800","cpp_fwd_path_cost":73.45824484624212,"cpp_bwd_path_cost":60.81076340236986,"cpp_fwd_path":[[0,0],[1,1],[1,2],[2,3],[3,4],[4,5],[4,6],[5,6],[6,6],[7,7],[8,8],[9,9],[10,10],[11,11]],"cpp_bwd_path":[[0,0],[1,1],[1,2],[2,3],[3,4],[4,5],[5,5],[6,6],[7,7],[8,8],[9,9],[10,10],[11,11]],"torch_dist_bits":"3c152e40","torch_path":[[0,0],[1,1],[1,2],[2,3],[3,4],[4,5],[4,6],[5,6],[6,6],[7,7],[8,8],[9,9],[10,10],[11,11]]}]}"#;

fn sha256_f32_le(samples: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &sample in samples {
        hasher.update(sample.to_le_bytes());
    }
    to_hex(hasher.finalize())
}

fn tri_int(i: usize, period: usize, amp_int: i32) -> i32 {
    let p = i % period;
    let half = period / 2;
    let val = if p < half { p } else { period - p };
    ((2 * (val as i32) - (half as i32)) * amp_int).div_euclid(half as i32)
}

/// Deterministic 12-frame (6,768-sample, 141 ms) dyadic binary32 waveform pair
/// matching `two_burst_detour_12f`: forward greedy DTW stops early at `(7, 11)`
/// and incurs strictly higher DTW cost than backward traceback ending at `(11, 11)`.
fn synthetic_two_burst_detour_12f() -> (Vec<f32>, Vec<f32>) {
    let n = 6768;
    let mut a = vec![0_i32; n];
    let mut b = vec![0_i32; n];
    for i in 0..n {
        let base = tri_int(i, 128, 32);
        a[i] = base;
        b[i] = base;
        if (1692..3384).contains(&i) {
            a[i] += tri_int(i, 24, 768);
        }
        if (3384..5076).contains(&i) {
            b[i] += tri_int(i, 24, 768);
        }
        if i >= 5076 {
            let tail = tri_int(i, 40, 512);
            a[i] += tail;
            b[i] += tail;
        }
    }
    (
        a.into_iter().map(|v| (v as f32) / 1024.0).collect(),
        b.into_iter().map(|v| (v as f32) / 1024.0).collect(),
    )
}

/// Deterministic 12-frame (6,768-sample, 141 ms) dyadic binary32 waveform pair
/// matching `suboptimal_same_endpoint_12f`: BOTH forward greedy DTW and backward
/// DTW traceback reach `(11, 11)`, yet forward greedy DTW takes a strictly higher-cost
/// 14-step detour (`73.458` vs `60.811`) and shifts NSIM distance (`0.009105` vs `0.004973`).
fn synthetic_suboptimal_same_endpoint_12f() -> (Vec<f32>, Vec<f32>) {
    let n = 6768;
    let mut a = vec![0_i32; n];
    let mut b = vec![0_i32; n];
    for i in 0..n {
        let base = tri_int(i, 128, 48);
        a[i] = base;
        b[i] = base;
        if (1128..2256).contains(&i) {
            a[i] += tri_int(i, 20, 512);
        }
        if (1692..2820).contains(&i) {
            b[i] += tri_int(i, 64, 384);
        }
        if (3384..5640).contains(&i) {
            let mid = tri_int(i, 16, 700);
            a[i] += mid;
            b[i] += mid;
        }
        if i >= 5640 {
            let tail = tri_int(i, 48, 400);
            a[i] += tail;
            b[i] += tail;
        }
    }
    (
        a.into_iter().map(|v| (v as f32) / 1024.0).collect(),
        b.into_iter().map(|v| (v as f32) / 1024.0).collect(),
    )
}

/// Standard backward DTW traceback from `(rows - 1, cols - 1)` to `(0, 0)` along
/// optimal DP predecessors (with diagonal, reference, estimate tie-break priority).
fn backward_traceback(trace: &Alignment) -> Vec<Position> {
    let rows = trace.prefix.len();
    let cols = trace.prefix[0].len();
    assert!(rows >= 2 && cols >= 2);
    let (mut i, mut j) = (rows - 1, cols - 1);
    let mut path = vec![(i, j)];
    while i > 0 && j > 0 {
        let [both, ref_only, est_only] = trace.cells[(i - 1) * (cols - 1) + (j - 1)].incoming;
        if both <= ref_only && both <= est_only {
            i -= 1;
            j -= 1;
        } else if ref_only <= est_only {
            i -= 1;
        } else {
            j -= 1;
        }
        path.push((i, j));
    }
    path.reverse();
    path
}

/// Exact accumulated weighted step cost along a valid monotonic forward path.
fn path_weighted_cost(trace: &Alignment, path: &[Position]) -> f64 {
    let cols = trace.prefix[0].len();
    let mut total = 0.0_f64;
    for pair in path.windows(2) {
        let [(i0, j0), (i1, j1)] = [pair[0], pair[1]];
        assert!(i1 >= 1 && j1 >= 1);
        let local = trace.cells[(i1 - 1) * (cols - 1) + (j1 - 1)].local;
        if i1 == i0 + 1 && j1 == j0 + 1 {
            total += DISCOUNT * local;
        } else if (i1 == i0 + 1 && j1 == j0) || (i1 == i0 && j1 == j0 + 1) {
            total += local;
        } else {
            panic!("invalid non-monotonic DTW step ({i0},{j0}) -> ({i1},{j1})");
        }
    }
    total
}

/// Exact scaled-integer DP + forward walk + backward traceback matching the Lean model.
fn exact_integer_dtw(
    rows: usize,
    cols: usize,
    local_interior: &[u128],
    diag_weight: u128,
    axial_weight: u128,
) -> (Vec<Position>, Vec<Position>, u128, u128, u128) {
    assert_eq!(local_interior.len(), (rows - 1) * (cols - 1));
    let sentinel = 1_000_u128 * axial_weight;
    let mut dp = vec![vec![sentinel; cols]; rows];
    dp[0][0] = 0;
    let local_at = |i: usize, j: usize| local_interior[(i - 1) * (cols - 1) + (j - 1)];
    for i in 1..rows {
        for j in 1..cols {
            let c = local_at(i, j);
            let d = dp[i - 1][j - 1].saturating_add(diag_weight * c);
            let r = dp[i - 1][j].saturating_add(axial_weight * c);
            let e = dp[i][j - 1].saturating_add(axial_weight * c);
            dp[i][j] = d.min(r).min(e);
            assert!(dp[i][j] < sentinel, "sentinel must dominate interior DP costs");
        }
    }

    // Forward greedy walk from (0, 0) matching cpp/zimt/zimtohrli.cc:598-616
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

    // Standard backward DTW traceback from (rows - 1, cols - 1) to (0, 0)
    let mut bwd = vec![(rows - 1, cols - 1)];
    let (mut bi, mut bj) = (rows - 1, cols - 1);
    while bi > 0 && bj > 0 {
        let c = local_at(bi, bj);
        let d = dp[bi - 1][bj - 1] + diag_weight * c;
        let r = dp[bi - 1][bj] + axial_weight * c;
        let e = dp[bi][bj - 1] + axial_weight * c;
        if d <= r && d <= e {
            bi -= 1;
            bj -= 1;
        } else if r <= e {
            bi -= 1;
        } else {
            bj -= 1;
        }
        bwd.push((bi, bj));
    }
    bwd.reverse();

    let cost_of = |path: &[Position]| -> u128 {
        path.windows(2)
            .map(|w| {
                let [(i0, j0), (i1, j1)] = [w[0], w[1]];
                let c = local_at(i1, j1);
                if i1 == i0 + 1 && j1 == j0 + 1 {
                    diag_weight * c
                } else {
                    axial_weight * c
                }
            })
            .sum()
    };
    let fwd_cost = cost_of(&fwd);
    let bwd_cost = cost_of(&bwd);
    (fwd, bwd, fwd_cost, bwd_cost, dp[rows - 1][cols - 1])
}

/// Pinned `bca3c9cd` forward-walk parity checker: requires candidate path to match
/// the exact forward greedy walk path. Rejects backward-traceback substitution!
fn check_pinned_forward_parity(expected_fwd: &[Position], candidate: &[Position]) -> Result<(), String> {
    if candidate != expected_fwd {
        let first_diff = expected_fwd
            .iter()
            .zip(candidate)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| expected_fwd.len().min(candidate.len()));
        return Err(format!(
            "pinned bca3c9cd forward-walk mismatch at step {first_diff}: expected {expected_fwd:?}, observed {candidate:?}"
        ));
    }
    Ok(())
}

/// Standard backward DTW optimality + completeness checker: requires the candidate
/// path to start at `(0, 0)`, reach `(rows - 1, cols - 1)`, and achieve the global
/// DP optimum `dp[rows - 1][cols - 1]` (within `1e-12` for binary64 addition order).
fn check_backward_optimality(
    rows: usize,
    cols: usize,
    trace: &Alignment,
    candidate: &[Position],
) -> Result<(), String> {
    let target = (rows - 1, cols - 1);
    if candidate.first() != Some(&(0, 0)) {
        return Err(format!("path does not start at (0, 0): {candidate:?}"));
    }
    if candidate.last() != Some(&target) {
        return Err(format!(
            "incomplete endpoint: expected {target:?}, observed {:?}",
            candidate.last()
        ));
    }
    let cost = path_weighted_cost(trace, candidate);
    let optimal = trace.prefix[rows - 1][cols - 1];
    if cost > optimal + 1e-12 {
        return Err(format!(
            "strictly suboptimal path cost: observed {cost:.12} > DP optimum {optimal:.12}"
        ));
    }
    Ok(())
}

fn parse_path(value: &Value, ctx: &str) -> Result<Vec<Position>, String> {
    let items = value
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected path array"))?;
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let pair = item
            .as_array()
            .ok_or_else(|| format!("{ctx}[{idx}]: expected [i, j] pair"))?;
        if pair.len() != 2 {
            return Err(format!("{ctx}[{idx}]: expected 2 coordinates"));
        }
        let i = pair[0]
            .as_u64()
            .ok_or_else(|| format!("{ctx}[{idx}][0]: expected integer"))? as usize;
        let j = pair[1]
            .as_u64()
            .ok_or_else(|| format!("{ctx}[{idx}][1]: expected integer"))? as usize;
        out.push((i, j));
    }
    Ok(out)
}

fn verify_waveform_observation(raw_json: &str) -> Result<(), String> {
    let root = parse_unique_str(raw_json).map_err(|e| format!("invalid JSON: {e}"))?;
    if root["schema"].as_str() != Some(OBSERVATION_SCHEMA) {
        return Err(format!("unexpected schema: {:?}", root["schema"]));
    }
    if root["google_zimtohrli_rev"].as_str() != Some("bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94") {
        return Err("unexpected google_zimtohrli_rev".into());
    }
    if root["hwy_static_target"].as_str() != Some("SSE2") {
        return Err("unexpected hwy_static_target".into());
    }
    let cases = root["cases"]
        .as_array()
        .ok_or_else(|| "missing cases array".to_owned())?;
    if cases.len() != 2 {
        return Err(format!("expected 2 waveform witnesses, got {}", cases.len()));
    }

    let (w1_ref, w1_est) = synthetic_two_burst_detour_12f();
    let (w2_ref, w2_est) = synthetic_suboptimal_same_endpoint_12f();
    let expected_inputs = [
        (
            "two_burst_detour_12f",
            sha256_f32_le(&w1_ref),
            sha256_f32_le(&w1_est),
            true, // forward stops strictly before (11, 11)
        ),
        (
            "suboptimal_same_endpoint_12f",
            sha256_f32_le(&w2_ref),
            sha256_f32_le(&w2_est),
            false, // both reach (11, 11) while forward is strictly suboptimal
        ),
    ];

    for (case, (exp_name, exp_ref_sha, exp_est_sha, expect_early_stop)) in
        cases.iter().zip(expected_inputs)
    {
        let name = case["name"].as_str().unwrap_or("");
        if name != exp_name {
            return Err(format!("expected case {exp_name}, got {name}"));
        }
        if case["ref_sha256"].as_str() != Some(exp_ref_sha.as_str()) {
            return Err(format!("{name}: ref_sha256 mismatch"));
        }
        if case["est_sha256"].as_str() != Some(exp_est_sha.as_str()) {
            return Err(format!("{name}: est_sha256 mismatch"));
        }
        let n_a = case["n_frames_a"].as_u64().ok_or("missing n_frames_a")? as usize;
        let n_b = case["n_frames_b"].as_u64().ok_or("missing n_frames_b")? as usize;
        let corner = (n_a - 1, n_b - 1);

        let cpp_fwd_path = parse_path(&case["cpp_fwd_path"], &format!("{name}.cpp_fwd_path"))?;
        let cpp_bwd_path = parse_path(&case["cpp_bwd_path"], &format!("{name}.cpp_bwd_path"))?;
        let torch_path = parse_path(&case["torch_path"], &format!("{name}.torch_path"))?;

        // 1. Forward greedy walk and backward traceback must be distinct on this real waveform.
        if cpp_fwd_path == cpp_bwd_path {
            return Err(format!("{name}: forward and backward paths unexpectedly agreed"));
        }
        if cpp_bwd_path.first() != Some(&(0, 0)) || cpp_bwd_path.last() != Some(&corner) {
            return Err(format!("{name}: backward path did not connect (0, 0) to {corner:?}"));
        }
        if expect_early_stop {
            if cpp_fwd_path.last() == Some(&corner) {
                return Err(format!("{name}: expected forward walk to stop strictly before {corner:?}"));
            }
        } else if cpp_fwd_path.last() != Some(&corner) {
            return Err(format!("{name}: expected same-endpoint suboptimality witness to reach {corner:?}"));
        }

        // 2. Forward greedy walk must incur strictly higher accumulated DTW cost than backward.
        let fwd_cost = case["cpp_fwd_path_cost"].as_f64().ok_or("missing cpp_fwd_path_cost")?;
        let bwd_cost = case["cpp_bwd_path_cost"].as_f64().ok_or("missing cpp_bwd_path_cost")?;
        if !(fwd_cost > bwd_cost) {
            return Err(format!(
                "{name}: expected strict suboptimality (fwd_cost {fwd_cost} > bwd_cost {bwd_cost})"
            ));
        }

        // 3. Forward and backward distances must differ visibly.
        let cpp_fwd_bits = case["cpp_fwd_dist_bits"].as_str().ok_or("missing cpp_fwd_dist_bits")?;
        let cpp_bwd_bits = case["cpp_bwd_dist_bits"].as_str().ok_or("missing cpp_bwd_dist_bits")?;
        let torch_bits = case["torch_dist_bits"].as_str().ok_or("missing torch_dist_bits")?;
        if cpp_fwd_bits == cpp_bwd_bits {
            return Err(format!("{name}: forward and backward NSIM distances unexpectedly agreed"));
        }

        // 4. `torchzimtohrli` MUST match pinned `bca3c9cd` forward greedy walk (path AND 0 ULP bits),
        //    NOT standard backward traceback!
        check_pinned_forward_parity(&cpp_fwd_path, &torch_path)?;
        if torch_path == cpp_bwd_path {
            return Err(format!("{name}: torchzimtohrli matched backward traceback instead of bca3c9cd"));
        }
        if torch_bits != cpp_fwd_bits {
            return Err(format!(
                "{name}: torchzimtohrli distance bits {torch_bits} != pinned bca3c9cd forward bits {cpp_fwd_bits}"
            ));
        }
    }
    Ok(())
}

#[test]
fn minimal_matrices_prove_incompleteness_suboptimality_and_reject_mutants() {
    // 1. Exact integer-scaled witnesses matching the Lean theorems at BOTH (9, 10)
    //    and exact bca3c9cd weights (90394786214451761, 100000000000000000).
    for (dw, aw) in [(9_u128, 10_u128), (BCA3C9CD_DIAG_WEIGHT, BCA3C9CD_AXIAL_WEIGHT)] {
        // 3x3 equal-length endpoint incompleteness witness (as in Lean `forward_walk_incomplete_endpoint`).
        let (fwd3, bwd3, _fc3, bc3, dp3) = exact_integer_dtw(3, 3, &[0, 0, 1, 1], dw, aw);
        assert_eq!(fwd3, [(0, 0), (1, 1), (1, 2)]);
        assert_eq!(bwd3, [(0, 0), (1, 1), (2, 2)]);
        assert_ne!(fwd3.last(), Some(&(2, 2)));
        assert_eq!(bwd3.last(), Some(&(2, 2)));
        assert_eq!(bc3, dp3);
        assert_eq!(bc3, dw);

        // 4x4 equal-length strict suboptimality witness (as in Lean `forward_walk_strictly_suboptimal`).
        let (fwd4, bwd4, fc4, bc4, dp4) =
            exact_integer_dtw(4, 4, &[0, 10, 10, 1, 2, 10, 10, 10, 0], dw, aw);
        assert_eq!(fwd4, [(0, 0), (1, 1), (2, 1), (2, 2), (3, 3)]);
        assert_eq!(bwd4, [(0, 0), (1, 1), (2, 2), (3, 3)]);
        assert_eq!(fwd4.last(), Some(&(3, 3)));
        assert_eq!(bwd4.last(), Some(&(3, 3)));
        assert_eq!(bc4, dp4);
        assert_eq!(bc4, 2 * dw);
        assert_eq!(fc4, 3 * aw);
        assert!(fc4 > bc4);
    }

    // 2. Rectangular 2x3 zero matrix: forward stops at (1, 1), backward reaches (1, 2).
    let rect = from_costs(2, 3, &[0.0, 0.0]).unwrap();
    let rect_bwd = backward_traceback(&rect);
    assert_eq!(rect.path, [(0, 0), (1, 1)]);
    assert_eq!(rect_bwd, [(0, 0), (1, 1), (1, 2)]);
    assert!(check_backward_optimality(2, 3, &rect, &rect_bwd).is_ok());
    assert!(
        check_backward_optimality(2, 3, &rect, &rect.path)
            .unwrap_err()
            .contains("incomplete endpoint")
    );
    assert!(check_pinned_forward_parity(&rect.path, &rect_bwd).is_err());

    // 3. Checked-in equal-length `fixtures/alignment/supplied.json` (3x3).
    let supplied: Value =
        parse_unique_str(include_str!("../fixtures/alignment/supplied.json")).unwrap();
    let a3: Vec<Vec<f32>> = serde_json::from_value(supplied["a"].clone()).unwrap();
    let b3: Vec<Vec<f32>> = serde_json::from_value(supplied["b"].clone()).unwrap();
    let tr3 = align(&a3, &b3).unwrap();
    let bwd3 = backward_traceback(&tr3);
    assert_eq!(tr3.path, [(0, 0), (1, 1), (1, 2)]);
    assert_eq!(bwd3, [(0, 0), (1, 1), (2, 2)]);
    assert_eq!(nsim(&a3, &b3, &tr3.path).unwrap().distance.to_bits(), 0x0000_0000);
    assert_eq!(nsim(&a3, &b3, &bwd3).unwrap().distance.to_bits(), 0x3d03_1880);
    // Planted negative controls: backward mutant fails pinned parity; forward mutant fails optimality.
    assert!(check_pinned_forward_parity(&tr3.path, &bwd3).is_err());
    assert!(
        check_backward_optimality(3, 3, &tr3, &tr3.path)
            .unwrap_err()
            .contains("incomplete endpoint")
    );
    assert!(check_backward_optimality(3, 3, &tr3, &bwd3).is_ok());

    // 4. Real 1-band 4x4 frames exhibiting strict suboptimality on identical endpoints (0,0)->(3,3).
    let a4 = [vec![10.0_f32], vec![10.0], vec![11.0], vec![1010.0]];
    let b4 = [vec![10.0_f32], vec![10.0], vec![0.0], vec![1010.0]];
    let tr4 = align(&a4, &b4).unwrap();
    let bwd4 = backward_traceback(&tr4);
    assert_eq!(tr4.path, [(0, 0), (1, 1), (2, 1), (2, 2), (3, 3)]);
    assert_eq!(bwd4, [(0, 0), (1, 1), (2, 2), (3, 3)]);
    let fwd4_cost = path_weighted_cost(&tr4, &tr4.path);
    let bwd4_cost = path_weighted_cost(&tr4, &bwd4);
    assert!((fwd4_cost - 5.698840946134419).abs() < 1e-12);
    assert!((bwd4_cost - 4.247507227815331).abs() < 1e-12);
    assert!(fwd4_cost > bwd4_cost);
    assert_eq!(nsim(&a4, &b4, &tr4.path).unwrap().distance.to_bits(), 0x3c77_7080);
    assert_eq!(nsim(&a4, &b4, &bwd4).unwrap().distance.to_bits(), 0x3cce_cb80);
    // Planted negative controls:
    // - backward mutant fails pinned forward-walk parity
    // - forward mutant fails backward-traceback optimality (even though it reaches (3, 3)!)
    assert!(check_pinned_forward_parity(&tr4.path, &bwd4).is_err());
    assert!(
        check_backward_optimality(4, 4, &tr4, &tr4.path)
            .unwrap_err()
            .contains("strictly suboptimal")
    );
    assert!(check_backward_optimality(4, 4, &tr4, &bwd4).is_ok());
}

#[test]
fn real_waveform_witnesses_verify_bca3c9cd_torchzimtohrli_parity_and_reject_backward_mutants() {
    // 1. Pinned Modal observation passes completely (both synthetic waveform witnesses,
    //    exact SHA-256 input verification, exact forward path parity, and 0 ULP distance parity).
    assert_eq!(verify_waveform_observation(PINNED_WAVEFORM_OBSERVATION_JSON), Ok(()));

    let baseline = parse_unique_str(PINNED_WAVEFORM_OBSERVATION_JSON).unwrap();

    // 2. Planted backward-traceback mutant on Witness 1 (two_burst_detour_12f):
    //    substituting backward traceback path & distance into torchzimtohrli MUST fail!
    let mut bwd_mutant_1 = baseline.clone();
    bwd_mutant_1["cases"][0]["torch_path"] = baseline["cases"][0]["cpp_bwd_path"].clone();
    bwd_mutant_1["cases"][0]["torch_dist_bits"] = baseline["cases"][0]["cpp_bwd_dist_bits"].clone();
    let err = verify_waveform_observation(&bwd_mutant_1.to_string()).unwrap_err();
    assert!(err.contains("forward-walk mismatch"), "unexpected error: {err}");

    // 3. Planted path-only backward mutant on Witness 2 (suboptimal_same_endpoint_12f):
    //    even if the scalar distance stayed at `3c152e40`, changing the path to backward
    //    traceback MUST still fail!
    let mut path_only_mutant_2 = baseline.clone();
    path_only_mutant_2["cases"][1]["torch_path"] = baseline["cases"][1]["cpp_bwd_path"].clone();
    let err = verify_waveform_observation(&path_only_mutant_2.to_string()).unwrap_err();
    assert!(err.contains("forward-walk mismatch"), "unexpected error: {err}");

    // 4. Planted distance-only backward mutant on Witness 2:
    //    keeping the forward path while substituting the backward distance MUST fail!
    let mut dist_only_mutant_2 = baseline.clone();
    dist_only_mutant_2["cases"][1]["torch_dist_bits"] =
        baseline["cases"][1]["cpp_bwd_dist_bits"].clone();
    let err = verify_waveform_observation(&dist_only_mutant_2.to_string()).unwrap_err();
    assert!(err.contains("distance bits"), "unexpected error: {err}");

    // 5. Planted waveform input-hash tampering and duplicate-key JSON tampering MUST fail!
    let mut bad_sha = baseline.clone();
    bad_sha["cases"][0]["ref_sha256"] = json!("0".repeat(64));
    assert!(verify_waveform_observation(&bad_sha.to_string()).is_err());

    let duplicate_key = PINNED_WAVEFORM_OBSERVATION_JSON
        .replacen(r#""schema":"#, r#""schema":"dtw-forward-walk-observation-v1","schema":"#, 1);
    assert!(verify_waveform_observation(&duplicate_key).is_err());

    // 6. Restoring the pinned observation recovers Ok(()).
    assert_eq!(verify_waveform_observation(&baseline.to_string()), Ok(()));
}

// The path is observed at Google's NSIM call. Only the time bins are derived.
// See docs/reference-bugs.md for the waveform, build and Torch replays.
#[test]
fn equal_duration_chirps_can_leave_a_reference_window_empty() {
    use verifyzimtohrli::alignment::valid_path;

    let raw = include_str!("../fixtures/alignment/chirp-paths.jsonl");
    assert_eq!(
        to_hex(Sha256::digest(raw)),
        "0e96a4e43d3ffb8f6ee2a0203a2f63e5d58edbff0af854c5ace65b53aedb5868"
    );
    let paths: Vec<Vec<Position>> = raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    // Identity, six increasing delays and the reversed 4,096-sample delay.
    // Each count includes repeated positions. The third clock uses max(i,j).
    let expected = [
        (86, (85, 85), [6, 6, 6]),
        (92, (78, 85), [0, 7, 7]),
        (97, (76, 85), [0, 7, 7]),
        (94, (74, 85), [0, 7, 7]),
        (117, (71, 85), [0, 7, 7]),
        (110, (69, 85), [0, 6, 6]),
        (134, (65, 85), [0, 11, 11]),
        (92, (85, 78), [7, 0, 7]),
    ];
    assert_eq!(paths.len(), expected.len());
    for (path, (length, last, counts)) in paths.iter().zip(expected) {
        assert!(valid_path(86, 86, path));
        assert_eq!(path.len(), length);
        assert_eq!(path.last(), Some(&last));
        let mut windows = [[0usize; 16]; 3];
        for &(i, j) in path {
            for (histogram, frame) in windows.iter_mut().zip([i, j, i.max(j)]) {
                histogram[frame * 564 / 3000] += 1;
            }
        }
        assert_eq!(windows.map(|h| h.iter().sum::<usize>()), [length; 3]);
        assert_eq!(windows.map(|h| h[15]), counts);
    }
    // Planted mistakes: swapping the timestamp axes, or counting each reference
    // frame once, changes what the last window holds for the first delay.
    let last_window = |frames: Vec<usize>| frames.iter().filter(|&&f| f * 564 / 3000 == 15).count();
    let (_, _, [by_i, by_j, _]) = expected[1];
    let swapped = last_window(paths[1].iter().map(|&(i, _)| i).collect());
    assert_eq!(swapped, by_i);
    assert_ne!(swapped, by_j);
    let mut unique: Vec<usize> = paths[1].iter().map(|&(_, j)| j).collect();
    unique.dedup();
    assert!(unique.len() < paths[1].len());
    assert_ne!(last_window(unique), by_j);
    // Completing the edge manufactures support. Storage padding is also invalid.
    let mut extra = paths[1].clone();
    extra.extend((79..=85).map(|i| (i, 85)));
    assert!(!valid_path(86, 86, &extra));
    let mut padded = paths[1].clone();
    padded.push((0, 0));
    assert!(!valid_path(86, 86, &padded));
    assert!(valid_path(86, 86, &paths[1]));
}
