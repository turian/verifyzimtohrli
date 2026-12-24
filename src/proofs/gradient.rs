//! What the gradient classification accepts.
use super::*;

fn observation(distance: f32, margin: f64, path: Vec<(usize, usize)>) -> Observation {
    Observation {
        distance,
        margin,
        branch: Branch {
            frames: [1, 1],
            bands: 1,
            maxima: [0, 0],
            scale: Scale::Unscaled,
            path,
            nonlinear: vec![1],
        },
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn observations_reject_nonfinite_numbers() {
    let distance: f32 = kani::any();
    let margin: f64 = kani::any();
    let accepted = observation(distance, margin, vec![(0, 0)]).validate().is_ok();
    assert!(
        accepted
            == (distance >= 0.0
                && distance <= 1.0
                && margin.is_finite()
                && !margin.is_sign_negative())
    );
    kani::cover!(accepted && distance.is_subnormal());
    kani::cover!(accepted && margin == 0.0);
}

/// The distances `probe` accepts cannot give a nonfinite slope or budget.
#[kani::proof]
#[kani::unwind(6)]
fn probe_slopes_and_budgets_are_finite() {
    let (minus, plus): (f32, f32) = (kani::any(), kani::any());
    kani::assume(minus >= 0.0 && minus <= 1.0 && plus >= 0.0 && plus <= 1.0);
    for h in STEPS {
        let (slope, budget) = centered_slope(minus, plus, h);
        assert!(slope.abs() <= 1024.0);
        assert!(budget > 0.0 && budget < 10.0);
    }
    kani::cover!(minus != plus);
}

// `stable_with` compares `[usize; 2]` fields byte by byte, so the two
// classification harnesses must unwind past 16 bytes.
type Classify = fn(
    &Observation,
    &[Difference],
    &[Difference],
    &[Option<bool>],
    f64,
    f64,
    bool,
) -> Verdict;

fn classification_claim(classify: Classify) {
    let margins: [f64; 3] = [kani::any(), kani::any(), kani::any()];
    let [s0, s1, b0, b1, gap, gap_budget]: [f64; 6] = kani::any();
    let agreements: [Option<bool>; 2] = [kani::any(), kani::any()];
    let require_signal: bool = kani::any();
    let step = |slope, budget| Difference {
        h: STEPS[3],
        minus: observation(0.5, margins[1], Vec::new()),
        plus: observation(0.5, margins[2], Vec::new()),
        slope,
        one_sided_gap: 0.0,
        projection: 0.0,
        projected_changes: [0.0, 0.0],
        budget,
        exact: true,
    };
    let fine = [step(s0, b0), step(s1, b1)];
    let original = observation(0.5, margins[0], Vec::new());
    let verdict = classify(&original, &fine, &fine, &agreements, gap, gap_budget, require_signal);
    let agreed = verdict == Verdict::Agreement;
    if agreed {
        assert!(margins.iter().all(|&m| m > 0.0), "agreement needs positive margins");
        assert!(!s0.is_nan() && !s1.is_nan() && !b0.is_nan() && !b1.is_nan(), "no NaN slope");
        assert!(gap.abs() <= gap_budget, "a NaN gap never agrees");
        if (b0 + b1).is_finite() {
            assert!(s0.is_finite() && s1.is_finite(), "finite budgets need finite slopes");
        }
        if gap_budget.is_finite() {
            assert!(gap.is_finite(), "a finite budget needs a finite gap");
        }
        if require_signal {
            assert!(s0.abs() > 4.0 * b0 && s1.abs() > 4.0 * b1, "signal is required");
        }
        assert!(agreements == [Some(true), Some(true)], "both fine steps are certified");
    }
    kani::cover!(agreed && gap_budget == 0.0);
    kani::cover!(agreed && margins[0] < f64::MIN_POSITIVE);
    // These rules alone accept infinite budgets. `probe` cannot produce them.
    kani::cover!(agreed && gap.is_infinite() && gap_budget.is_infinite());
}

#[kani::proof]
#[kani::unwind(18)]
fn classification_rule() {
    classification_claim(classify_verdict);
}

/// The mistake: a gap check written as "greater than" lets NaN through.
#[kani::proof]
#[kani::unwind(18)]
fn planted_nan_gap_agrees() {
    classification_claim(|original, all, fine, agreements, gap, gap_budget, signal| {
        let gap = if gap.is_nan() { 0.0 } else { gap };
        let gap_budget = if gap_budget.is_nan() { 0.0 } else { gap_budget };
        classify_verdict(original, all, fine, agreements, gap, gap_budget, signal)
    });
}

#[kani::proof]
#[kani::unwind(13)]
fn budget_check_refuses_bad_operands() {
    let (span, slope, budget): (f64, f64, f64) = (kani::any(), kani::any(), kani::any());
    let mut sum = ExactSum::ZERO;
    sum.overflow = kani::any();
    let bad_span = !(span.is_finite() && span >= f64::MIN_POSITIVE);
    kani::assume(
        sum.overflow || bad_span || !slope.is_finite() || !budget.is_finite() || budget < 0.0,
    );
    assert!(within_budget(sum, span, slope, budget).is_none());
    kani::cover!(slope.is_nan());
    kani::cover!(budget < 0.0);
    kani::cover!(span == 0.0);
}

#[kani::proof]
#[kani::unwind(5)]
fn owned_gradients_are_finite_and_do_not_leak() {
    let g: [f32; 3] = kani::any();
    let (start, end): (usize, usize) = (kani::any(), kani::any());
    kani::assume(start <= 3 && end <= 4);
    let result = owned_vjp(Some(&g), 3, start..end);
    if result.is_ok() {
        for i in 0..3 {
            assert!(g[i].is_finite());
            assert!((start <= i && i < end) || g[i] == 0.0);
        }
    }
    kani::cover!(result.is_ok() && g[0].is_subnormal());
    kani::cover!(matches!(result, Err(Error::Leakage(0))) && g[0].is_subnormal());
}
