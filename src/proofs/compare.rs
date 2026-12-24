//! What the numerical tolerance rules accept, for every binary64 input.
use super::Budget;

fn plain(x: f64) -> bool {
    x.is_finite() && !x.is_sign_negative()
}

fn rule(absolute: f64, relative: f64) -> Budget {
    Budget { field: String::new(), units: String::new(), absolute, relative }
}

fn allowance_claim(accepts: fn(f64, f64) -> bool) {
    let (absolute, relative): (f64, f64) = (kani::any(), kani::any());
    let accepted = accepts(absolute, relative);
    if accepted {
        assert!(absolute.is_finite() && relative.is_finite(), "an accepted allowance is finite");
        assert!(
            !absolute.is_sign_negative() && !relative.is_sign_negative(),
            "an accepted allowance has no sign bit"
        );
    } else {
        assert!(!(plain(absolute) && plain(relative)), "every plain allowance is accepted");
    }
    kani::cover!(accepted && absolute == 0.0 && relative == 0.0);
    kani::cover!(accepted && absolute > 0.0 && absolute < f64::MIN_POSITIVE);
}

#[kani::proof]
fn allowance_rule() {
    allowance_claim(Budget::valid_allowance);
}

/// The mistake: `>= 0.0` also accepts negative zero.
#[kani::proof]
fn planted_allowance_accepts_negative_zero() {
    allowance_claim(|a, r| a.is_finite() && r.is_finite() && a >= 0.0 && r >= 0.0);
}

/// Even for allowances no policy may state.
#[kani::proof]
fn tolerance_is_finite_or_refused() {
    let budget = rule(kani::any(), kani::any());
    let reference: f64 = kani::any();
    let tolerance = Budget::effective_tolerance(Some(&budget), reference);
    if let Ok(t) = tolerance {
        assert!(t.is_finite());
    }
    assert!(Budget::effective_tolerance(None, reference) == Ok(0.0));
    kani::cover!(tolerance.is_err());
    kani::cover!(matches!(tolerance, Ok(t) if t < 0.0));
}

#[kani::proof]
fn tolerance_of_an_accepted_allowance() {
    let (absolute, relative, reference): (f64, f64, f64) = (kani::any(), kani::any(), kani::any());
    kani::assume(Budget::valid_allowance(absolute, relative));
    let tolerance = Budget::effective_tolerance(Some(&rule(absolute, relative)), reference);
    if !reference.is_finite() {
        assert!(tolerance.is_err());
    }
    if let Ok(t) = tolerance {
        assert!(t >= 0.0);
    }
    // A relative allowance alone grants nothing at a zero reference.
    if absolute == 0.0 && reference == 0.0 {
        assert!(tolerance == Ok(0.0));
    }
    kani::cover!(absolute == 0.0 && relative > 0.0 && reference == 0.0);
    kani::cover!(matches!(tolerance, Ok(t) if t > 0.0 && t < f64::MIN_POSITIVE));
}

fn agreement_claim(agrees: fn(bool, f64, f64, f64) -> bool) {
    let same_word: bool = kani::any();
    let (x, y, tolerance): (f64, f64, f64) = (kani::any(), kani::any(), kani::any());
    let passed = agrees(same_word, x, y, tolerance);
    if same_word {
        assert!(passed, "equal words agree");
    } else if passed {
        assert!(tolerance > 0.0, "unequal words need a positive tolerance");
        assert!(!x.is_nan() && !y.is_nan(), "a NaN operand never passes on tolerance");
        // An infinite tolerance would pass infinity. The claims above show
        // that `effective_tolerance` never returns one.
        if tolerance.is_finite() {
            assert!(x.is_finite() && y.is_finite(), "infinity needs an infinite tolerance");
        }
    }
    kani::cover!(passed && !same_word && tolerance < f64::MIN_POSITIVE);
    // Equal NaN words do agree here. `finite_value` keeps them out.
    kani::cover!(passed && same_word && x.is_nan());
}

#[kani::proof]
fn operand_rule() {
    agreement_claim(Budget::operand_agrees);
}

/// The mistake: "not greater" is true for NaN.
#[kani::proof]
fn planted_nan_operand_passes() {
    agreement_claim(|same, x, y, t| same || (t > 0.0 && !((x - y).abs() > t)));
}
