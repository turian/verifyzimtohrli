//! Which channel distances the study readers accept.
use super::{checked_google_rank_key, valid_distance};

#[kani::proof]
fn distance_domain() {
    let d: f64 = kani::any();
    let google: bool = kani::any();
    let accepted = valid_distance(d, google);
    if accepted {
        assert!(d >= 0.0 && d <= 1.0);
        assert!(f64::from(d as f32) == d);
        if google {
            // No subnormal: the smallest nonzero distance is 2^-24.
            assert!(d == 0.0 || d >= 1.0 / 16_777_216.0);
        }
    }
    // Negative zero and, outside the Google profile, binary32 subnormals pass.
    kani::cover!(accepted && d == 0.0 && d.is_sign_negative());
    kani::cover!(accepted && !google && d > 0.0 && d < f64::from(f32::MIN_POSITIVE));
}

#[kani::proof]
#[kani::unwind(4)]
fn rank_keys_need_two_accepted_distances() {
    let channels: [f64; 2] = [kani::any(), kani::any()];
    let key = checked_google_rank_key(channels);
    assert!(key.is_some() == (valid_distance(channels[0], true) && valid_distance(channels[1], true)));
    if let Some(k) = key {
        assert!(k <= 1 << 49);
    }
    kani::cover!(key == Some(0));
    kani::cover!(key.is_none());
}
