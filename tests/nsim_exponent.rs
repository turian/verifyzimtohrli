//! NSIM's two powers use binary32 exponents.
//!
//! Authority: pinned `google/zimtohrli` (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`,
//! `cpp/zimt/zimtohrli.cc:316-344`), which holds both exponents in float vectors.
//! torchzimtohrli passed Python floats, which Torch 2.16.0 does not narrow, so a
//! score could differ by one float32 step between Torch 2.14.1 and 2.16.0.
//! These words say nothing about Highway's `Pow` on other operands.

use verifyzimtohrli::alignment::nsim;

/// Cell (1, 0) of a two-step, one-band comparison.
fn cell(a: [f32; 2], b: [f32; 2]) -> verifyzimtohrli::alignment::Window {
    let frames = |x: [f32; 2]| x.map(|v| vec![v]).to_vec();
    let mut similarity = nsim(&frames(a), &frames(b), &[(0, 0), (1, 1)]).unwrap();
    similarity.cells.pop().unwrap()
}

/// The planted mistake: the same base raised with the binary64 exponent.
fn binary64_exponent(base: f32, exponent: f64) -> u32 {
    (f64::from(base).powf(exponent) as f32).to_bits()
}

#[test]
fn intensity_uses_the_binary32_exponent() {
    let cell = cell([15.0, 35.5], [1.5625, 11.375]);
    let base = (2.0 * (cell.mean[0] * cell.mean[1]).sqrt() + 26.426389124321354_f32)
        / cell.intensity_denominator;
    assert_eq!(cell.intensity.to_bits(), 0x3f63_9be0);
    assert_eq!(binary64_exponent(base, 1.0500187278772866), 0x3f63_9be1);
}

#[test]
fn structure_uses_the_binary32_exponent() {
    let cell = cell([27.25, 31.5625], [17.1875, 45.4375]);
    assert_eq!(cell.structure.to_bits(), 0x3f65_52c2);
    assert_eq!(
        binary64_exponent(cell.structure_base, 0.25808223975919764),
        0x3f65_52c3
    );
}
