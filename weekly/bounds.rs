//! Kani checks the same production source as the extraction workflow.
#![allow(dead_code)]
#[path = "../src/alignment_step.rs"]
mod model;

#[kani::proof]
fn decision() {
    let [i, j, a, b, d, r, e]: [u32; 7] = kani::any();
    let got = model::step(i, j, a, b, r < d, e < r, e < d);
    let expected = if i >= a || j >= b {
        (i, j)
    } else if d <= r && d <= e {
        (i + 1, j + 1)
    } else if r <= e {
        (i + 1, j)
    } else {
        (i, j + 1)
    };
    assert_eq!(got, expected);
    kani::cover!(i < a && j < b && d == r && r == e);
    kani::cover!(i == u32::MAX);
}
