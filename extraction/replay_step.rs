// The harness puts the Rust source selected for extraction beside this probe.
mod alignment_step;

fn main() {
    let expected = match std::env::args().nth(1).as_deref() {
        Some("pristine") => (1, 1),
        Some("mutant") => (1, 0),
        _ => panic!("expected pristine or mutant"),
    };
    let [d, r, e] = [0_u32; 3];
    let actual = alignment_step::step(0, 0, 1, 1, r < d, e < r, e < d);
    assert_eq!(actual, expected, "wrong successor on the all-equal grid");
}
