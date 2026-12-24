// The harness puts the Rust source selected for extraction beside this probe.
mod alignment_step;

fn main() {
    // Every comparison at (1, 1) ties, and the walk ends with one column left over.
    let grid = [[0, 9, 9, 9], [9, 1, 5, 5], [9, 5, 5, 5]].map(Vec::from);
    let expected: &[(u32, u32)] = match std::env::args().nth(1).as_deref() {
        Some("pristine") => &[(0, 0), (1, 1), (2, 2)],
        Some("inverted-branch") => &[(0, 0), (1, 0), (1, 1), (2, 1)],
        Some("wrong-neighbor") => &[(0, 0), (0, 1), (1, 1), (1, 2), (2, 3)],
        Some("early-stop") => &[(0, 0), (1, 1)],
        Some("forced-tail") => &[(0, 0), (1, 1), (2, 2), (2, 3)],
        _ => panic!("expected pristine or a planted mistake"),
    };
    assert_eq!(alignment_step::walk(&grid, 2, 3), expected, "wrong path");
}
