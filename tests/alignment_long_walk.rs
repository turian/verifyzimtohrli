//! Walks whose row or column index needs more than 8 bits. A walk stops at its first
//! edge, so a grid with one long axis and one or two cells on the other barely
//! moves. Tracked in https://github.com/turian/verifyzimtohrli/issues/498.

use verifyzimtohrli::alignment::{Position, from_costs, valid_path};
use verifyzimtohrli::alignment_step::{order_key, walk};

const LONG: usize = 1365;

fn check(
    (rows, cols): (usize, usize),
    interior: &[f64],
    expected: &[Position],
    short_end: Position,
    wrapped_256: Position,
) {
    let trace = from_costs(rows, cols, interior).unwrap();
    assert_eq!(trace.path, expected);
    assert_eq!(trace.walk.len(), LONG - 1);

    // Controls: cut the last indices, then the returned coordinates, to 8 bits.
    // The check on the caller's path must reject both.
    let keys: Vec<Vec<u64>> = trace
        .prefix
        .iter()
        .map(|row| row.iter().copied().map(order_key).collect())
        .collect();
    let cut = |index: u32| u32::from(index as u8);
    let (a, b) = (rows as u32 - 1, cols as u32 - 1);
    let wide = |path: Vec<(u32, u32)>| -> Vec<Position> {
        path.into_iter()
            .map(|(i, j)| (i as usize, j as usize))
            .collect()
    };
    let short = wide(walk(&keys, cut(a), cut(b)));
    assert_eq!(short.last(), Some(&short_end));
    assert!(!valid_path(rows, cols, &short));

    let wrapped = wide(
        walk(&keys, a, b)
            .into_iter()
            .map(|(i, j)| (cut(i), cut(j)))
            .collect(),
    );
    assert_eq!(wrapped[256], wrapped_256);
    assert!(!valid_path(rows, cols, &wrapped));
}

#[test]
fn a_long_walk_keeps_its_full_width_column() {
    // Row 1 costs nothing and row 2 costs one. From (0,0) only the diagonal is
    // reachable. From each (1,j) with j < 1364 the east cell (1,j+1) costs zero,
    // while both cells in row 2 cost more. The walk stops at the last column.
    let mut interior = vec![0.0; LONG - 1];
    interior.resize(2 * (LONG - 1), 1.0);
    let expected: Vec<Position> = std::iter::once((0, 0))
        .chain((1..LONG).map(|j| (1, j)))
        .collect();
    check((3, LONG), &interior, &expected, (1, 84), (1, 0));
}

#[test]
fn a_long_walk_keeps_its_full_width_row() {
    // The same grid transposed: column 1 costs nothing and column 2 costs one.
    let interior = [0.0, 1.0].repeat(LONG - 1);
    let expected: Vec<Position> = std::iter::once((0, 0))
        .chain((1..LONG).map(|i| (i, 1)))
        .collect();
    check((LONG, 3), &interior, &expected, (84, 1), (0, 1));
}
