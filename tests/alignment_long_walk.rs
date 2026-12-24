//! A walk whose column index needs more than 8 bits. A walk stops at its first
//! edge, so a grid with one long axis and one or two cells on the other barely
//! moves. Tracked in https://github.com/turian/verifyzimtohrli/issues/498.

use verifyzimtohrli::alignment::{Position, from_costs, valid_path};
use verifyzimtohrli::alignment_step::{order_key, walk};

const ROWS: usize = 3;
const COLS: usize = 1365;

#[test]
fn a_long_walk_keeps_its_full_width_indices() {
    // Row 1 costs nothing and row 2 costs one. From (0,0) only the diagonal is
    // reachable. From each (1,j) with j < 1364 the east cell (1,j+1) costs zero,
    // while both cells in row 2 cost more. The walk stops at the last column.
    let mut interior = vec![0.0; COLS - 1];
    interior.resize(2 * (COLS - 1), 1.0);
    let expected: Vec<Position> = std::iter::once((0, 0))
        .chain((1..COLS).map(|j| (1, j)))
        .collect();

    let trace = from_costs(ROWS, COLS, &interior).unwrap();
    assert_eq!(trace.path, expected);
    assert_eq!(trace.walk.len(), COLS - 1);

    // Controls: cut the last indices, then the returned coordinates, to 8 bits.
    // The check on the caller's path must reject both.
    let keys: Vec<Vec<u64>> = trace
        .prefix
        .iter()
        .map(|row| row.iter().copied().map(order_key).collect())
        .collect();
    let cut = |index: u32| u32::from(index as u8);
    let (a, b) = (ROWS as u32 - 1, COLS as u32 - 1);
    let wide = |path: Vec<(u32, u32)>| -> Vec<Position> {
        path.into_iter()
            .map(|(i, j)| (i as usize, j as usize))
            .collect()
    };
    assert_eq!(wide(walk(&keys, a, b)), expected);

    let short = wide(walk(&keys, cut(a), cut(b)));
    assert_eq!(short.last(), Some(&(1, 84)));
    assert!(!valid_path(ROWS, COLS, &short));

    let wrapped = wide(
        walk(&keys, a, b)
            .into_iter()
            .map(|(i, j)| (cut(i), cut(j)))
            .collect(),
    );
    assert_eq!(wrapped[256], (1, 0));
    assert!(!valid_path(ROWS, COLS, &wrapped));
}
