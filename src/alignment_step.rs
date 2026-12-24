/// Return the next cell of the forward walk on a zero-based grid.
///
/// `a` and `b` are the last valid indices. For a valid walk, start in
/// bounds. At or beyond either edge the position is unchanged and the
/// comparison flags are ignored. In the interior, derive all three flags
/// from the same finite diagonal, reference-only and estimate-only costs
/// `d`, `r`, `e`. Pass `rd = r < d`, `er = e < r` and `ed = e < d`.
/// Ties favor the diagonal, then the reference, then the estimate.
///
/// The guard makes every increment safe even when a last index is `u32::MAX`.
pub fn step(i: u32, j: u32, a: u32, b: u32, rd: bool, er: bool, ed: bool) -> (u32, u32) {
    if i >= a || j >= b {
        return (i, j);
    }
    if rd {
        if er { (i, j + 1) } else { (i + 1, j) }
    } else if ed {
        (i, j + 1)
    } else {
        (i + 1, j + 1)
    }
}

/// Return a key whose integer order is the order of the costs.
///
/// The bit patterns of nonnegative binary64 numbers increase with their values.
/// We refuse NaN, infinity and any negative sign, including negative zero, whose
/// patterns would sort wrongly. The tests check this order. The proof assumes it.
pub fn order_key(cost: f64) -> u64 {
    let key = cost.to_bits();
    assert!(key <= f64::MAX.to_bits(), "cannot order the cost {cost:?}");
    key
}

/// Return every cell of the forward walk, from the origin to the first edge.
///
/// `a` and `b` are the last valid indices, so `grid` has `a + 1` rows of `b + 1`
/// keys. A smaller key means a cheaper cell, and equal keys mean equal costs.
/// We read the keys and decide each move here, so the extracted proof covers
/// which neighbors we compare, how we compare them and where we stop.
///
/// The path has at most `a + b` cells once it leaves the origin, because every move
/// advances an index. We also stop at that length, so a wrong `step` returns a wrong
/// path instead of running forever. The proof shows that this never cuts a walk short.
pub fn walk(grid: &[Vec<u64>], a: u32, b: u32) -> Vec<(u32, u32)> {
    let mut path = Vec::new();
    path.push((0, 0));
    let mut i = 0;
    let mut j = 0;
    while i < a && j < b && path.len() != a as usize + b as usize {
        let row = i as usize;
        let col = j as usize;
        let d = grid[row + 1][col + 1];
        let r = grid[row + 1][col];
        let e = grid[row][col + 1];
        let next = step(i, j, a, b, r < d, e < r, e < d);
        i = next.0;
        j = next.1;
        path.push(next);
    }
    path
}
