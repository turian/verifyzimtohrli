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
