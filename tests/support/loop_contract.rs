//! What the caller of `step` owes on a supplied prefix matrix. We read the matrix
//! as given and leave its floating-point recurrence to other checks.
//! `tests/alignment_loop.rs` also compiles this file beside each altered caller.

pub type Pair = (usize, usize);
/// A decision's cell, its recorded costs, the selected cell and the margin.
pub type Taken = (Pair, [f64; 3], Pair, f64);

/// Diagonal, reference-only and estimate-only successors, in that order.
fn successors((i, j): Pair) -> [Pair; 3] {
    [(i + 1, j + 1), (i + 1, j), (i, j + 1)]
}

/// Lean `runWalk` over finite costs. A later successor must be strictly cheaper
/// to replace an earlier one, and the walk stops at the first edge.
fn run_walk(prefix: &[Vec<f64>]) -> Vec<Pair> {
    let mut path = vec![(0, 0)];
    let mut at = (0, 0);
    while at.0 + 1 < prefix.len() && at.1 + 1 < prefix[0].len() {
        let next = successors(at);
        let mut best = next[0];
        for (r, c) in [next[1], next[2]] {
            if prefix[r][c] < prefix[best.0][best.1] {
                best = (r, c);
            }
        }
        at = best;
        path.push(at);
    }
    path
}

/// Report the first broken clause. We compare the whole path before the records.
pub fn check(prefix: &[Vec<f64>], walk: &[Taken], path: &[Pair]) -> Result<(), String> {
    let model = run_walk(prefix);
    for k in 0..model.len().max(path.len()) {
        let (expected, got) = (model.get(k), path.get(k));
        if expected != got {
            return Err(format!("path[{k}]: expected {expected:?}, got {got:?}"));
        }
    }
    if walk.len() + 1 != path.len() {
        return Err(format!("{} decisions for {} cells", walk.len(), path.len()));
    }
    for (k, &(at, costs, selected, margin)) in walk.iter().enumerate() {
        if at != path[k] || selected != path[k + 1] {
            return Err(format!("decision {k} is not the live cursor's move"));
        }
        let read = successors(at).map(|(r, c)| prefix[r][c]);
        if costs.map(f64::to_bits) != read.map(f64::to_bits) {
            return Err(format!("decision {k}: read {costs:?}, successors {read:?}"));
        }
        let mut sorted = read;
        sorted.sort_by(f64::total_cmp);
        if margin != sorted[1] - sorted[0] {
            return Err(format!("decision {k}: wrong margin {margin}"));
        }
    }
    Ok(())
}
