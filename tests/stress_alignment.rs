//! Bounded-exhaustive differential of the forward walk and the IEEE selector.
//! The oracle states the Lean `Preferred` rule over exact real prefix costs.
//! It shares no code with the walker or its prefix recurrence.
//! It is independent of src/alignment.rs in arithmetic and selection rule, but it
//! restates the same prefix recurrence and constant K from the same reading of
//! zimtohrli.cc, so an error in that reading would be shared.
use std::cmp::Ordering;
use verifyzimtohrli::alignment::{Position, align, from_costs, valid_path};
use verifyzimtohrli::alignment_step::step;

// The pinned diagonal weight, as a binary64 value.
const K: f64 = 0.90394786214451761;

// An exact prefix cost K·p + q for integer local costs. None is the border.
type Exact = Option<(i128, i128)>;

fn exact_cmp(x: Exact, y: Exact) -> Ordering {
    match (x, y) {
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Greater,
        (_, None) => Ordering::Less,
        (Some((p, q)), Some((u, v))) => {
            // K = m / 2^s exactly, so compare m (p - u) + 2^s (q - v) with zero.
            let bits = K.to_bits();
            let m = i128::from((bits & ((1 << 52) - 1)) | (1 << 52));
            let s = 1075 - ((bits >> 52) & 0x7ff) as u32;
            (m * (p - u) + ((q - v) << s)).cmp(&0)
        }
    }
}

// Lean `Preferred`: the minimum, with ties to diagonal, then reference, then estimate.
fn preferred<T: Copy>(costs: [T; 3], cmp: impl Fn(T, T) -> Ordering) -> usize {
    (0..3)
        .min_by(|&x, &y| cmp(costs[x], costs[y]).then(x.cmp(&y)))
        .unwrap()
}

fn exact_walk(rows: usize, cols: usize, local: &[i128], axial_first: bool) -> Vec<Position> {
    let mut c: Vec<Vec<Exact>> = vec![vec![None; cols]; rows];
    c[0][0] = Some((0, 0));
    for i in 1..rows {
        for j in 1..cols {
            let l = local[(i - 1) * (cols - 1) + j - 1];
            let add = |x: Exact, dp, dq| x.map(|(p, q)| (p + dp, q + dq));
            let options = [
                add(c[i - 1][j - 1], l, 0),
                add(c[i - 1][j], 0, l),
                add(c[i][j - 1], 0, l),
            ];
            c[i][j] = options.into_iter().min_by(|&x, &y| exact_cmp(x, y)).unwrap();
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut path = vec![(0, 0)];
    while i + 1 < rows && j + 1 < cols {
        let next = [(i + 1, j + 1), (i + 1, j), (i, j + 1)];
        let costs = next.map(|(r, k)| c[r][k]);
        let mut pick = preferred(costs, exact_cmp);
        // Control: the Lean `changedTie` selector lets the estimate win an axial tie.
        if axial_first && pick == 1 && exact_cmp(costs[2], costs[1]).is_le() {
            pick = 2;
        }
        (i, j) = next[pick];
        path.push((i, j));
    }
    path
}

#[test]
fn every_small_grid_follows_the_lean_rule_over_exact_costs() {
    let mut controls_caught = 0;
    // For interior sizes a × b with a, b in 0..=4: the sum of 3^(ab) over ab <= 9
    // is 34 590, and the sum of 2^(ab) over all 25 shapes is 74 963.
    for (values, limit, expected_grids) in [(&[0_i128, 1, 2][..], 9, 34_590), (&[0_i128, 1][..], 16, 74_963)] {
        let (mut grids, mut departures, mut first) = (0, 0, None);
        for rows in 1..=5 {
            for cols in 1..=5 {
                let n = (rows - 1) * (cols - 1);
                if n > limit {
                    continue;
                }
                for code in 0..values.len().pow(n as u32) {
                    let local: Vec<i128> = (0..n)
                        .map(|k| values[code / values.len().pow(k as u32) % values.len()])
                        .collect();
                    let costs: Vec<f64> = local.iter().map(|&v| v as f64).collect();
                    let trace = from_costs(rows, cols, &costs).unwrap();
                    assert!(valid_path(rows, cols, &trace.path));
                    assert!(trace.path.len() <= rows + cols - 1);
                    // The selected move satisfies Preferred over the stored binary64 costs.
                    for (k, decision) in trace.walk.iter().enumerate() {
                        let (i, j) = trace.path[k];
                        let pick = preferred(decision.costs, |x, y| x.partial_cmp(&y).unwrap());
                        let next = [(i + 1, j + 1), (i + 1, j), (i, j + 1)][pick];
                        assert_eq!(trace.path[k + 1], next, "{rows}x{cols} {local:?}");
                    }
                    if exact_walk(rows, cols, &local, false) != trace.path {
                        departures += 1;
                        first.get_or_insert((rows, cols, local.clone()));
                    }
                    if exact_walk(rows, cols, &local, true) != trace.path {
                        controls_caught += 1;
                    }
                    grids += 1;
                }
            }
        }
        assert_eq!(grids, expected_grids);
        assert_eq!(departures, 0, "first departure {first:?}");
    }
    // The changed tie rule must be distinguishable on these inventories.
    assert!(controls_caught > 0);
}

// Binary64 addition absorbs a unit increment above 2^53. The real reference
// route costs one more than the estimate route, but both store the same value.
// A characterization of the model/exact gap, recorded at
// https://github.com/turian/verifyzimtohrli/issues/69#issuecomment-7782627951
#[test]
fn an_absorbed_increment_turns_a_strict_estimate_win_into_a_reference_tie() {
    let x: i128 = 1 << 62;
    let local = [x, 0, 1, 1 << 20]; // (1,1), (1,2), (2,1), (2,2)
    let costs = local.map(|v| v as f64);
    let trace = from_costs(3, 3, &costs).unwrap();
    let [d, r, e] = trace.walk[1].costs;
    assert_eq!(r.to_bits(), e.to_bits());
    assert_eq!(r, K * costs[0]);
    assert!(r < d);
    assert_eq!(trace.walk[1].margin, 0.0);
    assert_eq!(trace.path, [(0, 0), (1, 1), (2, 1)]);
    assert_eq!(exact_walk(3, 3, &local, false), [(0, 0), (1, 1), (1, 2)]);
    // Below the absorption threshold both readings agree.
    let small = [1, 0, 1, 1 << 20];
    let trace = from_costs(3, 3, &small.map(|v| v as f64)).unwrap();
    assert_eq!(trace.path, exact_walk(3, 3, &small, false));
    assert_eq!(trace.path, [(0, 0), (1, 1), (1, 2)]);
}

const NAN: usize = 0;

#[test]
fn ieee_selector_matches_ranks_except_where_nan_occupies_the_diagonal() {
    let one = 1.0_f32;
    let values = [
        f32::NAN,
        -0.0,
        0.0,
        f32::from_bits(1),
        one,
        one.next_up(),
        f32::INFINITY,
    ];
    // Ranks under the real order with infinity on top. Both zeros share a rank.
    let rank = [None, Some(0), Some(0), Some(1), Some(2), Some(3), Some(4)];
    // The IEEE total order separates the zeros.
    let total = [6, 0, 1, 2, 3, 4, 5];
    let (mut nan_diagonal, mut zero_splits) = (0, 0);
    for t in 0..343 {
        let ix = [t / 49, t / 7 % 7, t % 7];
        let [d, r, e] = ix.map(|k| values[k]);
        let (u, v) = step(1, 1, 2, 2, r < d, e < r, e < d);
        let chosen = [(2, 2), (2, 1), (1, 2)].iter().position(|&p| p == (u, v)).unwrap();
        let numbers: Vec<usize> = (0..3).filter(|&k| ix[k] != NAN).collect();
        let expected = if ix[0] == NAN {
            // Every comparison with NaN is false, so no axial candidate can win.
            if !numbers.is_empty() {
                nan_diagonal += 1;
            }
            0
        } else {
            // A NaN axial candidate drops out. The rest follow the rule over ranks.
            let key = |k: usize| (rank[ix[k]].unwrap(), k);
            numbers.iter().copied().min_by_key(|&k| key(k)).unwrap()
        };
        assert_eq!(chosen, expected, "{:?}", [d, r, e]);
        if numbers.len() == 3 && chosen != preferred(ix.map(|k| total[k]), |x: i32, y| x.cmp(&y)) {
            zero_splits += 1;
        }
    }
    // A NaN diagonal with any (r, e) except (NaN, NaN): 7² − 1 = 48 triples.
    // The 15 zero splits are counted over the table above, never the product code.
    assert_eq!(nan_diagonal, 48);
    assert_eq!(zero_splits, 15);
}

#[test]
fn nan_cannot_reach_the_model_walk_and_signed_zero_is_erased() {
    // A binary32 difference of finite frames can overflow, then the cost is rejected.
    let a = [vec![0.0], vec![f32::MAX]];
    let b = [vec![0.0], vec![-f32::MAX]];
    assert_eq!(align(&a, &b).unwrap_err(), "outside the nonnegative probe cost domain");
    // The negative smallest normal and the negative smallest subnormal.
    let negative = [-f64::MIN_POSITIVE, -f64::from_bits(1)];
    for cost in [f64::NAN, -f64::NAN, f64::INFINITY, -f64::INFINITY, negative[0], negative[1]] {
        assert!(from_costs(2, 2, &[cost]).is_err(), "{cost}");
        assert!(from_costs(3, 3, &[0.0, cost, 0.0, 0.0]).is_err(), "{cost}");
    }
    let trace = from_costs(2, 2, &[-0.0]).unwrap();
    assert_eq!(trace.prefix[1][1].to_bits(), 0);
    let subnormal = from_costs(2, 2, &[f64::from_bits(1)]).unwrap();
    assert_eq!(subnormal.path, [(0, 0), (1, 1)]);
}
