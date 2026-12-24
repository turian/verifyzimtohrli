//! Exercise the floating-point caller and the integer step selected for extraction.
use std::collections::BTreeSet;
use verifyzimtohrli::alignment::{Alignment, from_costs};
use verifyzimtohrli::alignment_step::{order_key, step, walk};

const K: f64 = 0.90394786214451761;

// With zero cost at (1,1), the two axial successors cost K*r and K*e.
// At (2,2) the incoming diagonal K*d never exceeds either full-cost route.
fn ranked_grid([d, r, e]: [u32; 3]) -> Alignment {
    from_costs(
        3,
        3,
        &[0., K * f64::from(e), K * f64::from(r), f64::from(d)],
    )
    .unwrap()
}

#[test]
fn every_weak_order_reaches_the_production_selector() {
    let mut orders = BTreeSet::new();
    for n in 0_u32..27 {
        let ranks @ [d, r, e] = [n / 9, (n / 3) % 3, n % 3];
        orders.insert([d.cmp(&r), d.cmp(&e), r.cmp(&e)]);
        let trace = ranked_grid(ranks);
        assert_eq!(trace.walk.len(), 2);
        assert_eq!(trace.walk[0].costs, [0., f64::MAX, f64::MAX]);
        let decision = &trace.walk[1];
        assert_eq!(decision.at, (1, 1));
        assert!(decision.costs.iter().all(|&x| x < f64::MAX));
        assert_eq!(decision.costs, ranks.map(|x| K * f64::from(x)), "{ranks:?}");

        // Explicit integer priority makes the oracle independent of sort stability
        // and of the three comparisons used to call step.
        let mut keys = [(d, 0usize), (r, 1), (e, 2)];
        keys.sort_unstable();
        let [(best, priority), (runner_up, _), _] = keys;
        let expected = [(2, 2), (2, 1), (1, 2)][priority];
        assert_eq!(decision.selected, expected, "{ranks:?}");
        assert_eq!(
            decision.margin,
            K * f64::from(runner_up - best),
            "{ranks:?}"
        );
        assert_eq!(trace.path, [(0, 0), (1, 1), expected], "{ranks:?}");
    }
    assert_eq!(orders.len(), 13);
}

#[test]
fn one_binary64_step_can_break_an_axial_tie() {
    let small = K.next_down();
    let large = K.next_up();
    for (r, e, expected, margin) in [
        (K, K, (2, 2), 0.),
        (small, small, (2, 1), 0.),
        (small, K, (2, 1), K - small),
        (K, small, (1, 2), K - small),
        (large, large, (2, 2), large - K),
    ] {
        let trace = from_costs(3, 3, &[0., e, r, 1.]).unwrap();
        let decision = &trace.walk[1];
        assert_eq!(decision.costs, [K, r, e]);
        assert_eq!(decision.selected, expected);
        assert_eq!(decision.margin, margin);
    }
}

#[test]
fn narrowing_one_increment_changes_a_move_before_the_paths_rejoin() {
    // At (2,1), K + half rounds to K by ties-to-even. K + increment
    // rounds up, but narrowing the local cost to binary32 loses that bit.
    let half = (K.next_up() - K) / 2.;
    let increment = half.next_up();
    let narrowed = f64::from(increment as f32);
    assert_eq!(K.to_bits() & 1, 0);
    assert_eq!(narrowed, half);
    let run = |x| from_costs(4, 4, &[1., 0., 4., x, 2., 4., 4., 4., 0.]).unwrap();
    let original = run(increment);
    let altered = run(narrowed);
    let restored = run(increment);

    // The center costs 3K. The two detours both return there and
    // terminate with the same length, last cell and final comparison.
    let center = 3. * K;
    let outer = 5. * K;
    let via_estimate = [outer, center, K + 4.];
    let via_reference = [outer, K + 4., center];
    for (trace, r, pivot, next) in [
        (&original, K.next_up(), (1, 2), via_estimate),
        (&altered, K, (2, 1), via_reference),
        (&restored, K.next_up(), (1, 2), via_estimate),
    ] {
        let path = [(0, 0), (1, 1), pivot, (2, 2), (3, 3)];
        let costs = [
            [K, f64::MAX, f64::MAX],
            [center, r, K],
            next,
            [center, outer, outer],
        ];
        let margins = [f64::MAX, r - K, outer - center, outer - center];
        assert_eq!(trace.path, path);
        assert_eq!(trace.walk.len(), costs.len());
        for (n, decision) in trace.walk.iter().enumerate() {
            assert_eq!(decision.at, path[n]);
            assert_eq!(decision.costs, costs[n]);
            assert_eq!(decision.margin, margins[n]);
            assert_eq!(decision.selected, path[n + 1]);
        }
    }
    assert_eq!(restored.prefix, original.prefix);
}

#[test]
fn each_non_strict_comparison_changes_a_distinct_pairwise_tie() {
    let select = |[rd, er, ed]: [bool; 3]| step(1, 1, 2, 2, rd, er, ed);
    for (ranks, bit, expected, altered) in [
        ([0, 0, 1], 0usize, (2, 2), (2, 1)),
        ([1, 0, 0], 1, (2, 1), (1, 2)),
        ([0, 1, 0], 2, (2, 2), (1, 2)),
    ] {
        let trace = ranked_grid(ranks);
        let [d, r, e] = trace.walk[1].costs;
        let strict = [r < d, e < r, e < d];
        let mut changed = strict;
        changed[bit] = [r <= d, e <= r, e <= d][bit];
        assert_eq!(select(strict), expected);
        assert_eq!(
            select(changed),
            altered,
            "comparison {bit}, ranks {ranks:?}"
        );
        assert_eq!(select(strict), expected);
    }
}

#[test]
fn stop_at_either_last_index_and_advance_safely_to_u32_max() {
    let m = u32::MAX;
    for bits in 0..8 {
        let (rd, er, ed) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
        for (i, j, a, b) in [
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (m, 7, m, 9),
            (7, m, 9, m),
            (m, m, m, m),
        ] {
            assert_eq!(step(i, j, a, b, rd, er, ed), (i, j));
        }
    }
    assert_eq!(step(m - 1, m - 1, m, m, false, false, false), (m, m));
    assert_eq!(step(m - 1, m - 1, m, m, true, false, true), (m, m - 1));
    assert_eq!(step(m - 1, m - 1, m, m, false, true, true), (m - 1, m));
}

#[test]
fn keys_order_costs_exactly_as_their_values() {
    let mut costs = vec![0.0, f64::MAX];
    // Every power of two, subnormal ones first.
    let subnormal = (0..52).map(|shift| f64::from_bits(1 << shift));
    let normal = (1..=2046).map(|exponent: u64| f64::from_bits(exponent << 52));
    for power in subnormal.chain(normal) {
        costs.extend([power.next_down(), power, power.next_up()]);
    }
    for x in [K, 1e100, 3.0 * K, 0.1 + 0.2, 0.3] {
        costs.extend([x.next_down(), x, x.next_up()]);
    }
    costs.sort_by(f64::total_cmp);
    costs.dedup();
    assert!(costs.len() > 6000);
    // Adjacent pairs settle every pair, because both orders are transitive.
    for pair in costs.windows(2) {
        assert!(pair[0] < pair[1] && order_key(pair[0]) < order_key(pair[1]));
    }
}

#[test]
fn keys_refuse_what_their_order_would_get_wrong() {
    for bad in [
        -0.0,
        -1.0,
        f64::NAN,
        -f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(
            std::panic::catch_unwind(|| order_key(bad)).is_err(),
            "{bad:?}"
        );
    }
    // Without the refusal, negative zero would sort above every positive cost.
    assert!(-0.0_f64 == 0.0 && (-0.0_f64).to_bits() > f64::MAX.to_bits());
}

#[test]
fn walk_reads_the_three_successors_and_leaves_the_tail_unmatched() {
    let grid = |rows: &[&[u64]]| -> Vec<Vec<u64>> { rows.iter().map(|r| r.to_vec()).collect() };
    let max = u64::MAX;
    // From (1, 1) the reference-only move is cheapest. It reaches the last row at column 1.
    let axial = grid(&[&[0, max, max], &[max, 5, 7], &[max, 6, 8]]);
    assert_eq!(walk(&axial, 2, 2), [(0, 0), (1, 1), (2, 1)]);
    // The shortest walk that moves also has the smallest length limit.
    assert_eq!(walk(&grid(&[&[0; 2], &[0; 2]]), 1, 1), [(0, 0), (1, 1)]);
    let long = grid(&[&[0; 5], &[0; 5]]);
    assert_eq!(walk(&long, 1, 4), [(0, 0), (1, 1)]);
    for (a, b) in [(0, 0), (0, 3), (3, 0)] {
        let flat = vec![vec![0; b as usize + 1]; a as usize + 1];
        assert_eq!(walk(&flat, a, b), [(0, 0)]);
    }
}
