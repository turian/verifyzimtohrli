use verifyzimtohrli::alignment::{Alignment, Position, align, from_costs, nsim, valid_path};

const DIAGONAL: [Position; 3] = [(0, 0), (1, 1), (2, 2)];
const AXIAL_A: [Position; 3] = [(0, 0), (1, 1), (2, 1)];
const AXIAL_B: [Position; 3] = [(0, 0), (1, 1), (1, 2)];

#[test]
fn empty_axes_and_one_silent_frame() {
    let one = [vec![0.0]];
    let origin = [(0, 0)];
    for (r, c) in [(0, 0), (0, 1), (1, 0)] {
        let (a, b) = (&one[..r], &one[..c]);
        assert!(from_costs(r, c, &[]).is_err());
        assert!(align(a, b).is_err());
        assert!(!valid_path(r, c, &origin));
        assert!(nsim(a, b, &origin).unwrap_err().starts_with("empty axis"));
    }

    let no_bands = [vec![]];
    assert!(align(&no_bands, &no_bands).is_err());
    assert!(nsim(&no_bands, &no_bands, &origin).is_err());

    let trace = align(&one, &one).unwrap();
    assert_eq!(trace.path, origin);
    assert!(nsim(&one, &one, &[]).is_err());
    assert_eq!(nsim(&one, &one, &trace.path).unwrap().distance, 0.0);
}

#[test]
fn guards_borders_and_terminal_rule() {
    assert!(from_costs(usize::MAX, 3, &[]).is_err());
    assert!(from_costs(1, 4096, &[]).is_ok());
    assert_eq!(
        from_costs(1, 4097, &[]).unwrap_err(),
        "probe exceeds 4096 cells"
    );
    for cost in [-1.0, f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(from_costs(2, 2, &[cost]).is_err());
    }
    assert!(from_costs(2, 2, &[]).is_err());
    assert!(align(&[vec![1.0]], &[vec![0.0, 1.0]]).is_err());
    assert!(align(&[vec![f32::NAN]], &[vec![0.0]]).is_err());
    for (r, c) in [(1, 1), (1, 5), (5, 1)] {
        let trace = from_costs(r, c, &[]).unwrap();
        assert!(trace.walk.is_empty());
        assert_eq!(trace.path, [(0, 0)]);
    }
    let trace = from_costs(2, 3, &[0.0, 1.0]).unwrap();
    assert_eq!(trace.prefix[0], [0.0, f64::MAX, f64::MAX]);
    assert_eq!(trace.prefix[1], [f64::MAX, 0.0, 1.0]);
    assert_eq!(trace.path, [(0, 0), (1, 1)]);
    assert!(!valid_path(1, 2, &[(0, 0), (0, 1)])); // forced trailing edge
    assert!(!valid_path(2, 1, &[(0, 0), (1, 0)]));
    assert!(!valid_path(2, 3, &[(0, 0), (1, 1), (1, 2)]));
    assert!(!valid_path(3, 2, &[(0, 0), (1, 1), (2, 1)]));
    assert!(!valid_path(3, 3, &[(0, 0), (1, 1), (1, 1), (1, 2)]));
    assert!(!valid_path(3, 3, &[(0, 0), (2, 1)]));
    assert!(!valid_path(3, 3, &[(0, 0), (1, 1)]));
}

// This alternative follows weighted predecessor choices from the bottom right.
// Both axes must have length >= 2 for that corner to be reachable.
fn reverse(trace: &Alignment) -> Vec<Position> {
    let cols = trace.prefix[0].len();
    let (mut i, mut j) = (trace.prefix.len() - 1, cols - 1);
    let mut path = vec![(i, j)];
    while (i, j) != (0, 0) {
        let [both, a, b] = trace.cells[(i - 1) * (cols - 1) + j - 1].incoming;
        if both <= a && both <= b {
            i -= 1;
            j -= 1;
        } else if a <= b {
            i -= 1;
        } else {
            j -= 1;
        }
        path.push((i, j));
    }
    path.reverse();
    path
}

#[test]
fn enumerate_binary_interiors_and_check_every_step() {
    let mut count = 0;
    let mut first_square_reversal = None;
    let mut first_finite_tie = None;
    for rows in 1..=4 {
        for cols in 1..=4 {
            let n = (rows - 1) * (cols - 1);
            for bits in 0..(1_usize << n) {
                let interior: Vec<_> = (0..n).map(|bit| ((bits >> bit) & 1) as f64).collect();
                let trace = from_costs(rows, cols, &interior).unwrap();
                assert!(valid_path(rows, cols, &trace.path));
                assert_eq!(trace.walk.len() + 1, trace.path.len());
                for (i, decision) in trace.walk.iter().enumerate() {
                    let (a, b) = trace.path[i];
                    let [d, x, y] = decision.costs;
                    let expected = if d <= x && d <= y {
                        (a + 1, b + 1)
                    } else if x <= y {
                        (a + 1, b)
                    } else {
                        (a, b + 1)
                    };
                    assert_eq!(trace.path[i + 1], expected);
                    if decision.margin == 0.0 {
                        first_finite_tie.get_or_insert((rows, cols, bits));
                    }
                }
                if rows == cols && rows >= 2 && reverse(&trace) != trace.path {
                    first_square_reversal.get_or_insert((rows, cols, bits));
                }
                count += 1;
            }
        }
    }
    assert_eq!(count, 689);
    assert_eq!(first_finite_tie, Some((3, 3, 0)));
    assert_eq!(first_square_reversal, Some((3, 3, 8)));
}

#[test]
fn axial_tie_advances_the_first_argument_in_both_orders() {
    let a = [vec![0.0], vec![1.0], vec![0.0]];
    let b = [vec![0.0], vec![0.0], vec![1.0]];
    let d = 0.90394786214451761;
    for (first, second) in [(&a, &b), (&b, &a)] {
        let tie = align(first, second).unwrap();
        assert_eq!(tie.path, AXIAL_A);
        assert_eq!(tie.walk[1].at, (1, 1));
        assert_eq!(tie.walk[1].costs, [2.0 * d, d, d]);
        assert_eq!(tie.walk[1].margin, 0.0);
        // Preferring the second axis would pass the structural predicate.
        assert!(valid_path(3, 3, &AXIAL_B));
        let mismatch = tie.path.iter().zip(AXIAL_B).position(|(&p, q)| p != q);
        assert_eq!(mismatch, Some(2));
    }
}

#[test]
fn swapping_arguments_changes_distance_on_an_axial_tie() {
    // align takes scaled features. Equal peaks skip Google's pair scaling.
    let a = [vec![0.0], vec![24.0], vec![0.0]];
    let b = [vec![0.0], vec![0.0], vec![24.0]];
    let [(pairs_ab, ab), (pairs_ba, ba)] = [(&a, &b), (&b, &a)].map(|(first, second)| {
        // Only the diagonal mismatches. After the forced first step the
        // successor costs are [2s, s, s] for discounted mismatch cost s > 0.
        let trace = align(first, second).unwrap();
        assert_eq!(trace.path, AXIAL_A);
        let score = nsim(first, second, &trace.path).unwrap();
        assert_eq!(score.window, [3, 1]);
        let pairs = score.cells.iter().map(|cell| cell.sample).collect::<Vec<_>>();
        (pairs, score.distance)
    });
    assert_eq!(pairs_ab, [[0.0, 0.0], [24.0, 0.0], [0.0, 0.0]]);
    assert_eq!(pairs_ba, [[0.0, 0.0], [0.0, 24.0], [24.0, 24.0]]);

    // Dividing every prefix by three gives means (8,0) twice for AB,
    // and (0,8), (8,16) for BA. Structure is one until both sides vary.
    // BA's last two residual pairs (0,16), (16,8) give a final ratio
    // (128 + 3*C3)/(sqrt(256*320) + 3*C3) < 0.46, below the floor.
    let c1 = 26.426389124321354_f64;
    let power = 1.0500187278772866;
    let single = (c1 / (8.0 + c1)).powf(power);
    let both = ((2.0 * 128_f64.sqrt() + c1) / (24.0 + c1)).powf(power);
    let floor = 0.6325126087671703_f64.powf(0.25808223975919764);
    let expected_ab = 1.0 - (1.0 + 2.0 * single) / 3.0;
    let expected_ba = 1.0 - (1.0 + single + both * floor) / 3.0;
    // Allow binary32 rounding of the terms and mean against the closed forms.
    let tolerance = 2.0 * f64::from(f32::EPSILON);
    assert!((f64::from(ab) - expected_ab).abs() < tolerance, "AB {ab} vs {expected_ab}");
    assert!((f64::from(ba) - expected_ba).abs() < tolerance, "BA {ba} vs {expected_ba}");
    assert!(ab > ba);
}

#[test]
fn discount_and_power_are_distinguishable() {
    // A unit diagonal multiplier would have selected A-only at 0.95.
    let grid = from_costs(3, 3, &[0.0, 0.95, 0.95, 1.0]).unwrap();
    assert_eq!(grid.path, DIAGONAL);
    assert_eq!(grid.prefix[2][2], 0.90394786214451761);
    let probe = align(&[vec![0.0], vec![2.0]], &[vec![0.0], vec![0.0]]).unwrap();
    assert_eq!(probe.cells[0].local, 4.0_f64.powf(f64::from(0.32264042946823823_f32)));
    assert_ne!(probe.cells[0].local, 2.0); // Euclidean norm substitution
}

#[test]
fn fusing_the_diagonal_cost_breaks_a_path_tie() {
    // A 3x3 grid is the smallest with a choice after the forced first move.
    // The product rounds to five ulps above k. Adding k then rounds the
    // halfway sum to even, while a fused operation rounds one step higher.
    let k = 0.90394786214451761_f64;
    let eps = f64::EPSILON;
    let local = 1.0 + 3.0 * eps;
    let trace = from_costs(3, 3, &[1.0, 2.0, k + 2.0 * eps, local]).unwrap();
    let tied = 2.0 * k + 2.0 * eps;
    assert_eq!(trace.walk[1].costs, [tied, tied, k + 2.0]);
    assert_eq!(trace.path, DIAGONAL);

    // With the fused diagonal, A alone is strictly cheapest.
    assert_eq!(k.mul_add(local, k), tied.next_up());
}

#[test]
fn same_final_scalar_can_hide_an_altered_route() {
    let zeros = vec![vec![0.0]; 3];
    let baseline = align(&zeros, &zeros).unwrap();
    assert_eq!(baseline.path, DIAGONAL);
    assert_eq!(baseline.walk[1].costs, [0.0; 3]);
    let mutated = AXIAL_A;
    assert!(valid_path(3, 3, &mutated));
    assert_ne!(mutated, DIAGONAL);
    for route in [&baseline.path[..], &mutated[..]] {
        assert_eq!(nsim(&zeros, &zeros, route).unwrap().distance, 0.0);
    }
    assert_eq!(align(&zeros, &zeros).unwrap().path, DIAGONAL);
}

#[test]
fn reverse_route_alone_changes_similarity() {
    let a = [vec![0.0], vec![0.0], vec![8.0]];
    let b = vec![vec![0.0]; 3];
    let trace = align(&a, &b).unwrap();
    assert_eq!(trace.path, AXIAL_B);
    assert_eq!(reverse(&trace), DIAGONAL);
    assert_eq!(nsim(&a, &b, &trace.path).unwrap().distance, 0.0);
    let alt = nsim(&a, &b, &DIAGONAL).unwrap();
    assert_eq!(alt.window, [3, 1]);
    assert_eq!(alt.cells[2].mean, [8.0 / 3.0, 0.0]);
    assert!(alt.distance > 0.0);
    assert_eq!(align(&a, &b).unwrap().path, AXIAL_B);
}

#[test]
fn fixed_divisor_causal_windows_and_pointwise_centering() {
    let a = vec![vec![4.0, 0.0], vec![0.0, 0.0]];
    let b = vec![vec![0.0; 2]; 2];
    let route = [(0, 0), (1, 1)];
    let trace = nsim(&a, &b, &route).unwrap();
    assert_eq!(trace.window, [2, 2]);
    assert_eq!(trace.cells[0].mean[0], 1.0); // truncated-count division gives 4
    assert_eq!(trace.cells[0].variance[0], 2.25);
    assert_eq!(trace.cells[3].variance[0], 3.0);
    let falling = vec![vec![4.0], vec![2.0]];
    let trace = nsim(&falling, &falling, &route).unwrap();
    // Pointwise residuals are 2 and -1. Centering both on 3 would give 1 and -1.
    assert_eq!(trace.cells[1].variance[0], 2.5);
    assert_eq!(trace.cells[1].covariance, 2.5);
    let mut impulse = vec![vec![0.0; 6]; 9];
    impulse[0][0] = 40.0;
    let long: Vec<_> = (0..9).map(|i| (i, i)).collect();
    let trace = nsim(&impulse, &impulse, &long).unwrap();
    assert_eq!(trace.window, [8, 5]);
    assert_eq!(trace.cells[7 * 6 + 4].mean[0], 1.0);
    assert_eq!(trace.cells[5].mean[0], 0.0);
    assert_eq!(trace.cells[8 * 6].mean[0], 0.0);
    assert!(nsim(&a, &b, &[(0, 2)]).is_err());
}

#[test]
fn witness_cli_replays_the_frozen_file() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_witness"))
        .output().unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["authority"], "predicted");
    assert_eq!(report["input_sha256"],
        "25c6647f1c200c2dff951f527a6c404d1f2b457b6542c2c3f571f846ebb741a5");
    assert_eq!(report["alignment"]["path"], serde_json::json!(AXIAL_B));
    assert_eq!(report["reverse_path"], serde_json::json!(DIAGONAL));
}

#[test]
fn nsim_rejects_out_of_domain_unvisited_frames() {
    let clean = [vec![0.0_f32], vec![0.0_f32]];
    let route = [(0, 0)];
    assert_eq!(nsim(&clean, &clean, &route).unwrap().distance, 0.0);
    for bad in [-1.0_f32, -f32::MIN_POSITIVE, 2e15_f32] {
        let dirty = [vec![0.0_f32], vec![bad]];
        assert_eq!(
            nsim(&dirty, &clean, &route).unwrap_err(),
            "outside the nonnegative NSIM probe domain"
        );
        assert_eq!(
            nsim(&clean, &dirty, &route).unwrap_err(),
            "outside the nonnegative NSIM probe domain"
        );
    }
}

#[test]
fn identical_supplied_spectrogram_can_yield_nonzero_nsim_self_distance() {
    // Companion witness for verifyzimtohrli#417 (full operand chain and planted-mistake
    // controls live in tests/nsim_sqrt.rs): fl(sqrt(var) * sqrt(var)) = 0x4280154b exceeds
    // var = 0x4280154a by +1 ULP, yielding distance = 2^-24 = 0x33800000 > 0 on identical
    // supplied spectrograms.
    let x = 11589.0_f32 / 512.0_f32;
    let a = [vec![x], vec![x]];
    let trace = align(&a, &a).unwrap();
    assert_eq!(trace.path, [(0, 0), (1, 1)]);
    let score = nsim(&a, &a, &trace.path).unwrap();
    assert_eq!(score.similarity.to_bits(), 0x3f7f_ffff);
    assert_eq!(score.distance.to_bits(), 0x3380_0000);
    assert!(score.distance > 0.0);
}

#[test]
fn a_long_path_keeps_its_bounds_and_coordinates() {
    // Three frames leave the walk one row change, so it can run along the long
    // axis. Zeros in interior row 1 and ones in row 2 keep it on row 1.
    let cols = 1365;
    let mut interior = vec![0.0; cols - 1];
    interior.resize(2 * (cols - 1), 1.0);
    let path = from_costs(3, cols, &interior).unwrap().path;
    let expected: Vec<_> = std::iter::once((0, 0))
        .chain((1..cols).map(|j| (1, j)))
        .collect();
    assert_eq!(path, expected);
}
