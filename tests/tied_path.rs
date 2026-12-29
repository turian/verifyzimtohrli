//! Equal alignment costs must stay equal, because one low bit can change the path.
//!
//! Google's alignment raises each squared frame distance to a power. Equal distances
//! must give bit-identical costs wherever they sit in the grid. torchzimtohrli 0.9.0 to
//! 0.9.5 broke this on CPU: PyTorch's in-place `pow_` rounds the last elements of a
//! contiguous buffer differently from the rest. The fixture holds Google's own frames, path
//! and score, and says how we built Google. See `docs/reference-bugs.md`.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use verifyzimtohrli::alignment::{Alignment, Position, from_costs, nsim};
use verifyzimtohrli::hex::to_hex;

#[path = "../verification/tied_pairs.rs"]
mod tied_pairs;
use tied_pairs::TIED_PAIRS;

const POWER: f32 = 0.32264042946823823;
// We sum windows directly where Google subtracts prefixes. The wrong paths move the
// score by more than 1e-3.
const SCORE_TOLERANCE: f32 = 1e-6;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
    sum_order: SumOrder,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    waveform_sha256: [String; 2],
    #[serde(flatten)]
    grid: Grid,
    google_path: String,
    google_distance_bits: String,
    nudge: Nudge,
}

/// One bit of one cost, and what the affected releases returned.
#[derive(Deserialize)]
struct Nudge {
    cell: Position,
    ulps: i64,
    path: String,
    release_distance_bits: String,
}

#[derive(Deserialize)]
struct SumOrder {
    #[serde(flatten)]
    grid: Grid,
    google_path: String,
    torch_path: String,
}

#[derive(Deserialize)]
struct Grid {
    palette: Vec<String>,
    reference: Vec<usize>,
    estimate: Vec<usize>,
}

/// The paths that one CUDA L4 took on supplied frames, at torchzimtohrli's `main`
/// before the fix and with the fix. The fixture records the observer and builds.
#[derive(Deserialize)]
struct Cuda {
    cases: Vec<CudaCase>,
    sum_order: CudaSumOrder,
}

#[derive(Deserialize)]
struct CudaCase {
    name: String,
    #[serde(flatten)]
    grid: Grid,
    google_path: String,
    main: Routes,
    fix: Routes,
}

#[derive(Deserialize)]
struct CudaSumOrder {
    fix: Routes,
}

#[derive(Deserialize)]
struct Routes {
    fused: String,
    rolling: String,
}

impl Routes {
    fn check(&self, google: &str) -> Result<(), String> {
        for (route, path) in [("fused", &self.fused), ("rolling", &self.rolling)] {
            if path != google {
                return Err(format!("{route}: expected {google}, got {path}"));
            }
        }
        Ok(())
    }
}

fn cuda_fixture() -> Cuda {
    serde_json::from_str(include_str!("../fixtures/alignment/cuda-paths.json")).unwrap()
}

fn fixture() -> Fixture {
    serde_json::from_str(include_str!("../fixtures/alignment/tied-paths.json")).unwrap()
}

fn score(bits: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(bits, 16).unwrap())
}

impl Grid {
    /// Reference frames, then estimate frames.
    fn frames(&self) -> [Vec<Vec<f32>>; 2] {
        [&self.reference, &self.estimate].map(|side| {
            side.iter()
                .map(|&index| {
                    let hex = &self.palette[index];
                    assert_eq!(hex.len(), 128 * 8);
                    (0..128).map(|k| score(&hex[8 * k..8 * k + 8])).collect()
                })
                .collect()
        })
    }

    /// Local costs of the interior cells, row by row.
    fn costs(&self, sum: fn(&[f32], &[f32]) -> f64) -> Vec<f64> {
        let [a, b] = self.frames();
        let mut costs = Vec::new();
        for x in &a[1..] {
            for y in &b[1..] {
                costs.push(sum(x, y).powf(f64::from(POWER)));
            }
        }
        costs
    }

    fn walk(&self, costs: &[f64]) -> Alignment {
        from_costs(self.reference.len(), self.estimate.len(), costs).unwrap()
    }
}

/// Sum the squared binary32 differences in the order of Google's SSE2 build.
fn google_sum(x: &[f32], y: &[f32]) -> f64 {
    let mut lanes = [0.0_f64; 4];
    for (k, (&x, &y)) in x.iter().zip(y).enumerate() {
        let diff = f64::from(x - y);
        lanes[k % 4] += diff * diff;
    }
    (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
}

fn left_to_right_sum(x: &[f32], y: &[f32]) -> f64 {
    let mut total = 0.0;
    for (&x, &y) in x.iter().zip(y) {
        let diff = f64::from(x - y);
        total += diff * diff;
    }
    total
}

/// D advances both sides, A the reference alone, B the estimate alone.
fn letters(path: &[Position]) -> String {
    path.windows(2)
        .map(|pair| match (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1) {
            (1, 1) => 'D',
            (1, 0) => 'A',
            (0, 1) => 'B',
            step => panic!("illegal step {step:?}"),
        })
        .collect()
}

fn check_path(alignment: &Alignment, expected: &str) -> Result<(), String> {
    let path = letters(&alignment.path);
    if path == expected {
        Ok(())
    } else {
        Err(format!("expected {expected}, got {path}"))
    }
}

#[test]
fn equal_costs_follow_googles_path_and_score() {
    let fixture = fixture();
    assert_eq!(fixture.cases.len(), TIED_PAIRS.len());
    for (case, pair) in fixture.cases.iter().zip(&TIED_PAIRS) {
        assert_eq!(case.name, pair.name);
        // The installed-wheel check scores these waveforms.
        for (wave, expected) in pair.waves().iter().zip(&case.waveform_sha256) {
            let bytes: Vec<u8> = wave.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(&to_hex(Sha256::digest(bytes)), expected, "{}", case.name);
        }
        let google = score(&case.google_distance_bits);
        assert_eq!(f64::from(google), pair.google);
        assert_eq!(f64::from(score(&case.nudge.release_distance_bits)), pair.wrong);

        let alignment = case.grid.walk(&case.grid.costs(google_sum));
        check_path(&alignment, &case.google_path).unwrap();
        // Without an exact tie, one bit could not matter.
        assert!(alignment.walk.iter().any(|step| step.margin == 0.0), "{}", case.name);

        // Our similarity probe caps the grid at 4096 values, which the 24-frame path exceeds.
        let [a, b] = case.grid.frames();
        if alignment.path.len() * 128 <= 4096 {
            let distance = nsim(&a, &b, &alignment.path).unwrap().distance;
            assert!((distance - google).abs() < SCORE_TOLERANCE, "{}: {distance}", case.name);
        } else {
            assert_eq!(case.name, "tied_alone_avx512");
        }
    }
}

// The planted mistake: one of several equal costs moves by its last bit because of
// where it sits. The path must change to the one the affected releases scored.
#[test]
fn one_low_bit_in_one_equal_cost_is_rejected() {
    for case in fixture().cases {
        let Nudge { cell: (i, j), ulps, path, release_distance_bits: release } = &case.nudge;
        let mut costs = case.grid.costs(google_sum);
        let index = (i - 1) * (case.grid.estimate.len() - 1) + (j - 1);
        let correct = costs[index];
        assert!(costs.iter().filter(|&&cost| cost == correct).count() > 1, "{}", case.name);
        costs[index] = f64::from_bits(correct.to_bits().checked_add_signed(*ulps).unwrap());

        let alignment = case.grid.walk(&costs);
        assert!(check_path(&alignment, &case.google_path).is_err(), "{}", case.name);
        check_path(&alignment, path).unwrap();
        if alignment.path.len() * 128 <= 4096 {
            let [a, b] = case.grid.frames();
            let distance = nsim(&a, &b, &alignment.path).unwrap().distance;
            let google = score(&case.google_distance_bits);
            assert!((distance - score(release)).abs() < SCORE_TOLERANCE, "{}", case.name);
            assert!((distance - google).abs() > 1e-3, "{}", case.name);
        }

        // Restoring the bit restores the path.
        costs[index] = correct;
        check_path(&case.grid.walk(&costs), &case.google_path).unwrap();
    }
}

// Google's order of the 128 additions can decide a tie, so it is part of the specification.
// PyTorch's own sum took another path on 70 of 516,572 synthetic grids. On this one, adding
// left to right takes PyTorch's path.
#[test]
fn another_order_of_additions_is_rejected() {
    let case = fixture().sum_order;
    let google = case.grid.walk(&case.grid.costs(google_sum));
    check_path(&google, &case.google_path).unwrap();

    let left_to_right = case.grid.walk(&case.grid.costs(left_to_right_sum));
    check_path(&left_to_right, &case.torch_path).unwrap();
    assert!(check_path(&left_to_right, &case.google_path).is_err());
}

// CUDA added the squares with PyTorch's sum, so both of its routes left Google's path on the
// five-frame grid. With Google's order of additions they take it, there and on the 37 frames.
#[test]
fn both_cuda_routes_must_take_googles_path() {
    let cuda = cuda_fixture();
    let [five, repeated] = cuda.cases.as_slice() else {
        panic!("expected two five-frame grids");
    };
    assert_eq!([&five.name, &repeated.name], ["five_frames", "five_frames_repeated"]);
    for case in [five, repeated] {
        let google = case.grid.walk(&case.grid.costs(google_sum));
        check_path(&google, &case.google_path).unwrap();
    }
    five.fix.check(&five.google_path).unwrap();
    cuda.sum_order
        .fix
        .check(&fixture().sum_order.google_path)
        .unwrap();
    // The planted mistake is the shipped one: the recorded paths before the fix.
    assert!(five.main.check(&five.google_path).is_err());
    // Still open: CUDA's `pow` differs in the last bit, so on this grid even the
    // fixed routes leave Google's path.
    assert!(repeated.fix.check(&repeated.google_path).is_err());
}
