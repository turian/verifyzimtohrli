//! Compare the paths an installed wheel returns with the walk that Lean checks.
//!
//! The wheel supplies every observed path. We compute the expected paths here with
//! `alignment::align`, whose loop is `alignment_step::walk`. Then we plant four wrong
//! walks in the installed package, require each to fail, and restore it.
//!
//! With `one-cell` we also plant the cost code from before
//! <https://github.com/turian/torchzimtohrli/issues/468>. The first and last diagonals
//! of one pair hold one cell, which PyTorch treats as contiguous whatever its stride.
//! PyTorch 2.16.0 then rounds it with another routine. 2.14.1 does not, so this mode
//! needs 2.16.0, or the planted mistake escapes and the run fails.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::path::Path;
use verifyzimtohrli::alignment::{Alignment, Position, align};
use verifyzimtohrli::gradient::seeded_direction;
use verifyzimtohrli::json::parse_record;

#[path = "../../verification/wheel_edit.rs"]
mod wheel_edit;
#[path = "../../verification/wheel_replay.rs"]
mod wheel_replay;
use wheel_replay::{Replay, version};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Matrix = Vec<Vec<f32>>;

const OBSERVER_PIN: &str = "cfc0658fa6b117fd829450fa291c6148377b11d50be0e45c6aa35578b207dbc8";
/// Published CPU releases that round equal alignment costs differently by position.
/// See "Equal alignment costs" in docs/reference-bugs.md. Never add a later release.
const UNEVEN_WHEELS: [&str; 1] =
    ["1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645"];
/// With real costs, we accept a predicted move only if it is an exact tie or beats rounding
/// by far. Costs of 0 and 1 are exact, so there the wheel must repeat our arithmetic.
const CLEAR_MARGIN: f64 = 1e-9;

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Serialize)]
struct Pair {
    reference: Matrix,
    estimate: Matrix,
}

#[derive(Serialize)]
struct Wave {
    reference: Vec<f32>,
    estimate: Vec<f32>,
}

#[derive(Serialize)]
struct Recipe {
    pairs: Vec<Pair>,
    equal_costs: Vec<(f32, usize, usize)>,
    waves: Vec<Wave>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WaveReport {
    distance: f64,
    reference: Matrix,
    estimate: Matrix,
    path: Vec<Position>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    input_sha256: String,
    cpu_dispatch: String,
    paths: Vec<Vec<Position>>,
    equal_costs: Vec<Vec<Vec<f64>>>,
    waves: Vec<WaveReport>,
}

/// One band whose frames are 0 or 1. Alignment never reads the first frame.
/// Every cost is exactly 0 or 1, so rounding cannot move a tie.
fn binary(frames: usize, bits: u64) -> Matrix {
    (0..frames)
        .map(|t| {
            vec![if t == 0 {
                0.0
            } else {
                ((bits >> (t - 1)) & 1) as f32
            }]
        })
        .collect()
}

fn pairs() -> Vec<Pair> {
    let mut pairs = Vec::new();
    for rows in 1..=4 {
        for cols in 1..=4 {
            for a in 0..1_u64 << (rows - 1) {
                for b in 0..1_u64 << (cols - 1) {
                    pairs.push(Pair {
                        reference: binary(rows, a),
                        estimate: binary(cols, b),
                    });
                }
            }
        }
    }
    // Long tails and unequal lengths, with many ties.
    let words = [
        0x9d2c_5680_efc6_0000_u64,
        0x5bd1_e995_9e37_79b9,
        0,
        u64::MAX,
    ];
    for (rows, cols) in [
        (1, 40),
        (40, 1),
        (2, 40),
        (40, 2),
        (3, 40),
        (40, 3),
        (17, 24),
        (24, 17),
    ] {
        for a in words {
            for b in words {
                pairs.push(Pair {
                    reference: binary(rows, a),
                    estimate: binary(cols, b),
                });
            }
        }
    }
    // Real costs over the model's 128 bands, without ties.
    let noise = |frames: usize, seed| -> Matrix {
        let signs = seeded_direction(frames * 128 * 4, seed);
        signs
            .chunks(4 * 128)
            .map(|frame| {
                frame
                    .chunks(4)
                    .map(|s| 20.0 + s[0] + s[1] / 2.0 + s[2] / 4.0 + s[3] / 8.0)
                    .collect()
            })
            .collect()
    };
    for (rows, cols) in [(12, 9), (9, 12), (20, 20)] {
        pairs.push(Pair {
            reference: noise(rows, 3),
            estimate: noise(cols, 4),
        });
    }
    pairs
}

fn recipe() -> Recipe {
    // PyTorch vectorizes 8 (AVX2) or 16 (AVX-512) costs at once and leaves the rest of a
    // diagonal to another routine. Diagonals of every length to 18 mix both.
    let equal_costs = (0..1000).map(|k| (1.0 + k as f32 / 97.0, 19, 19)).collect();
    let samples = 12 * 564;
    let reference: Vec<f32> = seeded_direction(samples, 5)
        .iter()
        .enumerate()
        .map(|(i, s)| s * (1 + (7 * (i / 564) + 3) % 8) as f32 / 16.0)
        .collect();
    // The estimate lags the reference by two blocks.
    let estimate = seeded_direction(1128, 6)
        .iter()
        .map(|s| s / 64.0)
        .chain(reference[..samples - 1128].iter().copied())
        .collect();
    Recipe {
        pairs: pairs(),
        equal_costs,
        waves: vec![Wave {
            reference,
            estimate,
        }],
    }
}

fn predict(reference: &[Vec<f32>], estimate: &[Vec<f32>]) -> Result<Alignment> {
    let expected = align(reference, estimate)?;
    let exact = reference[0].len() == 1;
    let unclear = |margin: f64| !exact && margin != 0.0 && margin < CLEAR_MARGIN;
    match expected.walk.iter().find(|d| unclear(d.margin)) {
        Some(close) => Err(format!("rounding could decide the move at {:?}", close.at).into()),
        None => Ok(expected),
    }
}

/// Name the first pair whose observed path differs from ours.
fn wrong_path(recipe: &Recipe, paths: &[Vec<Position>]) -> Result<Option<String>> {
    if paths.len() != recipe.pairs.len() {
        return Err("unexpected path inventory".into());
    }
    for (index, (pair, path)) in recipe.pairs.iter().zip(paths).enumerate() {
        let expected = predict(&pair.reference, &pair.estimate)?.path;
        if *path != expected {
            let shape = (pair.reference.len(), pair.estimate.len());
            return Ok(Some(format!(
                "pair {index} {shape:?}: expected {expected:?}, got {path:?}"
            )));
        }
    }
    Ok(None)
}

/// Count repeated distances whose costs are not all bit-identical.
fn uneven(recipe: &Recipe, costs: &[Vec<Vec<f64>>]) -> Result<usize> {
    if costs.len() != recipe.equal_costs.len() {
        return Err("unexpected cost inventory".into());
    }
    let mut count = 0;
    for (&(value, rows, cols), grid) in recipe.equal_costs.iter().zip(costs) {
        let first = grid
            .first()
            .and_then(|row| row.first())
            .ok_or("empty cost grid")?;
        let near = f64::from(value).powf(2.0 * f64::from(0.32264042946823823_f32));
        if grid.len() != rows - 1
            || grid.iter().any(|row| row.len() != cols - 1)
            || grid.iter().flatten().any(|c| (c - near).abs() > 1e-12)
        {
            return Err(format!("wrong costs for the repeated distance {value}").into());
        }
        count += usize::from(
            grid.iter()
                .flatten()
                .any(|c| c.to_bits() != first.to_bits()),
        );
    }
    Ok(count)
}

fn check(recipe: &Recipe, report: &Report, known_uneven: bool) -> Result<()> {
    if let Some(wrong) = wrong_path(recipe, &report.paths)? {
        return Err(wrong.into());
    }
    if report.waves.len() != recipe.waves.len() {
        return Err("unexpected waveform inventory".into());
    }
    for (index, wave) in report.waves.iter().enumerate() {
        let expected = predict(&wave.reference, &wave.estimate)?.path;
        if wave.path != expected || wave.path.len() < 3 || !(0.0..=1.0).contains(&wave.distance) {
            return Err(format!(
                "waveform {index}: expected {expected:?}, got {:?}",
                wave.path
            )
            .into());
        }
    }
    let count = uneven(recipe, &report.equal_costs)?;
    let expected = known_uneven && ["AVX2", "AVX512"].contains(&report.cpu_dispatch.as_str());
    if (count > 0) != expected {
        return Err(
            format!("{count} repeated distances have unequal costs, known={expected}").into(),
        );
    }
    println!(
        "{} supplied paths and {} public calls agree. Unequal costs for {count} of {} repeated \
         distances{}. dispatch={}",
        report.paths.len(),
        report.waves.len(),
        recipe.equal_costs.len(),
        if expected {
            ", a known failure of this release"
        } else {
            ""
        },
        report.cpu_dispatch
    );
    Ok(())
}

const TARGET: &str = "torchzimtohrli/_alignment.py";
const RECORD_CELL: &str = "        paths[lane, lengths - 1] = torch.stack((i, j), dim=1)\n        older, previous = previous, current\n";

/// Each fault changes one decision of the installed walk, never a cost.
const FAULTS: [(&str, &str, &str); 4] = [
    (
        "prefers the estimate on an axial tie",
        "(down <= right)\n        right_only = (right < diagonal) & (right < down)",
        "(down < right)\n        right_only = (right < diagonal) & (right <= down)",
    ),
    (
        "reads the wrong neighbor for the estimate-only move",
        "right = previous[lane, i]",
        "right = previous[lane, next_i]",
    ),
    (
        "stops one column early",
        "active = (i + j == k - 2) & (i < rows - 1) & (j < cols - 1)",
        "active = (i + j == k - 2) & (i < rows - 1) & (j < cols - 2)",
    ),
    (
        "jumps to the far corner after the first edge",
        RECORD_CELL,
        "        paths[lane, lengths - 1] = torch.stack((i, j), dim=1)\n        older, previous = previous, current\n    lengths = lengths + ((i < rows - 1) | (j < cols - 1))\n    paths[lane, lengths - 1] = torch.tensor([rows - 1, cols - 1], device=device)\n",
    ),
];

/// The installed cost code, then the code that left one-cell diagonals contiguous.
const ONE_CELL_FAULT: (&str, &str) = (
    "    total = square.new_zeros((a.numel() + 1, 2))[:, 0]\n    total[:-1] = a.add_(c).add_(b.add_(d)).reshape(-1)\n    return total.pow_(_POWER)[:-1].view_as(a)\n",
    "    total = square.new_empty((*a.shape, 2))[..., 0]\n    total[:] = a.add_(c).add_(b.add_(d))\n    return total.pow_(_POWER)\n",
);

fn observe(replay: &Replay, recipe: &Recipe, pin: &str) -> Result<Report> {
    let raw = serde_json::to_vec(recipe)?;
    let report: Report = parse_record(&replay.observe(&raw, pin)?)?;
    if report.input_sha256 != sha256(&raw) {
        return Err("the observer read different inputs".into());
    }
    Ok(report)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (dir, name, one_cell) = match args.as_slice() {
        [dir, name] => (dir, name, false),
        [dir, name, mode] if mode == "one-cell" => (dir, name, true),
        _ => return Err("usage: walk-paths OBSERVER_DIR WHEEL_NAME [one-cell]".into()),
    };
    let version = version(name).ok_or("unexpected wheel name")?;
    let replay = Replay::new(Path::new(dir), "observe_walk_paths.py", OBSERVER_PIN, name)?;
    let original = replay.wheel()?;
    let pin = sha256(&original);
    let known_uneven = UNEVEN_WHEELS.contains(&pin.as_str());
    println!("wheel={name} wheel_sha256={pin} observer_sha256={OBSERVER_PIN}");
    let full = recipe();
    check(&full, &observe(&replay, &full, &pin)?, known_uneven)?;
    let supplied = Recipe {
        pairs: pairs(),
        equal_costs: vec![],
        waves: vec![],
    };
    let controls = (|| -> Result<()> {
        for (fault, old, new) in FAULTS {
            let wheel = wheel_edit::rewrite(&original, &pin, version, (TARGET, old, new))?;
            replay.install(&wheel)?;
            let report = observe(&replay, &supplied, &sha256(&wheel))?;
            match wrong_path(&supplied, &report.paths)? {
                Some(wrong) => println!("Rejected a walk that {fault}: {wrong}"),
                None => return Err(format!("accepted a walk that {fault}").into()),
            }
        }
        if one_cell {
            let (old, new) = ONE_CELL_FAULT;
            let wheel = wheel_edit::rewrite(&original, &pin, version, (TARGET, old, new))?;
            replay.install(&wheel)?;
            let costs = Recipe {
                pairs: vec![],
                equal_costs: full.equal_costs.clone(),
                waves: vec![],
            };
            let report = observe(&replay, &costs, &sha256(&wheel))?;
            match uneven(&costs, &report.equal_costs)? {
                0 => return Err("accepted contiguous one-cell diagonals".into()),
                count => println!(
                    "Rejected contiguous one-cell diagonals: {count} of {} repeated distances \
                     have unequal costs",
                    costs.equal_costs.len()
                ),
            }
        }
        Ok(())
    })();
    // Always restore, even if a planted walk failed to install or escaped.
    replay.install(&original)?;
    check(&full, &observe(&replay, &full, &pin)?, known_uneven)?;
    println!("Restored the wheel and reproduced its paths");
    controls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs_cover_ties_tails_and_unequal_lengths() {
        let pairs = pairs();
        assert_eq!(pairs.len(), 225 + 128 + 3);
        let routes: Vec<_> = pairs
            .iter()
            .map(|p| predict(&p.reference, &p.estimate).unwrap())
            .collect();
        let tied = |f: fn(&[f64; 3]) -> bool| {
            routes
                .iter()
                .flat_map(|r| &r.walk)
                .filter(|d| f(&d.costs))
                .count()
        };
        assert!(tied(|[d, r, e]| r == e && r < d) > 10);
        assert!(tied(|[d, r, e]| d == r && r == e) > 10);
        // The longest path that stops with 30 or more frames left on one side.
        assert!(pairs.iter().zip(&routes).any(|(p, r)| {
            let &(i, j) = r.path.last().unwrap();
            (p.reference.len() - 1 - i).max(p.estimate.len() - 1 - j) >= 30
        }));
    }

    #[test]
    fn one_wrong_cell_or_one_low_bit_is_reported() {
        let recipe = Recipe {
            pairs: pairs(),
            equal_costs: vec![(1.5, 3, 3)],
            waves: vec![],
        };
        let mut paths: Vec<_> = recipe
            .pairs
            .iter()
            .map(|p| align(&p.reference, &p.estimate).unwrap().path)
            .collect();
        assert_eq!(wrong_path(&recipe, &paths).unwrap(), None);
        let last = paths.last_mut().unwrap();
        let kept = last.clone();
        last.pop();
        assert!(wrong_path(&recipe, &paths).unwrap().is_some());
        *paths.last_mut().unwrap() = kept;
        assert_eq!(wrong_path(&recipe, &paths).unwrap(), None);
        paths.pop();
        assert!(wrong_path(&recipe, &paths).is_err());

        let cost = 1.5_f64.powf(2.0 * f64::from(0.32264042946823823_f32));
        let mut costs = vec![vec![vec![cost; 2]; 2]];
        assert_eq!(uneven(&recipe, &costs).unwrap(), 0);
        costs[0][1][1] = cost.next_up();
        assert_eq!(uneven(&recipe, &costs).unwrap(), 1);
        costs[0][1][1] = cost + 1e-6;
        assert!(uneven(&recipe, &costs).is_err());
        assert!(uneven(&recipe, &[]).is_err());
    }

    #[test]
    fn a_cost_grid_of_the_wrong_shape_is_reported() {
        let recipe = Recipe {
            pairs: vec![],
            equal_costs: vec![(1.5, 3, 4)],
            waves: vec![],
        };
        let cost = 1.5_f64.powf(2.0 * f64::from(0.32264042946823823_f32));
        let count = |rows, cols| uneven(&recipe, &[vec![vec![cost; cols]; rows]]);
        assert_eq!(count(2, 3).unwrap(), 0);
        for (rows, cols) in [(1, 3), (3, 3), (2, 2), (2, 4)] {
            assert!(count(rows, cols).is_err(), "{rows} by {cols}");
        }
    }

    #[test]
    fn a_cost_exactly_at_the_allowed_distance_is_accepted() {
        // The cost of a zero distance is zero, so the difference here is exact.
        let recipe = Recipe {
            pairs: vec![],
            equal_costs: vec![(0.0, 2, 2)],
            waves: vec![],
        };
        let at = |cost: f64| uneven(&recipe, &[vec![vec![cost]]]);
        assert_eq!(at(1e-12).unwrap(), 0);
        assert!(at(1e-12_f64.next_up()).is_err());
    }

    #[test]
    fn wheel_names_carry_one_version() {
        assert_eq!(
            version("torchzimtohrli-0.9.5-py3-none-any.whl"),
            Some("0.9.5")
        );
        for name in [
            "torchzimtohrli--py3-none-any.whl",
            "../torchzimtohrli-0.9.5-py3-none-any.whl",
        ] {
            assert_eq!(version(name), None);
        }
    }
}
