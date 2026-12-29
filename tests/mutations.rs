//! Executable substitutions on supplied operands. Expected values are hand-derived.
use sha2::{Digest, Sha256};
use verifyzimtohrli::alignment::{Alignment, Position, align, from_costs, nsim, valid_path};
use verifyzimtohrli::compare::{Verdict, compare};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::schema::{Array, Authority, Bundle, Case, Dtype, Field, Fixture};

const POLICY: &[u8] = br#"{"version":1,"id":"exact-1","budgets":[]}"#;
const DISCOUNT: f64 = 0.90394786214451761;
// Independent binary32 predictions for the floor and both powers (docs/mutations.md).
const CLAMPED: f64 = f32::from_bits(0x3f21_ec59) as f64;
const STRUCTURE: f64 = f32::from_bits(0x3f63_7503) as f64;
const LOWER_STRUCTURE: f64 = f32::from_bits(0x3f56_111f) as f64;
const REFERENCE: [f32; 2] = [0., 0.125];
const ESTIMATE: [f32; 2] = [0.125, 1.];

fn field(name: &str, dtype: Dtype, dimensions: &[(&str, usize)], words: Vec<String>) -> Field {
    let shape: Vec<_> = dimensions.iter().map(|d| d.1).collect();
    let mut array = Array {
        dtype,
        axes: dimensions.iter().map(|d| d.0.into()).collect(),
        origin: vec![0; shape.len()],
        valid: shape.clone(),
        shape,
        words,
        sha256: String::new(),
    };
    array.rehash().unwrap();
    Field {
        name: name.into(),
        authority: Authority::Derived,
        required: true,
        data: Some(array),
        reason: None,
    }
}

fn path(name: &str, pairs: &[Position]) -> Field {
    let words = pairs
        .iter()
        .flat_map(|&(i, j)| [i, j])
        .map(|n| format!("{n:08x}"))
        .collect();
    field(
        name,
        Dtype::U32,
        &[("step", pairs.len()), ("coordinate", 2)],
        words,
    )
}

fn scalar(name: &str, value: f64) -> Field {
    field(
        name,
        Dtype::F64,
        &[],
        vec![format!("{:016x}", value.to_bits())],
    )
}

fn bundle(trace: Vec<Field>, channels: [f64; 2], rms: f64) -> Vec<u8> {
    let words = channels.map(|d| format!("{:016x}", d.to_bits()));
    let case = Case {
        id: "supplied-operands".into(),
        // source_revision identifies the Google rules we model. The fields are
        // derived observations on supplied grids and frames, not native traces.
        // Only the stereo reduction uses the sample words in this fixture.
        fixture: Fixture::new(
            "mutation controls v3, supplied grids and frames, stereo absolute differences".into(),
            2,
            &REFERENCE,
            &ESTIMATE,
        )
        .unwrap(),
        trace,
        result: vec![
            field("channels", Dtype::F64, &[("channel", 2)], words.into()),
            scalar("rms", rms),
        ],
    };
    let bundle = Bundle {
        version: 1,
        profile: "stage-controls".into(),
        source_revision: "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94".into(),
        policy_id: "exact-1".into(),
        policy_sha256: to_hex(Sha256::digest(POLICY)),
        execution: "Rust scalar probes v3 on supplied operands".into(),
        redistribution: "private".into(),
        cases: vec![case],
    };
    bundle.validate().unwrap();
    serde_json::to_vec(&bundle).unwrap()
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    Clean,
    Euclidean,
    NoDiscount,
    AxialFirst,
    Traceback,
    ForceTail,
    ZipFrames,
    PartialDivisor,
    SharedMean,
    LowerProbeFloor,
    LowerStructureFloor,
    Swap,
    Mean,
}

// Replace only the traversal. Use the same prefix costs and diagonal, A, B
// tie priority, following weighted predecessors from the far corner.
fn traceback(grid: &Alignment) -> Vec<Position> {
    let cols = grid.prefix[0].len();
    let (mut i, mut j) = (grid.prefix.len() - 1, cols - 1);
    let mut route = vec![(i, j)];
    while (i, j) != (0, 0) {
        let cell = &grid.cells[(i - 1) * (cols - 1) + j - 1];
        (i, j) = cell
            .incoming
            .into_iter()
            .zip([(i - 1, j - 1), (i - 1, j), (i, j - 1)])
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .unwrap()
            .1;
        route.push((i, j));
    }
    route.reverse();
    route
}

fn execute(fault: Fault) -> Vec<u8> {
    use Fault::*;
    let grid = from_costs(2, 2, &[1.]).unwrap();
    let diagonal = if fault == NoDiscount {
        grid.cells[0].local
    } else {
        grid.prefix[1][1]
    };

    let zeros = vec![vec![0.]; 3];
    let ramp = [vec![0.], vec![9.], vec![10.]];
    let powered = if fault == Euclidean {
        // In one band, raising the squared difference to 1/2 gives |x - y|.
        let mut local = Vec::new();
        for x in &ramp[1..] {
            for y in &zeros[1..] {
                local.push(f64::from(x[0] - y[0]).abs());
            }
        }
        from_costs(ramp.len(), zeros.len(), &local).unwrap()
    } else {
        align(&ramp, &zeros).unwrap()
    };

    let mut tie = align(&zeros, &zeros).unwrap();
    let [both, a, b] = tie.walk[1].costs;
    if fault == AxialFirst && a <= both && a <= b {
        let (i, j) = tie.walk[1].at;
        tie.path[2] = (i + 1, j);
    }
    let distance = nsim(&zeros, &zeros, &tie.path).unwrap().distance;
    assert_eq!(distance, 0.); // A final-score-only check misses the tie fault.

    let mut interior = [[0.; 4]; 4];
    interior[1][1] = 1.;
    interior[3][1] = 1.;
    interior[3][2] = 1.;
    let traversal = from_costs(5, 5, interior.as_flattened()).unwrap();
    let walked = if fault == Traceback {
        traceback(&traversal)
    } else {
        traversal.path
    };
    assert!(valid_path(5, 5, &walked));
    assert_eq!(walked.last(), Some(&(4, 4)));

    let mut route = from_costs(3, 3, &[0., 0., 1., 1.]).unwrap().path;
    // Observe the endpoint separately so appending an edge step cannot
    // masquerade as sensitivity to a change of array shape.
    let mut completed = route.clone();
    if fault == ForceTail {
        let &(i, j) = completed.last().unwrap();
        completed.extend((i + 1..3).map(|row| (row, j)));
    }
    if fault == ZipFrames {
        route = (0..route.len()).map(|i| (i, i)).collect();
    }

    let impulse = [vec![4., 0.], vec![0., 0.]];
    let first = &nsim(&impulse, &impulse, &[(0, 0), (1, 1)]).unwrap().cells[0];
    let mean = if fault == PartialDivisor {
        first.sample[0]
    } else {
        first.mean[0]
    };

    let left = [vec![4.], vec![0.]];
    let right = [vec![0.], vec![4.]];
    let windows = nsim(&left, &right, &[(0, 0), (1, 1)]).unwrap();
    let second = &windows.cells[1];
    let variance = if fault == SharedMean {
        windows
            .cells
            .iter()
            .map(|cell| {
                let delta = cell.sample[1] - second.mean[1];
                delta * delta
            })
            .sum::<f32>()
            / 2.
    } else {
        second.variance[1]
    };
    assert!(second.structure_base < 0., "the floor must be active");
    // The pre-power clamp is reconstructed because Window exposes only the
    // ratio and the powered term. Test these two observations independently.
    let floor = if fault == LowerProbeFloor {
        0.5
    } else {
        0.6325126087671703
    };
    let clamped = second.structure_base.max(floor);
    let structure = if fault == LowerStructureFloor {
        second.structure_base.max(0.5).powf(0.25808223975919764)
    } else {
        // Recomputing this from clamped would hide a floor change in nsim.
        second.structure
    };

    let mut estimate = ESTIMATE;
    if fault == Swap {
        estimate.swap(0, 1);
    }
    let channels = [0usize, 1].map(|i| f64::from((estimate[i] - REFERENCE[i]).abs()));
    let [l, r] = channels;
    let rms = if fault == Mean {
        (l + r) / 2.
    } else {
        ((l * l + r * r) / 2.).sqrt()
    };
    bundle(
        vec![
            scalar("diagonal", diagonal),
            path("power.path", &powered.path),
            path("tie.path", &tie.path),
            scalar("tie.distance", distance.into()),
            path("walk.path", &walked),
            scalar("terminal_row", completed.last().unwrap().0 as f64),
            path("repeat.path", &route),
            scalar("first_mean", mean.into()),
            scalar("second_variance_b", variance.into()),
            scalar("structure_clamped", clamped.into()),
            scalar("structure_powered", structure.into()),
        ],
        channels,
        rms,
    )
}

#[test]
fn each_substitution_changes_the_predicted_operand_and_restores() {
    use Fault::*;
    let expected = bundle(
        vec![
            scalar("diagonal", DISCOUNT),
            path("power.path", &[(0, 0), (1, 1), (2, 2)]),
            path("tie.path", &[(0, 0), (1, 1), (2, 2)]),
            scalar("tie.distance", 0.),
            path(
                "walk.path",
                &[(0, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 4)],
            ),
            scalar("terminal_row", 1.),
            path("repeat.path", &[(0, 0), (1, 1), (1, 2)]),
            scalar("first_mean", 1.),
            scalar("second_variance_b", 2.),
            scalar("structure_clamped", CLAMPED),
            scalar("structure_powered", STRUCTURE),
        ],
        [0.125, 0.875],
        0.625,
    );
    let pin = to_hex(Sha256::digest(&expected));
    let run = |fault| compare(&pin, &expected, POLICY, &execute(fault), false);
    for (fault, name, index, before, after) in [
        (NoDiscount, "diagonal", vec![], DISCOUNT, 1.),
        (Euclidean, "power.path", vec![2, 0], 2., 1.),
        (AxialFirst, "tie.path", vec![2usize, 1], 2., 1.),
        (Traceback, "walk.path", vec![2, 0], 2., 1.),
        (ForceTail, "terminal_row", vec![], 1., 2.),
        (ZipFrames, "repeat.path", vec![2, 0], 1., 2.),
        (PartialDivisor, "first_mean", vec![], 1., 4.),
        (SharedMean, "second_variance_b", vec![], 2., 4.),
        (LowerProbeFloor, "structure_clamped", vec![], CLAMPED, 0.5),
        (
            LowerStructureFloor,
            "structure_powered",
            vec![],
            STRUCTURE,
            LOWER_STRUCTURE,
        ),
        (Swap, "channels", vec![0], 0.125, 1.),
        (Mean, "rms", vec![], 0.625, 0.5),
    ] {
        let clean = run(Clean);
        assert_eq!(
            clean.verdict,
            Verdict::Pass,
            "{fault:?} baseline: {clean:?}"
        );
        let report = run(fault);
        assert_eq!(report.verdict, Verdict::Fail, "{fault:?}: {report:?}");
        let first = report.first.expect("a structural rejection does not count");
        assert_eq!(
            (first.field.as_str(), first.index),
            (name, index),
            "{fault:?}"
        );
        assert_eq!((first.expected, first.actual), (before, after), "{fault:?}");
        let pairs = match fault {
            Euclidean => Some(([2, 2], [1, 2])),
            AxialFirst => Some(([2, 2], [2, 1])),
            Traceback => Some(([2, 1], [1, 2])),
            ZipFrames => Some(([1, 2], [2, 2])),
            _ => None,
        };
        if let Some((from, to)) = pairs {
            let change = report.path_difference.expect("missing path witness");
            assert_eq!((change.field.as_str(), change.step), (name, 2));
            assert_eq!(change.expected_length, change.actual_length);
            assert_eq!((change.expected, change.actual), (Some(from), Some(to)));
        }
        let restored = run(Clean);
        assert_eq!(
            restored.verdict,
            Verdict::Pass,
            "{fault:?} restored: {restored:?}"
        );
    }
}
