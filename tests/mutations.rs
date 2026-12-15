//! Executable substitutions on supplied operands. Expected values are hand-derived.
use sha2::{Digest, Sha256};
use verifyzimtohrli::alignment::{Position, align, from_costs, nsim};
use verifyzimtohrli::compare::{Verdict, compare};
use verifyzimtohrli::schema::{Array, Authority, Bundle, Case, Dtype, Field, Fixture};

const POLICY: &[u8] = br#"{"version":1,"id":"exact-1","budgets":[]}"#;
const DISCOUNT: f64 = 0.90394786214451761;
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
        fixture: Fixture::new(
            "V14 independent stage probes, stereo absolute differences".into(),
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
        policy_sha256: format!("{:x}", Sha256::digest(POLICY)),
        execution: "analytical probes v1".into(),
        redistribution: "private".into(),
        cases: vec![case],
    };
    bundle.validate().unwrap();
    serde_json::to_vec(&bundle).unwrap()
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    Clean,
    NoDiscount,
    AxialFirst,
    ForceTail,
    ZipFrames,
    PartialDivisor,
    Swap,
    Mean,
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
    let mut tie = align(&zeros, &zeros).unwrap();
    let [both, a, b] = tie.walk[1].costs;
    if fault == AxialFirst && a <= both && a <= b {
        let (i, j) = tie.walk[1].at;
        tie.path[2] = (i + 1, j);
    }
    let distance = nsim(&zeros, &zeros, &tie.path).unwrap().distance;
    assert_eq!(distance, 0.); // A final-score-only check misses the tie fault.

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
            path("tie.path", &tie.path),
            scalar("tie.distance", distance.into()),
            scalar("terminal_row", completed.last().unwrap().0 as f64),
            path("repeat.path", &route),
            scalar("first_mean", mean.into()),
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
            path("tie.path", &[(0, 0), (1, 1), (2, 2)]),
            scalar("tie.distance", 0.),
            scalar("terminal_row", 1.),
            path("repeat.path", &[(0, 0), (1, 1), (1, 2)]),
            scalar("first_mean", 1.),
        ],
        [0.125, 0.875],
        0.625,
    );
    let pin = format!("{:x}", Sha256::digest(&expected));
    let run = |fault| compare(&pin, &expected, POLICY, &execute(fault), false);
    for (fault, name, index, before, after) in [
        (NoDiscount, "diagonal", vec![], DISCOUNT, 1.),
        (AxialFirst, "tie.path", vec![2usize, 1], 2., 1.),
        (ForceTail, "terminal_row", vec![], 1., 2.),
        (ZipFrames, "repeat.path", vec![2, 0], 1., 2.),
        (PartialDivisor, "first_mean", vec![], 1., 4.),
        (Swap, "channels", vec![0], 0.125, 1.),
        (Mean, "rms", vec![], 0.625, 0.5),
    ] {
        assert_eq!(run(Clean).verdict, Verdict::Pass);
        let report = run(fault);
        assert_eq!(report.verdict, Verdict::Fail, "{fault:?}: {report:?}");
        let first = report.first.expect("a structural rejection does not count");
        assert_eq!(
            (first.field.as_str(), first.index),
            (name, index),
            "{fault:?}"
        );
        assert_eq!((first.expected, first.actual), (before, after), "{fault:?}");
        assert_eq!(run(Clean).verdict, Verdict::Pass);
    }
}
