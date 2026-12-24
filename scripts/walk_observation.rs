//! Alignment supplied frames. The native trace and both predictions stay on the host.
use serde::Deserialize;
use serde_json::Value;

const X: f64 = 1.0 / (1_u64 << 56) as f64;
const D: f64 = 0.90394786214451761;
const M: f64 = f64::MAX;

fn delta() -> f64 {
    (X * X).powf(f64::from(0.32264042946823823_f32))
}

// The binary16 round trip leaves 0 and 1 unchanged and erases only X.
pub fn inputs() -> [[Vec<Vec<f64>>; 2]; 3] {
    let frames = |middle, last| {
        let mut rows = vec![vec![0.; 128]; 3];
        rows[1][0] = middle;
        rows[2][0] = last;
        rows
    };
    [X, 0., X].map(|last| [frames(1., last), frames(0., 1.)])
}

// Check the staged native operands, incoming costs and successor order before
// running the wheel. The native probe also records three one-band NSIM windows.
fn native_rows(local: f64) -> [(&'static str, Vec<f64>); 16] {
    let r = D + delta();
    let c1 = f64::from(26.426389124321354_f32);
    let c3 = f64::from(1.9522719384622791_f32);
    let ratio = f64::from((c1 / (c1 + 1.)) as f32);
    let intensity = f64::from(ratio.powf(f64::from(1.0500187278772866_f32)) as f32);
    [
        ("border", vec![0., M, M, M, M]),
        ("cost", vec![1., 1., 1., 0., 1., D, M, M, D]),
        ("cost", vec![1., 2., 1., 1., 0., M, M, D, D]),
        ("cost", vec![2., 1., X, 0., local, M, r, M, r]),
        (
            "cost",
            vec![2., 2., X, 1., 1., 2. * D, D + 1., r + 1., 2. * D],
        ),
        ("walk", vec![0., 0., D, M, M, 1., 1., M]),
        ("walk", vec![1., 1., 2. * D, r, D, 1., 2., r - D]),
        (
            "window",
            vec![0., 0., 0., 1., 1., 0., 0., 0., 0., 0., 0., 0.],
        ),
        ("terms", vec![0., c1, 1., c3, 1., 1., 1.]),
        ("sum", vec![0., 1.]),
        (
            "window",
            vec![1., 1., 1., 1., 1., 1., 0., 1., 0., 0., 0., 0.],
        ),
        ("terms", vec![1., c1 + 1., intensity, c3, 1., 1., 1.]),
        ("sum", vec![1., 1. + intensity]),
        (
            "window",
            vec![2., 1., 2., 1., 1., 1., 1., 1., 1., 0., 0., 0.],
        ),
        ("terms", vec![2., c1 + 2., 1., c3, 1., 1., 1.]),
        ("sum", vec![2., 2. + intensity]),
    ]
}

pub fn validate_native(raw: &str) -> Result<(), String> {
    let rows: Vec<Vec<Value>> = raw
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(|_| "invalid native near-tie JSON")?;
    if rows.len() != 16 {
        return Err("expected 16 native near-tie rows".into());
    }
    // Native pow may differ below binary32 precision. The stored prefix is exact.
    let local = rows[3]
        .get(5)
        .and_then(Value::as_f64)
        .ok_or("missing native delta")?;
    if local as f32 != delta() as f32 || D + local != D + delta() {
        return Err("wrong native delta at (2,1)".into());
    }
    for (i, (tag, values)) in native_rows(local).into_iter().enumerate() {
        let row = &rows[i];
        if row.len() != values.len() + 1 || row[0] != tag {
            return Err(format!("expected native {tag} at row {i}"));
        }
        for (j, value) in values.into_iter().enumerate() {
            let actual = row[j + 1].as_f64();
            if actual != Some(value) {
                return Err(format!(
                    "native {tag} row {i} operand {j}: expected {value}, got {actual:?}"
                ));
            }
        }
    }
    Ok(())
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Tensor<T> {
    device: String,
    dtype: String,
    values: T,
}

type Paths = Tensor<[[[i64; 2]; 5]; 1]>;
type Lengths = Tensor<[i64; 1]>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Walk {
    fused_calls: usize,
    paths: Paths,
    lengths: Lengths,
    audit_paths: Paths,
    audit_lengths: Lengths,
    costs: Tensor<[[[f64; 3]; 3]; 1]>,
}

pub fn check(raw: &[u8], device: &str) -> Result<(), String> {
    let walks: [Walk; 3] = verifyzimtohrli::json::parse_record(raw)
        .map_err(|_| "invalid walk observations or tensor dimensions")?;
    let (target, calls) = match device {
        "cpu" => ("cpu", 0),
        "cuda" => ("cuda:0", 1),
        _ => return Err("unknown walk device".into()),
    };
    for (i, walk) in walks.iter().enumerate() {
        let phase = ["original", "tie", "restored"][i];
        if walk.fused_calls != calls
            || walk.costs.device != target
            || walk.costs.dtype != "torch.float64"
            || walk.paths.device != target
            || walk.paths.dtype != "torch.int64"
            || walk.lengths.device != target
            || walk.lengths.dtype != "torch.int64"
            || walk.lengths.values != [3]
        {
            return Err(format!("{phase}: wrong dispatch, device, dtype or length"));
        }
        let (r, last) = if i == 1 {
            (D, [2, 1])
        } else {
            (D + delta(), [1, 2])
        };
        let grid = [[0., M, M], [M, D, D], [M, r, 2. * D]];
        for (row, values) in grid.iter().enumerate() {
            for (col, &want) in values.iter().enumerate() {
                let got = walk.costs.values[0][row][col];
                if got != want {
                    return Err(format!(
                        "{phase} prefix ({row},{col}): expected {want}, got {got}"
                    ));
                }
            }
        }
        for (index, want) in [[0, 0], [1, 1], last].into_iter().enumerate() {
            let got = walk.paths.values[0][index];
            if got != want {
                return Err(format!(
                    "{phase} path index {index}: expected {want:?}, got {got:?}"
                ));
            }
        }
        if walk.paths != walk.audit_paths || walk.lengths != walk.audit_lengths {
            return Err(format!("{phase}: audit replay differs"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_the_small_reference_sample_changes_then_returns() {
        let [original, tied, restored] = inputs();
        assert_eq!(original, restored);
        let mut expected = [vec![vec![0.; 128]; 3], vec![vec![0.; 128]; 3]];
        expected[0][1][0] = 1.;
        expected[1][2][0] = 1.;
        assert_eq!(tied, expected);
        expected[0][2][0] = 2_f64.powi(-56);
        assert_eq!(original, expected);
    }

    #[test]
    fn reject_changed_native_operand_move_or_margin() {
        let rows = native_rows(1.3245314639830502e-11).map(|(tag, values)| {
            let mut row = vec![json!(tag)];
            row.extend(values.into_iter().map(Value::from));
            row
        });
        let encode = |rows: &[Vec<Value>]| {
            rows.iter()
                .map(|row| serde_json::to_string(row).unwrap())
                .collect::<Vec<_>>()
                .join("\n")
        };
        validate_native(&encode(&rows)).unwrap();
        assert!(validate_native(&encode(&rows[..15])).is_err());
        for (i, j) in [(3, 3), (3, 5), (3, 9), (6, 4), (6, 6), (6, 8)] {
            let mut changed = rows.clone();
            changed[i][j] = json!(0);
            assert!(validate_native(&encode(&changed)).is_err());
        }
        validate_native(&encode(&rows)).unwrap();
    }

    fn observations(device: &str) -> Value {
        let tensor = |dtype: &str, values: Value| {
            json!({
                "device": device, "dtype": dtype, "values": [values]
            })
        };
        let walk = |r: f64, last: [i64; 2]| {
            let paths = tensor("torch.int64", json!([[0, 0], [1, 1], last, [0, 0], [0, 0]]));
            let lengths = tensor("torch.int64", json!(3));
            json!({
                "fused_calls": usize::from(device == "cuda:0"),
                "paths": paths, "audit_paths": paths,
                "lengths": lengths, "audit_lengths": lengths,
                "costs": tensor("torch.float64", json!([[0.,M,M],[M,D,D],[M,r,2.*D]]))
            })
        };
        let original = walk(0.9039478621577629, [1, 2]);
        json!([original, walk(D, [2, 1]), original])
    }

    #[test]
    fn reject_wrong_move_exact_cost_audit_and_missing_restoration() {
        let original = observations("cpu");
        let verify = |data: &Value| check(&serde_json::to_vec(data).unwrap(), "cpu");
        verify(&original).unwrap();
        for (pointer, replacement, reason) in [
            (
                "/0/paths/values/0/2",
                json!([2, 1]),
                "original path index 2",
            ),
            ("/1/paths/values/0/2", json!([1, 2]), "tie path index 2"),
            ("/0/costs/values/0/0/2", json!(0), "original prefix (0,2)"),
            (
                "/1/costs/values/0/2/1",
                json!(D.next_up()),
                "tie prefix (2,1)",
            ),
            ("/2", original[1].clone(), "restored prefix (2,1)"),
            ("/2/audit_paths/values/0/4", json!([1, 1]), "audit replay"),
            ("/1/audit_lengths/values", json!([2]), "audit replay"),
            ("/0/lengths/values", json!([2]), "length"),
            ("/0/costs/dtype", json!("torch.float32"), "dtype"),
            ("/0/paths/device", json!("cuda:0"), "device"),
            ("/0/paths/values/0", json!([[0, 0]]), "dimensions"),
        ] {
            let mut changed = original.clone();
            *changed.pointer_mut(pointer).unwrap() = replacement;
            assert!(verify(&changed).unwrap_err().contains(reason), "{pointer}");
        }
        verify(&original).unwrap();
    }

    #[test]
    fn cuda_requires_one_fused_dispatch_per_walk() {
        let mut data = observations("cuda:0");
        for calls in [1, 0, 2, 1] {
            data[1]["fused_calls"] = json!(calls);
            assert_eq!(
                check(&serde_json::to_vec(&data).unwrap(), "cuda").is_ok(),
                calls == 1
            );
        }
    }
}
