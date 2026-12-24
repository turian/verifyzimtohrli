//! Replay selected native witnesses and planted installation faults in a disposable CPU venv.
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::{env, fs};
use verifyzimtohrli::json::{parse_unique_value, record_from_value};

#[path = "../../verification/score_law_inputs.rs"]
mod inputs;
#[path = "../../verification/wheel_control.rs"]
mod wheel_control;
use inputs::MARGIN;
use wheel_control::Fault;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const WHEEL_PIN: &str = "3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1";
const OBSERVER_PIN: &str = "2368083bd41f5423b9fcc18c4b20f65b4f2ca8efe862819fb70013beb0b668da";
const HELPER_PIN: &str = "37378fab58afa182f42a425715e311781dd1d1f54ebcf235986147abe05658bd";

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn recipe(full: bool) -> Vec<u8> {
    let mut recipe = json!({
        "reference": [[[0], [0], [1]]],
        "estimate": [[[0], [1], [0]]],
        "exp": [0], "sqrt": [0, 4],
        "values": [16777216, 1, 1], "width": 2,
        "waves": {}
    });
    if full {
        recipe["waves"] = json!({
            "triangles": inputs::triangles(),
            "cycle": inputs::preference(1.0 / 2097152.0),
            "control": inputs::preference(0.0),
            "short": inputs::padding(2),
            "padded": inputs::padding(3),
        });
    }
    recipe.to_string().into_bytes()
}

// At (1,1) the axial steps tie below the diagonal. The two unit increments
// each round back to 2^24, so subtracting the old prefix gives zero.
// exp(0) and sqrt(4) are exact either way. Check the operands as well.
fn expected(raw: &[u8], fault: Option<Fault>) -> Value {
    let mut result = json!({
        "input_sha256": sha256(raw),
        "path": [[0,0], [1,1], [2,1]],
        "calls": [["aten.exp.default", "torch.float64"], ["aten.sqrt.default", "torch.float64"]],
        "exp": [1.0], "sqrt": [0.0, 2.0],
        "trailing": [16777216.0, 16777216.0, 0.0],
        "scores": {}
    });
    match fault {
        Some(Fault::RightOnTie) => result["path"][2] = json!([1, 2]),
        Some(Fault::NarrowExp) => result["calls"][0][1] = json!("torch.float32"),
        Some(Fault::NarrowSqrt) => result["calls"][1][1] = json!("torch.float32"),
        Some(Fault::DirectWindow) => result["trailing"][2] = json!(2.0),
        None => {}
    }
    result
}

fn operations(raw: &[u8], actual: &Value) -> Result<()> {
    let required = expected(raw, None);
    if actual != &required {
        return Err(format!("expected {required}, observed {actual}").into());
    }
    Ok(())
}

fn rejection(raw: &[u8], actual: &Value, fault: Fault) -> Result<()> {
    if operations(raw, actual).is_ok() || actual != &expected(raw, Some(fault)) {
        return Err(
            format!("{fault:?} missing its exact semantic rejection, observed {actual}").into(),
        );
    }
    println!("Rejected {fault:?} with {actual}");
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scores {
    rows: Vec<Vec<f64>>,
    reverse_first: Vec<f64>,
    single: f64,
}

fn check_scores(scores: Value) -> Result<()> {
    println!("Scores by reference row {scores}");
    let groups: BTreeMap<String, Scores> = record_from_value(scores)?;
    let shapes = [
        ("triangles", 7),
        ("cycle", 3),
        ("control", 3),
        ("short", 2),
        ("padded", 2),
    ];
    if groups.len() != shapes.len() {
        return Err("unexpected score groups".into());
    }
    for (name, size) in shapes {
        let group = groups.get(name).ok_or_else(|| format!("missing {name}"))?;
        let rows = &group.rows;
        if rows.len() != size
            || rows.iter().any(|r| r.len() != size)
            || rows.iter().flatten().any(|v| !(0.0..=1.0).contains(v))
            || !group.reverse_first.iter().eq(rows[0].iter().rev())
            || group.single != rows[0][1]
        {
            return Err(format!("{name} shape, range, permutation or singleton disagrees").into());
        }
    }
    let d = &groups["triangles"].rows;
    if !(d[3][1] == 0.0 && d[1][5] == 0.0 && d[3][5] > MARGIN) {
        return Err("missing triangle violation with two zero legs".into());
    }
    if !(d[0][2] == 0.0 && d[2][0] == 0.0 && d[0][3] < d[0][5] && d[2][3] > d[2][5]) {
        return Err("missing order reversal after zero-distance substitution".into());
    }
    for name in ["cycle", "control"] {
        let d = &groups[name].rows;
        let cycle = d[0][1] < d[0][2] && d[1][2] < d[1][0] && d[2][0] < d[2][1];
        if cycle != (name == "cycle") {
            return Err(format!("preference cycle disagrees on {name}").into());
        }
    }
    for (i, j) in [(0, 1), (1, 0)] {
        if groups["short"].rows[i][j] != 0.0 || groups["padded"].rows[i][j] <= MARGIN {
            return Err(format!("common zero padding disagrees at ({i},{j})").into());
        }
    }
    Ok(())
}

struct Replay {
    wheel: PathBuf,
    python: PathBuf,
    observer: PathBuf,
    helper: PathBuf,
}

impl Replay {
    fn install(&self, bytes: &[u8]) -> Result<()> {
        fs::write(&self.wheel, bytes)?;
        let status = Command::new("uv")
            .args([
                "pip",
                "install",
                "--no-cache",
                "--no-index",
                "--no-deps",
                "--reinstall",
                "--python",
            ])
            .arg(&self.python)
            .arg(&self.wheel)
            .status()?;
        if !status.success() {
            return Err(format!("failed wheel installation {status}").into());
        }
        Ok(())
    }

    fn observe(&self, raw: &[u8], pin: &str) -> Result<Value> {
        println!("wheel_sha256={pin} input_sha256={}", sha256(raw));
        let mut child = Command::new(&self.python)
            .arg("-IB")
            .arg(&self.helper)
            .arg(&self.observer)
            .env("ZIMT_WHEEL_SHA256", pin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .ok_or("missing observer stdin")?
            .write_all(raw)?;
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(format!("wheel provenance or observation failed {}", output.status).into());
        }
        Ok(parse_unique_value(&output.stdout)?)
    }

    fn positive(&self) -> Result<Value> {
        let raw = recipe(true);
        let mut result = self.observe(&raw, WHEEL_PIN)?;
        let slot = result
            .get_mut("scores")
            .ok_or("missing score observations")?;
        let scores = std::mem::replace(slot, json!({}));
        operations(&raw, &result)?;
        check_scores(scores.clone())?;
        Ok(scores)
    }
}

fn main() -> Result<()> {
    let dir = PathBuf::from(env::args_os().nth(1).ok_or("expected observer directory")?);
    let venv = PathBuf::from(env::var_os("VIRTUAL_ENV").ok_or("missing VIRTUAL_ENV")?);
    let temp = PathBuf::from(env::var_os("RUNNER_TEMP").ok_or("missing RUNNER_TEMP")?);
    if !temp.is_absolute() || venv != temp.join("env") || venv.is_symlink() {
        return Err("requires the disposable runner venv".into());
    }
    let replay = Replay {
        wheel: venv.join("torchzimtohrli-0.9.4-py3-none-any.whl"),
        python: venv.join("bin/python"),
        observer: dir.join("observe_score_laws.py"),
        helper: dir.join("verify_wheel.py"),
    };
    let original = fs::read(&replay.wheel)?;
    if sha256(&original) != WHEEL_PIN
        || sha256(&fs::read(&replay.observer)?) != OBSERVER_PIN
        || sha256(&fs::read(&replay.helper)?) != HELPER_PIN
    {
        return Err("wheel, observer or helper pin mismatch".into());
    }
    println!("observer_sha256={OBSERVER_PIN} helper_sha256={HELPER_PIN}");
    let pristine = replay.positive()?;
    let raw = recipe(false);
    operations(&raw, &replay.observe(&raw, WHEEL_PIN)?)?;
    let controls = (|| -> Result<()> {
        for fault in Fault::ALL {
            let bytes = wheel_control::mutate(&original, fault)?;
            replay.install(&bytes)?;
            let actual = replay.observe(&raw, &sha256(&bytes))?;
            rejection(&raw, &actual, fault)?;
        }
        Ok(())
    })();
    // Always restore, even if a mutant failed to install or observe.
    replay.install(&original)?;
    if replay.positive()? != pristine {
        return Err("restored scores differ from pristine".into());
    }
    println!("Restored the published wheel and reproduced all pristine scores");
    controls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_planted_fault_counts() {
        let raw = recipe(false);
        let good = expected(&raw, None);
        operations(&raw, &good).unwrap();
        for fault in Fault::ALL {
            assert!(rejection(&raw, &good, fault).is_err());
            let mut bad = expected(&raw, Some(fault));
            rejection(&raw, &bad, fault).unwrap();
            bad["input_sha256"] = json!("wrong recipe");
            assert!(rejection(&raw, &bad, fault).is_err());
        }
    }

    #[test]
    fn each_score_witness_can_fail_independently() {
        fn group(rows: Vec<Vec<f64>>) -> Value {
            json!({
                "reverse_first": rows[0].iter().rev().collect::<Vec<_>>(),
                "single": rows[0][1],
                "rows": rows
            })
        }
        let mut d = vec![vec![0.0; 7]; 7];
        d[3][5] = 0.25;
        d[0][5] = 0.5;
        d[2][3] = 0.5;
        let scores = json!({
            "triangles": group(d),
            "cycle": group(vec![
                vec![0.0, 0.25, 0.5],
                vec![0.5, 0.0, 0.25],
                vec![0.25, 0.5, 0.0],
            ]),
            "control": group(vec![vec![0.0; 3]; 3]),
            "short": group(vec![vec![0.0; 2]; 2]),
            "padded": group(vec![vec![0.0, 0.25], vec![0.25, 0.0]]),
        });
        check_scores(scores.clone()).unwrap();
        for (name, i, j) in [
            ("triangles", 3, 5),
            ("triangles", 2, 3),
            ("cycle", 1, 0),
            ("padded", 1, 0),
        ] {
            let mut broken = scores.clone();
            broken[name]["rows"][i][j] = json!(0.0);
            assert!(check_scores(broken).is_err(), "{name} ({i},{j})");
        }
        let mut broken = scores.clone();
        broken["control"] = scores["cycle"].clone();
        assert!(check_scores(broken).is_err());
    }
}
