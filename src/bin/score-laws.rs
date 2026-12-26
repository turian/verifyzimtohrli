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
#[path = "../../verification/tied_pairs.rs"]
mod tied_pairs;
#[path = "../../verification/wheel_control.rs"]
mod wheel_control;
use inputs::MARGIN;
use tied_pairs::TIED_PAIRS;
use wheel_control::Fault;
#[path = "../../verification/restore_report.rs"]
mod restore_report;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const VERSION: &str = "0.9.7";
/// CPU releases that round equal alignment costs differently by position.
/// See "Equal alignment costs" in docs/reference-bugs.md. Never add a later release.
const WRONG_TIES: [&str; 6] = ["0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5"];
const WHEEL_PIN: &str = "cbe9ffe0d3a02781f2e226022a6a08eaa4aa5f28831eb0162704c963d03f337d";
/// The last release with those wrong paths. It must still show them.
const KNOWN_FAILURE: (&str, &str) =
    ("0.9.5", "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645");
const OBSERVER_PIN: &str = "2368083bd41f5423b9fcc18c4b20f65b4f2ca8efe862819fb70013beb0b668da";
const HELPER_PIN: &str = "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";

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
        for case in inputs::classified() {
            recipe["waves"][case.name] = json!(case.waves);
        }
        // Two copies of the estimate make a batch of three. The observer also scores one alone.
        for pair in &TIED_PAIRS {
            let [reference, estimate] = pair.waves();
            recipe["waves"][pair.name] = json!([reference, estimate, estimate]);
        }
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
    let classified = inputs::classified();
    if groups.len() != shapes.len() + classified.len() {
        return Err("unexpected score groups".into());
    }
    let sizes = classified.iter().map(|c| (c.name, c.waves.len()));
    for (name, size) in shapes.into_iter().chain(sizes) {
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
    for case in &classified {
        inputs::check_classified(&groups[case.name].rows, case.torch)
            .map_err(|e| format!("{}: {e}", case.name))?;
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

/// Compare the tied pairs with Google. A fixed release must agree everywhere.
/// An affected release must fail in one of the two ways we measured, by CPU instruction set.
fn check_ties(version: &str, scores: &mut Value) -> Result<()> {
    let mut wrong = [[false; 3]; 3];
    for (pair, wrong) in TIED_PAIRS.iter().zip(&mut wrong) {
        let group = scores
            .as_object_mut()
            .and_then(|groups| groups.remove(pair.name))
            .ok_or_else(|| format!("missing {}", pair.name))?;
        let group: Scores = record_from_value(group)?;
        if group.rows.len() != 3 || group.rows.iter().any(|row| row.len() != 3) {
            return Err(format!("{} has the wrong shape", pair.name).into());
        }
        let near = |x: f64, y: f64| (x - y).abs() < 1e-6;
        let observed = [group.rows[0][1], group.rows[0][2], group.single];
        for (slot, &score) in wrong.iter_mut().zip(&observed) {
            *slot = near(score, pair.wrong);
            if !*slot && !near(score, pair.google) {
                return Err(format!("{} gives an unknown score {score}", pair.name).into());
            }
        }
        println!("{} batch and single scores {observed:?}, wrong path {wrong:?}", pair.name);
    }
    // Rows follow TIED_PAIRS. Columns are the second and third batch entries, then alone.
    let batch = [false, true, false];
    let alone = [false, true, true];
    let avx2 = [batch, alone, [false; 3]];
    let avx512 = [batch, [false; 3], alone];
    if !WRONG_TIES.contains(&version) {
        if wrong != [[false; 3]; 3] {
            return Err(format!("{version} takes a wrong path on equal alignment costs").into());
        }
        println!("Equal alignment costs follow Google's path");
    } else if wrong == avx2 || wrong == avx512 {
        println!("Known failure in {version}: equal alignment costs take a wrong path");
    } else {
        return Err(format!("{version} no longer shows its known wrong paths: {wrong:?}").into());
    }
    Ok(())
}

struct Replay {
    version: &'static str,
    pin: &'static str,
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
        let mut result = self.observe(&raw, self.pin)?;
        let slot = result
            .get_mut("scores")
            .ok_or("missing score observations")?;
        let scores = std::mem::replace(slot, json!({}));
        operations(&raw, &result)?;
        let mut laws = scores.clone();
        check_ties(self.version, &mut laws)?;
        check_scores(laws)?;
        Ok(scores)
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (dir, known_failure) = match args.as_slice() {
        [dir] => (PathBuf::from(dir), false),
        [dir, mode] if mode == "known-failure" => (PathBuf::from(dir), true),
        _ => return Err("usage: score-laws OBSERVER_DIR [known-failure]".into()),
    };
    let (version, pin) = if known_failure { KNOWN_FAILURE } else { (VERSION, WHEEL_PIN) };
    let venv = PathBuf::from(env::var_os("VIRTUAL_ENV").ok_or("missing VIRTUAL_ENV")?);
    let temp = PathBuf::from(env::var_os("RUNNER_TEMP").ok_or("missing RUNNER_TEMP")?);
    if !temp.is_absolute() || venv != temp.join("env") || venv.is_symlink() {
        return Err("requires the disposable runner venv".into());
    }
    let replay = Replay {
        version,
        pin,
        wheel: venv.join(format!("torchzimtohrli-{version}-py3-none-any.whl")),
        python: venv.join("bin/python"),
        observer: dir.join("observe_score_laws.py"),
        helper: dir.join("verify_wheel.py"),
    };
    let original = fs::read(&replay.wheel)?;
    if sha256(&original) != pin
        || sha256(&fs::read(&replay.observer)?) != OBSERVER_PIN
        || sha256(&fs::read(&replay.helper)?) != HELPER_PIN
    {
        return Err("wheel, observer or helper pin mismatch".into());
    }
    println!("observer_sha256={OBSERVER_PIN} helper_sha256={HELPER_PIN}");
    let pristine = replay.positive()?;
    if known_failure {
        return Ok(());
    }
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
    let restored = (|| -> Result<()> {
        replay.install(&original)?;
        if replay.positive()? != pristine {
            return Err("restored scores differ from pristine".into());
        }
        println!("Restored the published wheel and reproduced all pristine scores");
        Ok(())
    })();
    restore_report::join(controls, restored)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Run the workflow's own command with every program replaced by `true`, or one by `false`.
    #[test]
    fn a_failing_lane_fails_the_step_and_stops_no_other_lane() {
        use std::os::unix::fs::symlink;
        let workflow = include_str!("../../.github/workflows/pinned-claims.yml");
        let command = workflow
            .lines()
            .find_map(|line| line.trim().strip_prefix("run: ").filter(|run| run.contains("wheel-claims.mk")))
            .unwrap();
        let programs = [
            ("score-laws", "laws"),
            ("installed-gradient", "gradients"),
            ("walk-paths", "paths"),
            ("front-end-gradient", "paths"),
        ];
        let root = env::temp_dir().join(format!("wheel-lanes-{}", std::process::id()));
        for broken in [None, Some(programs[0]), Some(programs[1]), Some(programs[2]), Some(programs[3])] {
            let bin = root.join("verifier/target/debug");
            let published = root.join("temp/published");
            for dir in [&bin, &root.join("verifier/.github"), &root.join("observers"), &root.join("temp/env"), &published] {
                fs::create_dir_all(dir).unwrap();
            }
            fs::write(root.join("verifier/.github/wheel-claims.mk"), include_str!("../../.github/wheel-claims.mk")).unwrap();
            for version in [VERSION, KNOWN_FAILURE.0] {
                fs::write(published.join(format!("torchzimtohrli-{version}-py3-none-any.whl")), "").unwrap();
            }
            symlink("/bin/true", bin.join("uv")).unwrap();
            for (program, _) in programs {
                let fails = broken.is_some_and(|(name, _)| name == program);
                symlink(if fails { "/bin/false" } else { "/bin/true" }, bin.join(program)).unwrap();
            }
            let output = Command::new("bash")
                .args(["-ec", command])
                .current_dir(root.join("temp"))
                .env("PATH", format!("{}:{}", bin.display(), env::var("PATH").unwrap()))
                .env("GITHUB_WORKSPACE", &root)
                .env("RUNNER_TEMP", root.join("temp"))
                .env_remove("MAKEFLAGS")
                .env_remove("MAKELEVEL")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&output.stdout);
            assert_eq!(output.status.code(), Some(if broken.is_some() { 2 } else { 0 }), "{output:?}");
            for (program, lane) in programs {
                let passes = broken.is_none_or(|(_, failed)| failed != lane);
                assert_eq!(text.contains(&format!("lane {lane} passed")), passes, "{broken:?} {text}");
                let reached = broken != Some(("walk-paths", "paths")) || program != "front-end-gradient";
                assert_eq!(text.contains(&format!("/{program}\"")), reached, "{broken:?} {text}");
            }
            fs::remove_dir_all(&root).unwrap();
        }
    }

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
    fn a_later_release_cannot_keep_the_wrong_paths() {
        // Whether the second copy, the third copy and the lone pair take the wrong path.
        fn scores(wrong: [[bool; 3]; 3]) -> Value {
            let mut groups = json!({});
            for (pair, wrong) in TIED_PAIRS.iter().zip(wrong) {
                let [second, third, single] = wrong.map(|w| if w { pair.wrong } else { pair.google });
                groups[pair.name] = json!({
                    "rows": [[0.0, second, third], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    "reverse_first": [third, second, 0.0],
                    "single": single
                });
            }
            groups
        }
        let check = |version: &str, mut scores: Value| check_ties(version, &mut scores);
        let good = [[false; 3]; 3];
        let batch = [false, true, false];
        let alone = [false, true, true];
        for known in [[batch, alone, [false; 3]], [batch, [false; 3], alone]] {
            for version in WRONG_TIES {
                check(version, scores(known)).unwrap();
            }
            assert!(check("0.9.6", scores(known)).is_err());
        }
        check("0.9.6", scores(good)).unwrap();
        assert!(check("0.9.4", scores(good)).is_err());
        // One wrong score stops a fixed release, and is not a known failure of an affected one.
        for i in 0..3 {
            for j in 0..3 {
                let mut one = good;
                one[i][j] = true;
                assert!(check("0.9.6", scores(one)).is_err());
                assert!(check("0.9.4", scores(one)).is_err());
            }
        }
        let mut unknown = scores(good);
        unknown["tied_batch"]["single"] = json!(0.5);
        assert!(check("0.9.6", unknown).is_err());
        let mut missing = scores(good);
        missing.as_object_mut().unwrap().remove("tied_batch");
        assert!(check("0.9.6", missing).is_err());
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
        let mut scores = json!({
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
        for case in inputs::classified() {
            let rows = case.torch.iter();
            let rows = rows.map(|r| r.iter().map(|&n| f64::from(n) * inputs::STEP).collect());
            scores[case.name] = group(rows.collect());
        }
        check_scores(scores.clone()).unwrap();
        // One step is within the numerical budget but is no longer an exact zero.
        let mut broken = scores.clone();
        broken["gain_pair"]["rows"][1][0] = json!(inputs::STEP);
        assert!(check_scores(broken).is_err());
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
        // The range, permutation and lone-pair checks each need their own control.
        for (path, value) in [
            ("/control/rows/2/2", json!(1.5)),
            ("/control/rows/2/2", json!(-0.5)),
            ("/control/reverse_first/0", json!(0.5)),
            ("/control/single", json!(0.5)),
        ] {
            let mut broken = scores.clone();
            *broken.pointer_mut(path).unwrap() = value;
            let error = check_scores(broken).unwrap_err().to_string();
            assert!(error.starts_with("control shape, range"), "{path}: {error}");
        }
    }
}
