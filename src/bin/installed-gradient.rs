//! Check the gradient an installed wheel returns, then two wheels with a cut gradient path.
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::{env, fs};
use verifyzimtohrli::gradient::{
    DirectionalScore, Error, Observation, PROTOCOL_ID, RecordedSweep, STEPS, Verdict, replay_probe,
    seeded_direction,
};
use verifyzimtohrli::json::parse_record;

#[path = "../../verification/restore_report.rs"]
mod restore_report;
#[path = "../../verification/wheel_edit.rs"]
mod wheel_edit;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const VERSION: &str = "0.9.5";
const WHEEL_PIN: &str = "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645";
const OBSERVER_PIN: &str = "77201aa3fd97a62a3f0153f94bb68365106ab9505d0a15a1ce39a279d85615b9";
const PROBE_PIN: &str = "e2cad592cf9c3b93ad4c03995dccd2337eaa2c88f0344f46c622dd454ece184d";
const HELPER_PIN: &str = "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";
const BLOCK: usize = 564;

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

struct Case {
    name: &'static str,
    reference: Vec<f32>,
    estimate: Vec<f32>,
    direction: Vec<f32>,
    expected: Verdict,
}

/// A stepped random-sign reference and a much quieter, slightly noisy estimate.
/// Every sample is a small multiple of 1/256, so both are exact in binary32.
fn pair(samples: usize) -> (Vec<f32>, Vec<f32>) {
    let reference: Vec<f32> = seeded_direction(samples, 0)
        .iter()
        .enumerate()
        .map(|(i, sign)| sign * (1 + (7 * (i / BLOCK) + 3) % 8) as f32 / 16.0)
        .collect();
    let estimate = reference
        .iter()
        .zip(seeded_direction(samples, 1))
        .map(|(r, noise)| r / 16.0 + noise / 256.0)
        .collect();
    (reference, estimate)
}

fn cases() -> Vec<Case> {
    let case = |name, samples, expected| {
        let (reference, estimate) = pair(samples);
        Case {
            name,
            reference,
            estimate,
            direction: seeded_direction(samples, 2),
            expected,
        }
    };
    let mut gain = case("gain", 5 * BLOCK, Verdict::Agreement);
    let peak = gain.estimate.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    // Cut to multiples of 1/1024 so that every small step is exact in binary32.
    gain.direction = gain
        .estimate
        .iter()
        .map(|v| (v / peak * 1024.0).trunc() / 1024.0)
        .collect();
    // Only the first block moves, so later frames respond through carried state.
    let mut carried = case("carried", 5 * BLOCK, Verdict::Agreement);
    carried.direction[BLOCK..].fill(0.0);
    let signs = case("signs", 10 * BLOCK, Verdict::Agreement);
    // The alignment path changes at some of the larger steps, so the sweep is not one branch.
    let changed = case("changed", 1137, Verdict::BranchUnstable);
    // Every entry of a silent estimate ties for its maximum.
    let mut silent = case("silent", 1137, Verdict::BranchUnstable);
    silent.estimate.fill(0.0);
    vec![gain, carried, signs, changed, silent]
}

fn offsets() -> impl Iterator<Item = f32> {
    std::iter::once(0.0).chain(STEPS.into_iter().flat_map(|h| [-h, h]))
}

fn recipe(cases: &[Case]) -> Vec<u8> {
    let cases: BTreeMap<_, _> = cases
        .iter()
        .map(|c| {
            let estimates: Vec<_> = offsets()
                .map(|h| {
                    let moved = c.estimate.iter().zip(&c.direction).map(|(v, d)| v + h * d);
                    bits(&moved.collect::<Vec<_>>())
                })
                .collect();
            let words = json!({"reference_bits": bits(&c.reference), "estimate_bits": estimates});
            (c.name, words)
        })
        .collect();
    json!({ "cases": cases }).to_string().into_bytes()
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    estimate_sha256: String,
    observation: Observation,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    reference_sha256: String,
    gradient_sha256: String,
    gradient_bits: Vec<u32>,
    gradient_call: Observation,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    input_sha256: String,
    torch: String,
    python: String,
    machine: String,
    cpu_dispatch: String,
    settings: Value,
    observed: Vec<String>,
    recomputed: Vec<String>,
    cases: BTreeMap<String, Record>,
}

fn same(a: &Observation, b: &Observation) -> bool {
    a.distance.to_bits() == b.distance.to_bits() && a.branch == b.branch && a.margin == b.margin
}

/// Recompute every slope, projection and tolerance from our inputs and the recorded gradient.
fn judge(case: &Case, record: &Record) -> std::result::Result<(Verdict, String), Error> {
    let gradient: Vec<f32> = record
        .gradient_bits
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect();
    if record.rows.len() != 1 + 2 * STEPS.len() {
        return Err(Error::SweepInventory);
    }
    if !same(&record.gradient_call, &record.rows[0].observation) {
        return Err(Error::InvalidTrace);
    }
    let sweep = RecordedSweep {
        protocol: PROTOCOL_ID.into(),
        reference_sha256: record.reference_sha256.clone(),
        direction_sha256: sha256(&bytes(&case.direction)),
        gradient_sha256: record.gradient_sha256.clone(),
        rows: offsets()
            .zip(&record.rows)
            .map(|(offset, row)| DirectionalScore {
                offset,
                estimate_sha256: row.estimate_sha256.clone(),
                observation: row.observation.clone(),
            })
            .collect(),
    };
    let probe = replay_probe(
        &case.reference,
        &case.estimate,
        &case.direction,
        &gradient,
        true,
        &sweep,
    )?;
    let fine = probe.differences.last().ok_or(Error::SweepInventory)?;
    let detail = format!(
        "slope {:.6} gradient {:.6} allowance {:.6}",
        fine.slope, fine.projection, fine.budget
    );
    Ok((probe.verdict, detail))
}

fn check(cases: &[Case], report: &Report) -> Result<()> {
    if report.cases.len() != cases.len() {
        return Err("unexpected case inventory".into());
    }
    for case in cases {
        let record = report.cases.get(case.name).ok_or("missing case")?;
        let (verdict, detail) = judge(case, record).map_err(|e| format!("{}: {e:?}", case.name))?;
        println!("{} {verdict:?} {detail}", case.name);
        if verdict != case.expected {
            return Err(format!("{}: expected {:?}", case.name, case.expected).into());
        }
        if verdict == Verdict::Agreement {
            corrupted_gradients(case, record)?;
        }
    }
    Ok(())
}

/// Reversing or erasing the gradient must fail on the numbers, not on a stale digest.
fn corrupted_gradients(case: &Case, record: &Record) -> Result<()> {
    let sign = 1_u32 << 31;
    let reversed: Vec<u32> = record.gradient_bits.iter().map(|w| w ^ sign).collect();
    for (name, words) in [("reversed", reversed), ("zero", vec![0; case.estimate.len()])] {
        let mut wrong = record.clone();
        wrong.gradient_bits = words;
        if judge(case, &wrong).err() != Some(Error::GradientDigest) {
            return Err(format!("{}: accepted a stale gradient digest", case.name).into());
        }
        let raw: Vec<u8> = wrong
            .gradient_bits
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        wrong.gradient_sha256 = sha256(&raw);
        let verdict = judge(case, &wrong).map(|v| v.0);
        if verdict != Ok(Verdict::Mismatch) {
            return Err(format!("{}: {name} gradient gave {verdict:?}", case.name).into());
        }
    }
    Ok(())
}

struct Fault {
    name: &'static str,
    edit: (&'static str, &'static str, &'static str),
    caught_by: &'static [&'static str],
}

const FAULTS: [Fault; 2] = [
    Fault {
        name: "detached loudness scale",
        edit: (
            "torchzimtohrli/_perceptual.py",
            "own = torch.where(active[:, None], maxima, 1.0).double()",
            "own = torch.where(active[:, None], maxima.detach(), 1.0).double()",
        ),
        caught_by: &["gain"],
    },
    Fault {
        name: "detached carried state",
        edit: (
            "torchzimtohrli/_filterbank.py",
            "        completed, state = _process(chunk, state, coeff)\n",
            "        completed, state = _process(chunk, state, coeff)\n        state = _State(*(v.detach() if isinstance(v, Tensor) else v for v in state))\n",
        ),
        caught_by: &["gain", "carried", "signs"],
    },
];

/// A cut gradient path must leave every forward result alone and change the verdict.
fn check_fault(cases: &[Case], pristine: &Report, faulty: &Report, fault: &Fault) -> Result<()> {
    for case in cases {
        let good = pristine.cases.get(case.name).ok_or("missing case")?;
        let bad = faulty.cases.get(case.name).ok_or("missing case")?;
        let forward = good.rows.len() == bad.rows.len()
            && good.rows.iter().zip(&bad.rows).all(|(a, b)| {
                a.estimate_sha256 == b.estimate_sha256 && same(&a.observation, &b.observation)
            });
        if !forward {
            return Err(format!("{} changed a forward result", fault.name).into());
        }
        let (verdict, detail) = judge(case, bad).map_err(|e| format!("{}: {e:?}", case.name))?;
        println!("{}: {} {verdict:?} {detail}", fault.name, case.name);
        if fault.caught_by.contains(&case.name) && verdict != Verdict::Mismatch {
            return Err(format!("{} escaped {}", fault.name, case.name).into());
        }
    }
    Ok(())
}

struct Replay {
    wheel: PathBuf,
    python: PathBuf,
    observer: PathBuf,
    helper: PathBuf,
    raw: Vec<u8>,
}

impl Replay {
    fn install(&self, wheel: &[u8]) -> Result<()> {
        fs::write(&self.wheel, wheel)?;
        let status = Command::new("uv")
            .args(["pip", "install", "--no-cache", "--no-index", "--no-deps"])
            .args(["--reinstall", "--python"])
            .arg(&self.python)
            .arg(&self.wheel)
            .status()?;
        if !status.success() {
            return Err(format!("failed wheel installation {status}").into());
        }
        Ok(())
    }

    fn observe(&self, pin: &str) -> Result<Report> {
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
            .write_all(&self.raw)?;
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(format!("wheel provenance or observation failed {}", output.status).into());
        }
        let report: Report = parse_record(&output.stdout)?;
        if report.input_sha256 != sha256(&self.raw) {
            return Err("the observer read different inputs".into());
        }
        println!(
            "wheel_sha256={pin} torch={} python={} machine={} dispatch={} settings={}",
            report.torch, report.python, report.machine, report.cpu_dispatch, report.settings
        );
        println!(
            "from the public call {:?}, recomputed from its operands {:?}",
            report.observed, report.recomputed
        );
        Ok(report)
    }
}

fn main() -> Result<()> {
    let tools = PathBuf::from(env::args_os().nth(1).ok_or("expected observer tools directory")?);
    let venv = PathBuf::from(env::var_os("VIRTUAL_ENV").ok_or("missing VIRTUAL_ENV")?);
    let temp = PathBuf::from(env::var_os("RUNNER_TEMP").ok_or("missing RUNNER_TEMP")?);
    if !temp.is_absolute() || venv != temp.join("env") || venv.is_symlink() {
        return Err("requires the disposable runner venv".into());
    }
    let cases = cases();
    let replay = Replay {
        wheel: venv.join(format!("torchzimtohrli-{VERSION}-py3-none-any.whl")),
        python: venv.join("bin/python"),
        observer: tools.join("verification/observe_gradient.py"),
        helper: tools.join("verification/verify_wheel.py"),
        raw: recipe(&cases),
    };
    let original = fs::read(&replay.wheel)?;
    if sha256(&original) != WHEEL_PIN
        || sha256(&fs::read(&replay.observer)?) != OBSERVER_PIN
        || sha256(&fs::read(tools.join("probe_gradients.py"))?) != PROBE_PIN
        || sha256(&fs::read(&replay.helper)?) != HELPER_PIN
    {
        return Err("wheel, observer, probe or helper pin mismatch".into());
    }
    let pristine = replay.observe(WHEEL_PIN)?;
    check(&cases, &pristine)?;
    let controls = (|| -> Result<()> {
        for fault in &FAULTS {
            let wheel = wheel_edit::rewrite(&original, WHEEL_PIN, VERSION, fault.edit)?;
            replay.install(&wheel)?;
            let faulty = replay.observe(&sha256(&wheel))?;
            check_fault(&cases, &pristine, &faulty, fault)?;
        }
        Ok(())
    })();
    // Always restore, even if a mutant failed to install or observe.
    let restored = (|| -> Result<()> {
        replay.install(&original)?;
        check(&cases, &replay.observe(WHEEL_PIN)?)?;
        println!("Restored the published wheel and reproduced its verdicts");
        Ok(())
    })();
    restore_report::join(controls, restored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs_are_the_intended_exact_waveforms() {
        let (reference, estimate) = pair(BLOCK + 1);
        // The first block has amplitude 4/16 and the second has 3/16.
        assert_eq!(reference[0].abs(), 0.25);
        assert_eq!(reference[BLOCK].abs(), 0.1875);
        for (r, x) in reference.iter().zip(&estimate) {
            assert_eq!((x - r / 16.0).abs(), 1.0 / 256.0);
        }
        for case in cases() {
            assert_eq!(case.reference.len(), case.direction.len());
            assert!(case.direction.iter().any(|v| v.abs() == 1.0));
        }
    }

    #[test]
    fn a_fault_that_escapes_or_moves_a_score_is_reported() {
        let case = cases().remove(0);
        let observation: Observation = serde_json::from_value(json!({
            "distance_bits": 0.5_f32.to_bits(), "margin": 1.0,
            "branch": {
                "frames": [1, 1], "bands": 1, "maxima": [0, 0],
                "scale": "unscaled", "path": [[0, 0]], "nonlinear": [1]
            }
        }))
        .unwrap();
        let digests: Vec<String> = offsets()
            .map(|h| {
                let moved = case.estimate.iter().zip(&case.direction);
                sha256(&bytes(&moved.map(|(v, d)| v + h * d).collect::<Vec<_>>()))
            })
            .collect();
        let gradient = vec![0; case.estimate.len()];
        let report = |distance: f32| {
            let mut rows: Vec<Row> = digests
                .iter()
                .map(|digest| Row {
                    estimate_sha256: digest.clone(),
                    observation: observation.clone(),
                })
                .collect();
            rows[8].observation.distance = distance;
            let record = Record {
                reference_sha256: sha256(&bytes(&case.reference)),
                gradient_sha256: sha256(&vec![0; 4 * gradient.len()]),
                gradient_bits: gradient.clone(),
                gradient_call: observation.clone(),
                rows,
            };
            Report {
                input_sha256: String::new(),
                torch: String::new(),
                python: String::new(),
                machine: String::new(),
                cpu_dispatch: String::new(),
                settings: Value::Null,
                observed: vec![],
                recomputed: vec![],
                cases: BTreeMap::from([(case.name.to_string(), record)]),
            }
        };
        let cases = std::slice::from_ref(&case);
        let flat = report(0.5);
        let escaped = check_fault(cases, &flat, &report(0.5), &FAULTS[0]).unwrap_err();
        assert!(escaped.to_string().contains("escaped gain"));
        let moved = check_fault(cases, &flat, &report(0.75), &FAULTS[0]).unwrap_err();
        assert!(moved.to_string().contains("changed a forward result"));
    }

    // The hosted run only shows that a good wheel passes. A small linear score,
    // D(x) = 1/2 - x[0] + x[1]/2, shows that each part of the check can also fail.
    #[test]
    fn a_wrong_gradient_or_record_fails_the_wheel_check() {
        let case = || Case {
            name: "linear",
            reference: vec![0.25; 2],
            estimate: vec![0.25, 0.5],
            direction: vec![1.0, 0.0],
            expected: Verdict::Agreement,
        };
        let record = |gradient: [f32; 2], slope: f32| {
            let observe = |h: f32| -> Observation {
                serde_json::from_value(json!({
                    "distance_bits": (0.5 + slope * h).to_bits(), "margin": 1.0,
                    "branch": {
                        "frames": [1, 1], "bands": 1, "maxima": [0, 0],
                        "scale": "unscaled", "path": [[0, 0]], "nonlinear": [1]
                    }
                }))
                .unwrap()
            };
            Record {
                reference_sha256: sha256(&bytes(&case().reference)),
                gradient_sha256: sha256(&bytes(&gradient)),
                gradient_bits: bits(&gradient),
                gradient_call: observe(0.0),
                rows: offsets()
                    .map(|h| Row {
                        estimate_sha256: sha256(&bytes(&[0.25 + h, 0.5])),
                        observation: observe(h),
                    })
                    .collect(),
            }
        };
        let run = |records: Vec<(&str, Record)>| {
            let report = Report {
                input_sha256: String::new(),
                torch: String::new(),
                python: String::new(),
                machine: String::new(),
                cpu_dispatch: String::new(),
                settings: Value::Null,
                observed: vec![],
                recomputed: vec![],
                cases: records.into_iter().map(|(n, r)| (n.into(), r)).collect(),
            };
            check(&[case()], &report).map_err(|e| e.to_string())
        };
        // The moving component is negative, so making every sign negative keeps its slope.
        // Only a true reversal is a mismatch.
        let good = || record([-1.0, 0.5], -1.0);
        assert_eq!(run(vec![("linear", good())]), Ok(()));

        let wrong = run(vec![("linear", record([-0.5, 0.5], -1.0))]);
        assert_eq!(wrong, Err("linear: expected Agreement".into()));
        let mut stale_call = good();
        stale_call.gradient_call.distance = 0.25;
        assert_eq!(run(vec![("linear", stale_call)]), Err("linear: InvalidTrace".into()));
        let mut short = good();
        short.rows.pop();
        assert_eq!(run(vec![("linear", short)]), Err("linear: SweepInventory".into()));
        // Pairing rows with offsets would silently drop this one.
        let mut long = good();
        long.rows.push(long.rows[0].clone());
        assert_eq!(run(vec![("linear", long)]), Err("linear: SweepInventory".into()));
        assert_eq!(run(vec![("other", good())]), Err("missing case".into()));
        let extra = run(vec![("linear", good()), ("other", good())]);
        assert_eq!(extra, Err("unexpected case inventory".into()));

        // With a flat score, reversing the gradient cannot produce a mismatch.
        let escaped = corrupted_gradients(&case(), &record([-1.0, 0.5], 0.0)).unwrap_err();
        assert!(escaped.to_string().contains("reversed gradient gave Ok(Unresolved)"));
    }
}
