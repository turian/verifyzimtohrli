//! Resonator and energy inputs for the candidate. The native trace and every comparison stay on the host.
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_record;

const SAMPLES: usize = 565;
const CASES: [(&str, usize, f32); 5] = [
    ("silence", 0, 0.0),
    ("leading", 0, 1.0),
    ("delayed", 31, 1.0),
    ("negative", 31, -0.25),
    ("final", 564, 1.0),
];
const FIELDS: [&str; 11] = [
    "sample", "first", "last", "reso_fir", "linear_fir", "x_before", "y_before", "x_after",
    "y_after", "drive", "weight",
];
const DRIVE: usize = 9;
const PASS: &str = "PASS: CPU resonator, 5 cases x 565 samples x 7 operands x 2 schedules";

type Check<T> = Result<T, String>;
type Lanes = Vec<Vec<String>>;
type Frames = Vec<[Vec<String>; 2]>;

#[derive(Deserialize)]
struct Trace {
    fields: Vec<String>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    rows: Vec<Vec<Value>>,
    observed_energy: [Vec<String>; 2],
    observed_carry: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Schedule {
    reso_fir: Lanes,
    linear_fir: Lanes,
    x_after: Lanes,
    y_after: Lanes,
    drive: Lanes,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Energy {
    frames: Frames,
    carry: Lanes,
    split_frames: Vec<Frames>,
}

pub struct Native {
    sha256: String,
    trace: Trace,
}

fn float(word: &str) -> Check<f32> {
    if word.len() != 8 || !word.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err("binary32 word format".into());
    }
    let bits = u32::from_str_radix(word, 16).map_err(|_| "binary32 word format")?;
    Ok(f32::from_bits(bits))
}

fn word(value: f32) -> String {
    format!("{:08x}", value.to_bits())
}

fn sample(index: usize, gain: f32, t: usize) -> f32 {
    if t == index { gain } else { 0.0 }
}

/// Five impulses, each split two ways.
pub fn drive_recipe() -> Value {
    let waveforms: Vec<Vec<_>> = CASES
        .iter()
        .map(|&(_, index, gain)| {
            (0..SAMPLES)
                .map(|t| word(sample(index, gain, t)))
                .collect()
        })
        .collect();
    json!({"waveforms": waveforms, "widths": [[565], [1, 30, 1, 531, 1, 1]]})
}

impl Native {
    pub fn parse(raw: &[u8]) -> Check<Self> {
        let trace: Trace = parse_record(raw).map_err(|_| "native trace format")?;
        if trace.fields != FIELDS || trace.cases.len() != CASES.len() {
            return Err("native trace fields or cases".into());
        }
        let native = Self {
            sha256: to_hex(Sha256::digest(raw)),
            trace,
        };
        for (lane, (case, (id, index, gain))) in native.trace.cases.iter().zip(CASES).enumerate() {
            if case.id != id || case.rows.len() != SAMPLES {
                return Err("native trace case".into());
            }
            for (t, row) in case.rows.iter().enumerate() {
                if row.len() != FIELDS.len()
                    || row[0].as_u64() != Some(t as u64)
                    || float(native.word(lane, t, 1)?)? != sample(index, gain, t)
                {
                    return Err("native trace row".into());
                }
            }
        }
        Ok(native)
    }

    fn word(&self, lane: usize, t: usize, field: usize) -> Check<&str> {
        self.trace.cases[lane].rows[t]
            .get(field)
            .and_then(Value::as_str)
            .ok_or_else(|| "native trace row".into())
    }

    /// Compare all seven operands of both schedules. Zeros of either sign are equal here.
    pub fn check_drive(&self, raw: &[u8]) -> Check<()> {
        let schedules: [Schedule; 2] =
            parse_record(raw).map_err(|_| "resonator observation format")?;
        for (name, observed) in ["whole", "split"].into_iter().zip(&schedules) {
            for lanes in [
                &observed.reso_fir,
                &observed.linear_fir,
                &observed.x_after,
                &observed.y_after,
                &observed.drive,
            ] {
                if lanes.len() != CASES.len() || lanes.iter().any(|lane| lane.len() != SAMPLES) {
                    return Err(format!("{name} resonator observation shape"));
                }
            }
            for (lane, (id, ..)) in CASES.into_iter().enumerate() {
                for t in 0..SAMPLES {
                    let now = |lanes: &Lanes| float(&lanes[lane][t]);
                    let before = |lanes: &Lanes| {
                        if t == 0 {
                            Ok(0.0)
                        } else {
                            float(&lanes[lane][t - 1])
                        }
                    };
                    let actual = [
                        now(&observed.reso_fir)?,
                        now(&observed.linear_fir)?,
                        before(&observed.x_after)?,
                        before(&observed.y_after)?,
                        now(&observed.x_after)?,
                        now(&observed.y_after)?,
                        now(&observed.drive)?,
                    ];
                    for (field, value) in (3..).zip(actual) {
                        // Name the operand only. The native words stay private.
                        if value != float(self.word(lane, t, field)?)? {
                            return Err(format!("{name} {id} sample {t} {}", FIELDS[field]));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The native drives are the energy stage's inputs. Send them only after `check_drive`.
    pub fn energy_recipe(&self) -> Check<Value> {
        let drives = (0..CASES.len())
            .map(|lane| {
                (0..SAMPLES)
                    .map(|t| self.word(lane, t, DRIVE))
                    .collect::<Check<Vec<_>>>()
            })
            .collect::<Check<Vec<_>>>()?;
        let last: Vec<&str> = drives.iter().map(|lane| lane[SAMPLES - 1]).collect();
        // Give the delayed impulse the silent last sample. It must not reach either frame.
        let mut reset = last.clone();
        reset[2] = last[0];
        if float(reset[2])? == float(last[2])? {
            return Err("ineffective supplied drive reset".into());
        }
        Ok(json!({"drives": drives, "widths": [1, 30, 1, 531, 1], "tails": [reset, last]}))
    }

    /// Return the three summary lines and the private word export.
    pub fn check_energy(&self, raw: &[u8]) -> Check<(String, Vec<u8>)> {
        let observed: Energy = parse_record(raw).map_err(|_| "energy observation format")?;
        if observed.frames.len() != CASES.len() || observed.carry.len() != CASES.len() {
            return Err("energy observation shape".into());
        }
        if observed.split_frames.len() != 2
            || observed
                .split_frames
                .iter()
                .any(|frames| *frames != observed.frames)
        {
            return Err("split or reset energy frames differ".into());
        }
        let (mut frames, mut carry) = (Counts::default(), Counts::default());
        let mut cases = Vec::new();
        for ((case, pair), overlap) in self
            .trace
            .cases
            .iter()
            .zip(&observed.frames)
            .zip(&observed.carry)
        {
            for (native, torch) in case.observed_energy.iter().zip(pair) {
                frames.compare(native, torch)?;
            }
            carry.compare(&case.observed_carry, overlap)?;
            cases.push(json!({"id": case.id, "frames": pair, "carry": overlap}));
        }
        let export = json!({
            "schema": "torch-supplied-energy-v1", "filter_sha256": self.sha256, "cases": cases,
        });
        let export = export.to_string().into_bytes();
        let summary = json!({
            "frames": frames.total, "frames_different": frames.different,
            "frames_max_abs": frames.max_abs,
            "carry": carry.total, "carry_different": carry.different,
            "carry_max_abs": carry.max_abs,
        });
        let digest = to_hex(Sha256::digest(&export));
        let text = format!("{PASS}\nCPU_FRAME_ENERGY {summary}\nCPU_ENERGY_SHA256 {digest}\n");
        Ok((text, export))
    }
}

#[derive(Default)]
struct Counts {
    total: usize,
    different: usize,
    max_abs: f64,
}

impl Counts {
    fn compare(&mut self, native: &[String], torch: &[String]) -> Check<()> {
        if native.len() != 128 || torch.len() != 128 {
            return Err("energy band count".into());
        }
        for (a, b) in native.iter().zip(torch) {
            let (x, y) = (float(a)?, float(b)?);
            if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
                return Err("energy domain".into());
            }
            self.total += 1;
            self.different += usize::from(x.to_bits() != y.to_bits());
            self.max_abs = self.max_abs.max((f64::from(x) - f64::from(y)).abs());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every operand differs by case, sample and field. These are placeholders, not a filter.
    fn operand(lane: usize, t: usize, field: usize) -> f32 {
        (1 + field + 16 * t + 16 * SAMPLES * lane) as f32
    }

    fn native() -> Value {
        let cases: Vec<_> = CASES
            .into_iter()
            .enumerate()
            .map(|(lane, (id, index, gain))| {
                let rows: Vec<_> = (0..SAMPLES)
                    .map(|t| {
                        let mut row = vec![json!(t), json!(word(sample(index, gain, t)))];
                        row.push(json!(word(0.0)));
                        for field in 3..11 {
                            let value = match (field, t) {
                                (5 | 6, 0) => 0.0,
                                (5 | 6, _) => operand(lane, t - 1, field + 2),
                                _ => operand(lane, t, field),
                            };
                            row.push(json!(word(value)));
                        }
                        row
                    })
                    .collect();
                json!({
                    "id": id, "rows": rows,
                    "observed_energy": vec![vec!["3f123456"; 128]; 2],
                    "observed_carry": vec!["3e654321"; 128],
                })
            })
            .collect();
        json!({"fields": FIELDS, "cases": cases})
    }

    fn drives() -> Value {
        let lanes = |field: usize| -> Vec<Vec<String>> {
            (0..CASES.len())
                .map(|lane| {
                    (0..SAMPLES)
                        .map(|t| word(operand(lane, t, field)))
                        .collect()
                })
                .collect()
        };
        let schedule = json!({
            "reso_fir": lanes(3), "linear_fir": lanes(4), "x_after": lanes(7),
            "y_after": lanes(8), "drive": lanes(9),
        });
        json!([schedule, schedule])
    }

    fn parse(trace: &Value) -> Native {
        Native::parse(trace.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn candidate_recipes_hold_inputs_and_no_answers() {
        let trace = native();
        // A trace without field names is refused.
        let unnamed = json!([trace["fields"], trace["cases"]]).to_string();
        assert!(serde_json::from_str::<Trace>(&unnamed).is_ok());
        assert!(Native::parse(unnamed.as_bytes()).is_err());
        let native = parse(&trace);
        let keys = |recipe: &Value| -> Vec<String> {
            recipe.as_object().unwrap().keys().cloned().collect()
        };
        assert_eq!(keys(&drive_recipe()), ["waveforms", "widths"]);
        let energy = native.energy_recipe().unwrap();
        assert_eq!(keys(&energy), ["drives", "tails", "widths"]);
        assert_eq!(energy["drives"][4][564], word(operand(4, 564, DRIVE)));
        let text = energy.to_string();
        assert!(!text.contains("3f123456") && !text.contains("3e654321"));
    }

    #[test]
    fn one_wrong_operand_in_either_schedule_fails() {
        let native = parse(&native());
        let original = drives();
        native.check_drive(original.to_string().as_bytes()).unwrap();
        for (pointer, reason) in [
            ("/0/reso_fir/0/0", "whole silence sample 0 reso_fir"),
            ("/1/drive/4/564", "split final sample 564 drive"),
            ("/1/x_after/2/563", "split delayed sample 563 x_after"),
            ("/0/linear_fir/0/0", "whole silence sample 0 linear_fir"),
            ("/1/y_after/3/564", "split negative sample 564 y_after"),
        ] {
            let mut changed = original.clone();
            let slot = changed.pointer_mut(pointer).unwrap();
            let value = float(slot.as_str().unwrap()).unwrap();
            *slot = json!(word(value.next_up()));
            assert_eq!(
                native.check_drive(changed.to_string().as_bytes()).unwrap_err(),
                reason
            );
        }
        // Without names, nothing shows which operand each array holds.
        let names = ["reso_fir", "linear_fir", "x_after", "y_after", "drive"];
        let mut unnamed = original.clone();
        unnamed[1] = names
            .iter()
            .map(|name| original[1][*name].clone())
            .collect::<Value>();
        let unnamed = unnamed.to_string();
        assert!(serde_json::from_str::<[Schedule; 2]>(&unnamed).is_ok());
        assert_eq!(
            native.check_drive(unnamed.as_bytes()).unwrap_err(),
            "resonator observation format"
        );
        let mut short = original;
        short[1]["drive"][0].as_array_mut().unwrap().pop();
        assert!(native.check_drive(short.to_string().as_bytes()).is_err());
    }

    #[test]
    fn energy_counts_changed_words_and_rejects_split_differences() {
        let native = parse(&native());
        let frames = json!(vec![vec![vec!["3f123456"; 128]; 2]; 5]);
        let mut observed = json!({
            "frames": frames, "split_frames": [frames, frames],
            "carry": vec![vec!["3e654321"; 128]; 5],
        });
        let run = |observed: &Value| native.check_energy(observed.to_string().as_bytes());
        let summary = |text: &str| -> Value {
            let line = text.lines().nth(1).unwrap();
            serde_json::from_str(line.strip_prefix("CPU_FRAME_ENERGY ").unwrap()).unwrap()
        };
        let (text, export) = run(&observed).unwrap();
        assert_eq!(text.lines().count(), 3);
        assert!(text.ends_with(&format!("{}\n", to_hex(Sha256::digest(&export)))));
        assert_eq!(summary(&text)["frames"], 1280);
        assert_eq!(summary(&text)["carry_different"], 0);

        // The three energy arrays need their names too.
        let unnamed = json!([
            observed["frames"],
            observed["carry"],
            observed["split_frames"]
        ]);
        assert!(serde_json::from_value::<Energy>(unnamed.clone()).is_ok());
        assert_eq!(run(&unnamed).unwrap_err(), "energy observation format");

        observed["carry"][4][127] = json!("3e654322");
        assert_eq!(summary(&run(&observed).unwrap().0)["carry_different"], 1);
        observed["split_frames"][0][2][1][0] = json!("3f123457");
        assert_eq!(
            run(&observed).unwrap_err(),
            "split or reset energy frames differ"
        );
    }
}
