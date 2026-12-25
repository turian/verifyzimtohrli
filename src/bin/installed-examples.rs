//! Run the product's README blocks and CPU examples at its release tag on the installed
//! published wheel and reject three faulty wheels. We judge the examples' output here.
//! The README blocks only have to run, with their own assertions.
//!
//! The scripts are the subject, pinned by digest. We give them inputs only.
//! <https://github.com/turian/verifyzimtohrli/issues/460>

use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::{env, fs};

#[path = "../../verification/restore_report.rs"]
mod restore_report;
#[path = "../../verification/wheel_edit.rs"]
mod wheel_edit;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const VERSION: &str = "0.9.5";
const WHEEL_PIN: &str = "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645";
/// `verify_wheel.py`, which refuses files that differ from the wheel before it runs a script.
const HELPER_PIN: &str = "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";

/// Files of torchzimtohrli v0.9.5, commit 5d192ee0eb952347ec6b2514fb761290f69247a9.
const SOURCES: [(&str, &str); 7] = [
    (
        "README.md",
        "2cc75b4026840b3df1a0e6cb655eabface4318ca8446821afd998e50c877bc8c",
    ),
    (
        "examples/tensors.py",
        "c8f4eb547d4de2fb367ad524587c0193e6182de9796a9fa9738411cbd0bfc5bd",
    ),
    (
        "examples/evaluate.py",
        "4f213900458a1d1f27853c20a2ae8cb54cd9f917a87e2e168721d02fa0ee0ce6",
    ),
    (
        "examples/train.py",
        "6afccd77e488291582d2754d25fbf76ceeb30acf588373b4f1c5ee131232513b",
    ),
    (
        "examples/distributed_eval.py",
        "fe17229354d11c04276a58669d9a5ce5d9a815ba67dc1437826ba25bd111ed12",
    ),
    (
        "examples/batched_backward.py",
        "cdf9e83ee4a484a44eba2d6931d1547db9cb334fc7a6c80b91886af3ee10c05e",
    ),
    (
        "examples/score_wav.py",
        "85622f7d25cf6448dec6e2b3362fe03696ca46cb88ccad22583196410c4a1b11",
    ),
];

/// Each fault and the check that must reject it.
const FAULTS: [(&str, (&str, &str, &str), Check); 3] = [
    (
        "a score offset of 0.001",
        (
            "torchzimtohrli/functional.py",
            "return values.reshape(example_shape)",
            "return (values + 1e-3).reshape(example_shape)",
        ),
        Check::Tensors,
    ),
    // The example compares MOS only with the package's own curve, so it stays silent.
    (
        "a MOS curve 10% too shallow",
        (
            "torchzimtohrli/functional.py",
            "exp_neg = torch.exp((-_MOS_C) * distance.double())",
            "exp_neg = torch.exp((-0.9 * _MOS_C) * distance.double())",
        ),
        Check::Evaluate,
    ),
    // One rank never reduces, so only the two-rank run can show this.
    (
        "a count taken as the maximum across ranks",
        (
            "torchzimtohrli/metric.py",
            r#""total", default=torch.tensor(0, dtype=torch.int64), dist_reduce_fx="sum""#,
            r#""total", default=torch.tensor(0, dtype=torch.int64), dist_reduce_fx="max""#,
        ),
        Check::Distributed,
    ),
];

#[derive(Clone, Copy, Debug)]
enum Check {
    Readme,
    Tensors,
    Evaluate,
    Train,
    Distributed,
    Backward,
    Wav,
}

const CHECKS: [Check; 7] = [
    Check::Readme,
    Check::Tensors,
    Check::Evaluate,
    Check::Train,
    Check::Distributed,
    Check::Backward,
    Check::Wav,
];

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn require(holds: bool, what: &str) -> Result<()> {
    if holds { Ok(()) } else { Err(what.into()) }
}

/// The numbers on the only line that starts with `label`, as `[a, b]` or one word.
fn numbers(output: &str, label: &str) -> Result<Vec<f64>> {
    let mut lines = output.lines().filter_map(|line| line.strip_prefix(label));
    let (Some(rest), None) = (lines.next(), lines.next()) else {
        return Err(format!("expected one line starting with {label:?} in {output:?}").into());
    };
    rest.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|word| {
            let value: f64 = word.trim().parse()?;
            require(value.is_finite(), "a printed number is not finite")?;
            Ok(value)
        })
        .collect()
}

/// Google's approximate MOS curve, `cpp/zimt/mos.h` at bca3c9cd, restated here.
fn mos(distance: f64) -> f64 {
    const B: f64 = -6.799e-9;
    const C: f64 = 64.87;
    let e = (-C * distance).exp();
    1.0 + 4.0 * ((1.0 + B) * e) / (1.0 + B * e)
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

/// The README says the identical pair scored zero and the changed pair about 0.00151.
fn tensors(output: &str) -> Result<()> {
    let raw = numbers(output, "Raw distances")?;
    let mean = numbers(output, "Mean distance")?;
    require(
        raw.len() == 2 && raw[0] == 0.0 && close(raw[1], 0.00151, 5e-6),
        "tensors: the README's distances differ",
    )?;
    require(
        mean.len() == 1 && close(mean[0], raw[1] / 2.0, 1e-9),
        "tensors: the metric mean is not the mean of the two distances",
    )
}

fn evaluate(output: &str) -> Result<()> {
    let mean = numbers(output, "Stereo mean dissimilarity (preds, target):")?;
    let rms = numbers(output, "Stereo RMS dissimilarity (CLI/ODAQ):")?;
    let printed_mos = numbers(output, "Approximate MOS (1-5):")?;
    let batch = numbers(output, "Batch mean dissimilarity:")?;
    let metric = numbers(output, "Zimtohrli metric mean:")?;
    require(
        [&mean, &rms, &printed_mos].iter().all(|v| v.len() == 3),
        "evaluate: expected three pairs",
    )?;
    require(
        mean[0] == 0.0 && rms[0] == 0.0 && mean[1] > 0.0 && mean[2] > 0.0,
        "evaluate: the clean pair must score zero and the degraded pairs more",
    )?;
    for i in 0..3 {
        // Both printed to six places.
        require(rms[i] >= mean[i] - 1e-6, "evaluate: RMS below the mean")?;
        require(
            close(printed_mos[i], mos(mean[i]), 1e-3),
            "evaluate: MOS differs from Google's curve",
        )?;
    }
    let average = mean.iter().sum::<f64>() / 3.0;
    require(
        batch.len() == 1
            && metric.len() == 1
            && close(batch[0], average, 2e-6)
            && close(metric[0], average, 2e-6),
        "evaluate: a printed mean differs from the mean of the pairs",
    )
}

fn train(output: &str) -> Result<()> {
    let line = output
        .lines()
        .find(|line| line.starts_with("Initial Zimtohrli dissimilarity:"))
        .ok_or("train: missing result line")?;
    let words: Vec<f64> = line
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter_map(|word| word.parse().ok())
        .collect();
    let &[initial, initial_mos, last, last_mos, alpha] = words.as_slice() else {
        return Err(format!("train: unexpected line {line:?}").into());
    };
    require(
        last < initial && alpha < 0.4 && last >= 0.0,
        "train: six steps did not lower the dissimilarity",
    )?;
    require(
        close(initial_mos, mos(initial), 1e-3) && close(last_mos, mos(last), 1e-3),
        "train: MOS differs from Google's curve",
    )
}

fn distributed(two_ranks: &str, one_rank: &str) -> Result<()> {
    let two = numbers(two_ranks, "Distributed stereo Zimtohrli mean (2 ranks):")?;
    let one = numbers(one_rank, "Distributed stereo Zimtohrli mean (1 ranks):")?;
    require(
        two.len() == 1 && one.len() == 1 && two[0] > 0.0 && close(two[0], one[0], 1e-6),
        "distributed_eval: uneven shards on two ranks differ from one rank",
    )
}

/// Two batches: estimates at half level, then estimates equal to their targets.
fn backward(output: &str) -> Result<()> {
    let rows: Vec<Vec<f64>> = output
        .lines()
        .map(|line| line.split_whitespace().map(str::parse).collect())
        .collect::<std::result::Result<_, _>>()?;
    require(
        rows.len() == 2 && rows.iter().all(|r| r.len() == 4 && r[1] == 16.0),
        "batched_backward: expected two batches of 16 pairs",
    )?;
    require(
        rows[0][2] > 0.0 && rows[0][3] > 0.0 && rows[0][3].is_finite() && rows[1][2] == 0.0,
        "batched_backward: wrong mean or gradient",
    )
}

/// The left channel is unchanged and the right is halved.
fn wav(output: &str) -> Result<()> {
    let channels = numbers(output, "Channel distances")?;
    let mean = numbers(output, "Channel mean")?;
    require(
        channels.len() == 2 && channels[0] == 0.0 && channels[1] > 0.0,
        "score_wav: wrong channel distances",
    )?;
    require(
        mean.len() == 1 && close(mean[0], channels[1] / 2.0, 1e-7),
        "score_wav: the mean differs from the channels",
    )
}

/// The example must refuse a 44.1 kHz file for its rate, not for any other reason.
fn rate_refused(succeeded: bool, stderr: &str) -> Result<()> {
    require(
        !succeeded && stderr.contains("expected 48000 Hz"),
        "score_wav: a 44.1 kHz file was not refused for its rate",
    )
}

fn tone(index: usize, hertz: f64, level: f64) -> f64 {
    level * (std::f64::consts::TAU * hertz * index as f64 / 48_000.0).sin()
}

fn pcm16_wav(rate: u32, right_level: f64) -> Vec<u8> {
    let frames: usize = 1024;
    let data = (frames * 4) as u32;
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16_u32.to_le_bytes());
    for field in [1_u16, 2] {
        out.extend(field.to_le_bytes());
    }
    out.extend(rate.to_le_bytes());
    out.extend((rate * 4).to_le_bytes());
    for field in [4_u16, 16] {
        out.extend(field.to_le_bytes());
    }
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    for i in 0..frames {
        for value in [tone(i, 440.0, 0.4), tone(i, 660.0, right_level)] {
            out.extend(((value * 32_767.0) as i16).to_le_bytes());
        }
    }
    out
}

/// A NumPy `.npz` with float32 `preds` and `target` shaped [16, 2, 256].
fn npz(level: f64) -> Result<Vec<u8>> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, scale) in [("preds.npy", level), ("target.npy", 1.0)] {
        let mut header =
            "{'descr': '<f4', 'fortran_order': False, 'shape': (16, 2, 256), }".to_owned();
        while !(10 + header.len() + 1).is_multiple_of(64) {
            header.push(' ');
        }
        header.push('\n');
        zip.start_file(name, zip::write::SimpleFileOptions::default())?;
        zip.write_all(b"\x93NUMPY\x01\x00")?;
        zip.write_all(&u16::try_from(header.len())?.to_le_bytes())?;
        zip.write_all(header.as_bytes())?;
        for lane in 0..32 {
            for i in 0..256 {
                let value = tone(i, 440.0 + 10.0 * f64::from(lane), 0.4 * scale);
                zip.write_all(&(value as f32).to_le_bytes())?;
            }
        }
    }
    Ok(zip.finish()?.into_inner())
}

fn readme_blocks(readme: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut open: Option<String> = None;
    for line in readme.lines() {
        match &mut open {
            None if line == "```python" => open = Some(String::new()),
            Some(_) if line == "```" => blocks.extend(open.take()),
            Some(block) => {
                block.push_str(line);
                block.push('\n');
            }
            None => {}
        }
    }
    blocks
}

struct Runner {
    product: PathBuf,
    helper: PathBuf,
    python: PathBuf,
    wheel: PathBuf,
    work: PathBuf,
}

impl Runner {
    fn install(&self, bytes: &[u8]) -> Result<()> {
        fs::write(&self.wheel, bytes)?;
        let status = Command::new("uv")
            .args(["pip", "install", "--no-cache", "--no-index", "--no-deps"])
            .args(["--reinstall", "--python"])
            .arg(&self.python)
            .arg(&self.wheel)
            .status()?;
        require(status.success(), "failed wheel installation")
    }

    fn script(
        &self,
        pin: &str,
        script: &Path,
        args: &[&Path],
        vars: &[(&str, String)],
    ) -> Result<Output> {
        Ok(Command::new(&self.python)
            .arg("-IB")
            .arg(&self.helper)
            .arg(script)
            .args(args)
            .current_dir(&self.work)
            .env("ZIMT_WHEEL_SHA256", pin)
            .envs(vars.iter().map(|(k, v)| (*k, v.as_str())))
            .output()?)
    }

    fn output(
        &self,
        pin: &str,
        script: &Path,
        args: &[&Path],
        vars: &[(&str, String)],
    ) -> Result<String> {
        let output = self.script(pin, script, args, vars)?;
        let text = String::from_utf8(output.stdout)?;
        print!("{text}");
        if !output.status.success() {
            let error = String::from_utf8_lossy(&output.stderr);
            return Err(format!("{} failed {}: {error}", script.display(), output.status).into());
        }
        Ok(text)
    }

    fn example(&self, name: &str) -> PathBuf {
        self.product.join("examples").join(name)
    }

    fn check(&self, check: Check, pin: &str) -> Result<()> {
        println!("== {check:?} wheel_sha256={pin}");
        match check {
            Check::Readme => {
                let blocks = readme_blocks(&fs::read_to_string(self.product.join("README.md"))?);
                require(
                    blocks.len() == 2,
                    "expected two Python blocks in the README",
                )?;
                for (index, block) in blocks.iter().enumerate() {
                    let path = self.work.join(format!("readme{index}.py"));
                    fs::write(&path, block)?;
                    self.output(pin, &path, &[], &[])?;
                }
                Ok(())
            }
            Check::Tensors => tensors(&self.output(pin, &self.example("tensors.py"), &[], &[])?),
            Check::Evaluate => {
                evaluate(&self.output(pin, &self.example("evaluate.py"), &[], &[])?)
            }
            Check::Train => train(&self.output(pin, &self.example("train.py"), &[], &[])?),
            Check::Distributed => {
                let script = self.example("distributed_eval.py");
                let port = std::net::TcpListener::bind("127.0.0.1:0")?
                    .local_addr()?
                    .port();
                let vars = [
                    ("RANK", "0".to_owned()),
                    ("WORLD_SIZE", "1".to_owned()),
                    ("MASTER_ADDR", "127.0.0.1".to_owned()),
                    ("MASTER_PORT", port.to_string()),
                ];
                let one = self.output(pin, &script, &[], &vars)?;
                let two = self.output(pin, &script, &[], &[])?;
                // The example's two workers run without -B and leave bytecode in the
                // package, which the helper then refuses. Reinstall the same wheel.
                self.install(&fs::read(&self.wheel)?)?;
                distributed(&two, &one)
            }
            Check::Backward => {
                let (half, same) = (self.work.join("half.npz"), self.work.join("same.npz"));
                fs::write(&half, npz(0.5)?)?;
                fs::write(&same, npz(1.0)?)?;
                let script = self.example("batched_backward.py");
                backward(&self.output(pin, &script, &[&half, &same], &[])?)
            }
            Check::Wav => {
                let reference = self.work.join("reference.wav");
                let estimate = self.work.join("estimate.wav");
                let resampled = self.work.join("resampled.wav");
                fs::write(&reference, pcm16_wav(48_000, 0.4))?;
                fs::write(&estimate, pcm16_wav(48_000, 0.2))?;
                fs::write(&resampled, pcm16_wav(44_100, 0.4))?;
                let script = self.example("score_wav.py");
                wav(&self.output(pin, &script, &[&reference, &estimate], &[])?)?;
                let refused = self.script(pin, &script, &[&reference, &resampled], &[])?;
                rate_refused(
                    refused.status.success(),
                    &String::from_utf8_lossy(&refused.stderr),
                )
            }
        }
    }
}

fn run() -> Result<()> {
    let args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [product, helper] = args.as_slice() else {
        return Err("usage: installed-examples <torchzimtohrli v0.9.5> <verify_wheel.py>".into());
    };
    let venv = PathBuf::from(env::var_os("VIRTUAL_ENV").ok_or("missing VIRTUAL_ENV")?);
    let temp = PathBuf::from(env::var_os("RUNNER_TEMP").ok_or("missing RUNNER_TEMP")?);
    if !temp.is_absolute() || venv != temp.join("env") || venv.is_symlink() {
        return Err("requires the disposable runner venv".into());
    }
    for (file, pin) in SOURCES {
        require(
            sha256(&fs::read(product.join(file))?) == pin,
            &format!("{file} differs from torchzimtohrli v0.9.5"),
        )?;
    }
    require(
        sha256(&fs::read(helper)?) == HELPER_PIN,
        "helper pin mismatch",
    )?;
    let work = temp.join("examples-work");
    fs::create_dir_all(&work)?;
    let runner = Runner {
        product: product.clone(),
        helper: helper.clone(),
        python: venv.join("bin/python"),
        wheel: venv.join(format!("torchzimtohrli-{VERSION}-py3-none-any.whl")),
        work,
    };
    let original = fs::read(&runner.wheel)?;
    require(sha256(&original) == WHEEL_PIN, "wheel pin mismatch")?;
    for check in CHECKS {
        runner.check(check, WHEEL_PIN)?;
    }
    let controls = (|| -> Result<()> {
        for (name, edit, check) in FAULTS {
            let bytes = wheel_edit::rewrite(&original, WHEEL_PIN, VERSION, edit)?;
            runner.install(&bytes)?;
            match runner.check(check, &sha256(&bytes)) {
                // The script must run and our own check must be what rejects it.
                Err(error) if error.to_string().starts_with(prefix(check)) => {
                    println!("Rejected {name}: {error}");
                }
                other => return Err(format!("{name} was not rejected: {other:?}").into()),
            }
        }
        Ok(())
    })();
    // Always restore, even if a mutant failed to install or run.
    let restored = runner.install(&original).and_then(|()| {
        for check in CHECKS {
            runner.check(check, WHEEL_PIN)?;
        }
        println!("Restored the published wheel and passed every example again");
        Ok(())
    });
    restore_report::join(controls, restored)
}

/// How a rejection by our own check starts, unlike a script that crashed.
fn prefix(check: Check) -> &'static str {
    match check {
        Check::Tensors => "tensors:",
        Check::Evaluate => "evaluate:",
        Check::Train => "train:",
        Check::Distributed => "distributed_eval:",
        Check::Backward => "batched_backward:",
        Check::Wav => "score_wav:",
        Check::Readme => "README:",
    }
}

fn main() -> Result<()> {
    run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_planted_wrong_line_is_rejected() {
        let good = "Raw distances [0.0, 0.0015100000]\nMean distance 0.000755\n";
        tensors(good).unwrap();
        for (old, new) in [
            ("[0.0,", "[1e-9,"),
            ("0.0015100000", "0.0025100000"),
            ("0.000755", "0.000503"),
            ("Mean distance", "Mean"),
            ("0.000755", "nan"),
        ] {
            assert!(tensors(&good.replace(old, new)).is_err(), "{old} -> {new}");
        }

        let m = mos(0.01);
        let good = format!(
            "Stereo mean dissimilarity (preds, target): [0.0, 0.01, 0.01]\n\
             Stereo RMS dissimilarity (CLI/ODAQ):      [0.0, 0.01, 0.012]\n\
             Approximate MOS (1-5):                    [5.0, {m:.3}, {m:.3}]\n\
             Batch mean dissimilarity:                 0.006667\n\
             Zimtohrli metric mean:                    0.006667\n"
        );
        evaluate(&good).unwrap();
        for (old, new) in [
            ("[0.0, 0.01, 0.01]", "[0.001, 0.01, 0.01]"),
            ("0.012]", "0.009]"),
            ("[5.0,", "[4.9,"),
            (
                "metric mean:                    0.006667",
                "metric mean: 0.005000",
            ),
        ] {
            assert!(evaluate(&good.replace(old, new)).is_err(), "{old} -> {new}");
        }

        let line = |initial: f64, last: f64, alpha: f64| {
            format!(
                "Initial Zimtohrli dissimilarity: {initial:.6} (MOS ~{:.3}) -> Final: {last:.6} \
                 (MOS ~{:.3}, alpha={alpha:.4})\n",
                mos(initial),
                mos(last)
            )
        };
        train(&line(0.02, 0.01, 0.2)).unwrap();
        assert!(train(&line(0.01, 0.02, 0.2)).is_err());
        assert!(train(&line(0.02, 0.01, 0.5)).is_err());

        let mean = |ranks: u8, value: &str| {
            format!("Distributed stereo Zimtohrli mean ({ranks} ranks): {value}\n")
        };
        distributed(&mean(2, "0.004"), &mean(1, "0.004")).unwrap();
        assert!(distributed(&mean(2, "0.004"), &mean(1, "0.005")).is_err());

        backward("0 16 0.01 0.5\n1 16 0.0 0.0\n").unwrap();
        for bad in [
            "0 16 0.01 0.5\n",
            "0 15 0.01 0.5\n1 16 0.0 0.0\n",
            "0 16 0.01 0.0\n1 16 0.0 0.0\n",
            "0 16 0.01 0.5\n1 16 0.001 0.0\n",
        ] {
            assert!(backward(bad).is_err(), "{bad}");
        }

        let good = "Channel distances [0.0, 0.004]\nChannel mean 0.002\n";
        wav(good).unwrap();
        assert!(wav(&good.replace("[0.0,", "[0.004,")).is_err());
        assert!(wav(&good.replace("mean 0.002", "mean 0.004")).is_err());
    }

    #[test]
    fn only_a_refusal_for_the_rate_counts() {
        rate_refused(false, "ValueError: resampled.wav: expected 48000 Hz").unwrap();
        assert!(rate_refused(true, "expected 48000 Hz").is_err());
        assert!(rate_refused(false, "ValueError: /tmp/44100.wav: empty WAV file").is_err());
    }

    #[test]
    fn readme_blocks_keep_only_closed_python_fences() {
        let text = "a\n```python\nx\n```\n```sh\ny\n```\n```python\nz\n```\n```python\nopen\n";
        assert_eq!(readme_blocks(text), ["x\n", "z\n"]);
    }
}
