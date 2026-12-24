//! Does a finite distance from Google mean that the waveforms were usable?
//! <https://github.com/turian/verifyzimtohrli/issues/366>
//!
//! We score generated clips with one NaN, infinite or huge sample through the
//! pinned, unchanged `Analyze` and `Distance`. A control copy that refuses a
//! spectrogram holding a non-finite value must fail the recorded claim.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

#[path = "google_build.rs"]
mod google_build;
use google_build::{Build, Result};

const SAMPLES: usize = 48_000;

/// A triangle-wave note sequence with a changing level plus linear-congruential
/// noise. Every value is exact in binary32.
fn clip(noise: i32) -> Vec<f32> {
    const PERIODS: [usize; 10] = [96, 80, 64, 120, 48, 100, 72, 60, 90, 54];
    let mut state = 7_u32;
    (0..SAMPLES)
        .map(|n| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let note = n / 4_800;
            let period = PERIODS[note] as i32;
            let half = period / 2;
            let amplitude = 4_096 + 1_024 * (note as i32 % 4);
            let triangle = (2 * ((n as i32 % period) - half).abs() - half) * amplitude / half;
            let random = (state >> 16) as i32 - 32_768;
            (triangle + random * noise / 32_768) as f32 / 32_768.0
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Outcome {
    /// Exit 0 with a finite distance.
    Score(f32),
    /// The planted control refused the input.
    Refused,
    /// Exit 0 with a NaN or infinite distance.
    Nonfinite,
    /// Any other exit: an allocation failure, a signal or the timeout.
    Died,
}

fn score(program: &Path, reference: &Path, estimate: &Path) -> Result<Outcome> {
    // The DTW walk allocates without bound when it cannot move, so we cap it.
    let output = Command::new("prlimit")
        .arg("--as=1073741824")
        .args(["--core=0", "--", "timeout", "30"])
        .arg(program)
        .args([reference, estimate])
        .output()?;
    if output.status.code() == Some(3) {
        return Ok(Outcome::Refused);
    }
    if !output.status.success() {
        return Ok(Outcome::Died);
    }
    let text = String::from_utf8(output.stdout)?;
    let bits = text.split_whitespace().next().ok_or("no score")?;
    let value = f32::from_bits(u32::from_str_radix(bits, 16)?);
    Ok(if value.is_finite() { Outcome::Score(value) } else { Outcome::Nonfinite })
}

/// The control: refuse a spectrogram that holds a non-finite value.
fn refusing(source: &str) -> Result<String> {
    let from = "  RescaleToMatchEnergy(spectrogram_a, spectrogram_b);\n  std::vector<std::pair<size_t, size_t>> time_pairs;";
    if source.matches(from).count() != 1 {
        return Err("zimtohrli.cc no longer holds the expected Distance body".into());
    }
    let check = "  for (const Spectrogram* s : {&spectrogram_a, &spectrogram_b}) {\n    for (size_t i = 0; i < s->size(); ++i) {\n      if (!std::isfinite(s->values[i])) std::exit(3);\n    }\n  }\n";
    Ok(source.replacen(from, &format!("{check}{from}"), 1))
}

fn write(path: PathBuf, samples: &[f32]) -> Result<PathBuf> {
    fs::write(&path, samples.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
    Ok(path)
}

/// The recorded claim about one program: each case whose outcome differs from it.
fn faults(work: &Path, program: &Path, clips: &[Vec<f32>; 3]) -> Result<Vec<String>> {
    let reference = write(work.join("reference.f32"), &clips[0])?;
    let mut clean = [0.0; 2];
    for (i, path) in ["better.f32", "worse.f32"].into_iter().enumerate() {
        let estimate = write(work.join(path), &clips[i + 1])?;
        let Outcome::Score(value) = score(program, &reference, &estimate)? else {
            return Err(format!("{path}: no score for finite input").into());
        };
        println!("clean {path}: {value:.7}");
        clean[i] = value;
    }
    let [better, worse] = clean;
    if better >= worse {
        return Err("the noisier estimate no longer scores as worse".into());
    }
    let mut faults = Vec::new();
    for (label, value) in [
        ("NaN", f32::NAN),
        ("+Inf", f32::INFINITY),
        ("-Inf", f32::NEG_INFINITY),
        ("1e30", 1e30),
    ] {
        // Samples in the first frame, the fourth, the middle and the last.
        for at in [100, 2_000, 24_000, 47_900] {
            for side in ["estimate", "reference", "both"] {
                let mut inputs = [clips[0].clone(), clips[1].clone()];
                if side != "estimate" {
                    inputs[0][at] = value;
                }
                if side != "reference" {
                    inputs[1][at] = value;
                }
                let a = write(work.join("a.f32"), &inputs[0])?;
                let b = write(work.join("b.f32"), &inputs[1])?;
                let got = score(program, &a, &b)?;
                println!("{label} at {at} in {side}: {got:?}");
                // One non-finite input after the first frame: Google returns a score.
                let scores = !value.is_finite() && side != "both" && at >= 2_000;
                let held = match got {
                    Outcome::Score(d) => {
                        scores
                            // Halfway through, it still beats the clean, noisier estimate.
                            && (at != 24_000 || d < worse)
                            // In the last frame it is hardly told from the clean one.
                            && (at != 47_900 || (d - better).abs() < 1e-5)
                    }
                    Outcome::Died => !scores,
                    Outcome::Refused | Outcome::Nonfinite => false,
                };
                if !held {
                    faults.push(format!("{label} at {at} in {side}: {got:?}"));
                }
            }
        }
    }
    Ok(faults)
}

fn probe() -> Result {
    let build = Build::new("out-of-range")?;
    let work = build.work.clone();
    let source = work.join("google/cpp/zimt/zimtohrli.cc");
    let library = build.object(&source, "zimtohrli")?;
    let control_source = work.join("google/cpp/zimt/refusing.cc");
    fs::write(&control_source, refusing(&fs::read_to_string(&source)?)?)?;
    let control_library = build.object(&control_source, "refusing")?;
    let probe = Path::new("adapters/reference/cli/range_probe.cc");
    let pinned = build.program(probe, &library, "pinned")?;
    let control = build.program(probe, &control_library, "control")?;

    // A reference, then a better and a worse estimate of it.
    let clips = [clip(0), clip(64), clip(2_048)];
    println!("== pinned Google");
    let found = faults(&work, &pinned, &clips)?;
    found.iter().for_each(|fault| println!("FAULT {fault}"));
    println!("== planted control: refuses a non-finite spectrogram");
    let planted = faults(&work, &control, &clips)?;
    println!("control: {} cases differ from the recorded claim", planted.len());
    fs::remove_dir_all(&work)?;
    if !found.is_empty() {
        return Err("the recorded claim about pinned Google did not hold".into());
    }
    // The control differs exactly where pinned Google returned a score.
    if planted.iter().filter(|fault| fault.ends_with("Refused")).count() != planted.len()
        || planted.is_empty()
    {
        return Err("the planted control was not rejected by refusing".into());
    }
    println!("out-of-range: Google scored non-finite audio; the control was rejected");
    Ok(())
}

fn main() -> ExitCode {
    match probe() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("out-of-range: {error}");
            ExitCode::FAILURE
        }
    }
}
