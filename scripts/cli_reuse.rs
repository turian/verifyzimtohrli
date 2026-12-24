//! Does Google's `compare` command score each estimate as it would alone?
//!
//! We build the pinned, unchanged `compare.cc` and `zimtohrli.cc`, with small
//! stand-ins for flag parsing and audio loading, and run it on generated clips.
//! The pinned command fails twice: without `--per_channel` it prints each of N
//! scores N times, and it scores later estimates against a reference that an
//! earlier comparison rescaled. A copy with both mistakes repaired must pass.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

#[path = "google_build.rs"]
mod google_build;
use google_build::{Build, Result, run};

const SAMPLES: usize = 9_600;

/// Triangle wave plus linear-congruential noise. Both are exact in binary32, so
/// another implementation can build the same samples.
fn clip(period: u32, amplitude: i32, noise: i32, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..SAMPLES as u32)
        .map(|n| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let phase = (n % period) as i32;
            let half = period as i32 / 2;
            let triangle = (2 * (phase - half).abs() - half) * amplitude / half;
            let random = (state >> 16) as i32 - 32_768;
            (triangle + random * noise / 32_768) as f32 / 32_768.0
        })
        .collect()
}

/// `repair` undoes the two mistakes, for the control.
fn repair(source: &str) -> Result<String> {
    let mut text = source.to_owned();
    for (from, to) in [
        (
            "for (int file_b_index = 0; file_b_index < file_b_vector.size();\n           ++file_b_index) {\n        std::cout",
            "for (int once = 0; once < 1; ++once) {\n        std::cout",
        ),
        (
            "z.Distance(file_a_spectrograms[channel_index], *spectrogram_b);",
            "[&] { Spectrogram fresh = z.Analyze(channels_a[channel_index]);\n             return z.Distance(fresh, *spectrogram_b); }();",
        ),
    ] {
        if text.matches(from).count() != 1 {
            return Err(format!("compare.cc no longer holds exactly one {from:?}").into());
        }
        text = text.replace(from, to);
    }
    Ok(text)
}

/// Every way the command's output differs from scoring each estimate alone.
fn faults(program: &Path, clips: &[(&str, PathBuf)], per_channel: bool) -> Result<Vec<String>> {
    let score = |estimates: &[usize]| -> Result<Vec<String>> {
        let paths: Vec<_> = estimates
            .iter()
            .map(|&i| clips[i].1.display().to_string())
            .collect();
        let out = run(Command::new(program)
            .arg(format!("--path_a={}", clips[0].1.display()))
            .arg(format!("--path_b={}", paths.join(",")))
            .arg("--output_zimtohrli_distance=true")
            .arg(format!("--per_channel={per_channel}")))?;
        let names: Vec<_> = estimates.iter().map(|&i| clips[i].0).collect();
        println!("per_channel={per_channel} reference=A estimates={names:?} lines={:?}", out.lines().collect::<Vec<_>>());
        Ok(out.lines().map(str::to_owned).collect())
    };
    let (a, b, c) = (0, 1, 2);
    let mut alone = Vec::new();
    for estimate in [a, b, c] {
        let lines = score(&[estimate])?;
        let [line] = &lines[..] else {
            return Err(format!("one estimate gave {lines:?}").into());
        };
        alone.push(line.clone());
    }
    let mut faults = Vec::new();
    for order in [[b, c], [c, b], [b, a]] {
        let lines = score(&order)?;
        if lines.len() != order.len() {
            faults.push(format!("{} estimates gave {} lines", order.len(), lines.len()));
        }
        // With N lines for each estimate, estimate k starts at line k * N.
        let block = lines.len() / order.len();
        for (k, &estimate) in order.iter().enumerate() {
            let line = lines.get(k * block).ok_or("missing line")?;
            if *line != alone[estimate] {
                faults.push(format!(
                    "{} after {}: {line}, alone {}",
                    clips[estimate].0,
                    if k == 0 { "nothing" } else { clips[order[0]].0 },
                    alone[estimate]
                ));
            }
        }
    }
    Ok(faults)
}

fn probe() -> Result {
    let build = Build::new("cli-reuse")?;
    let work = build.work.clone();
    let library = build.object(&work.join("google/cpp/zimt/zimtohrli.cc"), "zimtohrli")?;

    let original = work.join("google/cpp/zimt/compare.cc");
    let repaired = work.join("repaired_compare.cc");
    fs::write(&repaired, repair(&fs::read_to_string(&original)?)?)?;
    let compare = build.program(&original, &library, "compare")?;
    let control = build.program(&repaired, &library, "repaired_compare")?;
    let lifetime = build.program(Path::new("adapters/reference/cli/probe.cc"), &library, "probe")?;

    // A: reference. B: the same tone 24 dB down with noise. C: 6 dB down.
    let mut clips = Vec::new();
    for (name, samples) in [
        ("A", clip(96, 16_384, 0, 1)),
        ("B", clip(96, 1_024, 512, 2)),
        ("C", clip(80, 8_192, 1_024, 3)),
    ] {
        let path = work.join(format!("{name}.f32"));
        fs::write(&path, samples.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
        clips.push((name, path));
    }
    for order in [[1, 2], [2, 1], [1, 0]] {
        println!("lifetime reference=A estimates={:?}", order.map(|i| clips[i].0));
        print!(
            "{}",
            run(Command::new(&lifetime).arg(&clips[0].1).args(order.map(|i| &clips[i].1)))?
        );
    }

    let mut failed = false;
    for per_channel in [false, true] {
        println!("== pinned compare.cc, per_channel={per_channel}");
        let found = faults(&compare, &clips, per_channel)?;
        found.iter().for_each(|fault| println!("FAULT {fault}"));
        let duplicated = found.iter().any(|fault| fault.ends_with("4 lines"));
        let changed = found.iter().any(|fault| fault.contains(" after B: "));
        // Only the channel-folding path repeats lines; both paths reuse A.
        failed |= duplicated == per_channel || !changed;
        println!("== repaired control, per_channel={per_channel}");
        let found = faults(&control, &clips, per_channel)?;
        found.iter().for_each(|fault| println!("FAULT {fault}"));
        failed |= !found.is_empty();
    }
    fs::remove_dir_all(&work)?;
    if failed {
        return Err("the recorded claim about compare.cc did not hold".into());
    }
    println!("cli-reuse: reproduced both mistakes; the repaired control has neither");
    Ok(())
}

fn main() -> ExitCode {
    match probe() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("cli-reuse: {error}");
            ExitCode::FAILURE
        }
    }
}
