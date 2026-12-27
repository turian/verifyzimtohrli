//! Does Google's `compare` command score each estimate as it would alone?
//!
//! We build the pinned, unchanged `compare.cc` and `zimtohrli.cc`, with small
//! stand-ins for flag parsing and audio loading, and run it on generated clips.
//! The pinned command fails twice: without `--per_channel` it prints each of N
//! scores N times, and it scores later estimates against a reference that an
//! earlier comparison rescaled. A copy with both mistakes repaired must pass.
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

/// The downloads and compiler flags of the reference build.
const PINS: &str = include_str!("../adapters/reference/pins.json");
const SAMPLES: usize = 9_600;

fn pin(name: &str) -> Result<(&'static str, &'static str)> {
    let start = PINS.find(&format!("\"{name}\": {{")).ok_or("missing pin")?;
    let field = |key: &str| -> Result<&'static str> {
        let rest = &PINS[start..];
        let at = rest.find(&format!("\"{key}\": \"")).ok_or("missing pin field")?;
        let value = &rest[at + key.len() + 5..];
        Ok(&value[..value.find('"').ok_or("unterminated pin")?])
    };
    Ok((field("url")?, field("sha256")?))
}

fn run(command: &mut Command) -> Result<String> {
    let output = command.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{command:?} failed with {}: {stderr}", output.status).into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

fn fetch(name: &str, into: &Path) -> Result {
    let (url, sha256) = pin(name)?;
    // A worker without access to GitHub can hold NAME.tar.gz in ZIMT_ARCHIVES.
    let archive = match std::env::var_os("ZIMT_ARCHIVES").filter(|dir| !dir.is_empty()) {
        Some(dir) => Path::new(&dir).join(format!("{name}.tar.gz")),
        None => {
            let archive = into.with_extension("tar.gz");
            run(Command::new("curl")
                .args(["-q", "--proto", "=https", "--proto-redir", "=https", "--tlsv1.2"])
                .args(["-fsSL", "--retry", "7", "--retry-max-time", "180", "-o"])
                .arg(&archive)
                .arg(url))?;
            archive
        }
    };
    let digest = run(Command::new("sha256sum").arg(&archive))?;
    if digest.split_whitespace().next() != Some(sha256) {
        return Err(format!("SHA-256 mismatch for {url}: {digest}").into());
    }
    fs::create_dir(into)?;
    run(Command::new("tar")
        .arg("-xzf")
        .arg(&archive)
        .args(["--no-same-owner", "--strip-components=1", "-C"])
        .arg(into))?;
    Ok(())
}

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

struct Build {
    work: PathBuf,
    objects: Vec<PathBuf>,
}

impl Build {
    fn compiler(&self) -> Result<Command> {
        let at = PINS.find("\"cxxflags\": \"").ok_or("missing cxxflags")? + 13;
        let flags = &PINS[at..at + PINS[at..].find('"').ok_or("unterminated flags")?];
        let mut command = Command::new("g++");
        command.arg("-std=c++20").args(flags.split_whitespace());
        command
            .arg("-I")
            .arg(Path::new("adapters/reference/cli/include").canonicalize()?);
        command.arg("-I").arg(self.work.join("google/cpp"));
        command.arg("-I").arg(self.work.join("highway"));
        Ok(command)
    }

    fn program(&self, source: &Path, name: &str) -> Result<PathBuf> {
        let program = self.work.join(name);
        run(self.compiler()?.arg(source).args(&self.objects).arg("-o").arg(&program))?;
        Ok(program)
    }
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
    fs::create_dir_all("target")?;
    let work = Path::new("target")
        .canonicalize()?
        .join(format!("cli-reuse-{}", std::process::id()));
    fs::create_dir(&work)?;
    fetch("google", &work.join("google"))?;
    fetch("highway", &work.join("highway"))?;

    let mut build = Build { work: work.clone(), objects: Vec::new() };
    let highway = [
        "abort", "aligned_allocator", "nanobenchmark", "per_target", "perf_counters", "print",
        "profiler", "stats", "targets", "timer",
    ];
    let sources = highway
        .iter()
        .map(|name| work.join(format!("highway/hwy/{name}.cc")))
        .chain([work.join("google/cpp/zimt/zimtohrli.cc")]);
    for source in sources {
        let object = work.join(source.with_extension("o").file_name().ok_or("no name")?);
        run(build.compiler()?.arg("-c").arg(&source).arg("-o").arg(&object))?;
        build.objects.push(object);
    }

    let original = work.join("google/cpp/zimt/compare.cc");
    let repaired = work.join("repaired_compare.cc");
    fs::write(&repaired, repair(&fs::read_to_string(&original)?)?)?;
    let compare = build.program(&original, "compare")?;
    let control = build.program(&repaired, "repaired_compare")?;
    let lifetime = build.program(Path::new("adapters/reference/cli/probe.cc"), "probe")?;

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
