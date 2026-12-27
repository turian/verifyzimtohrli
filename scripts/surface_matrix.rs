//! Run six upstream Zimtohrli interfaces on common pairs and compare the scores.
//! <https://github.com/turian/verifyzimtohrli/issues/399>
//!
//! `REFERENCE_INPUTS` names a directory with the downloads of `adapters/reference/pins.json`
//! and torchzimtohrli's `observe_google_scores.py`. Everything runs in `bwrap` without a
//! network. We check the scores against `src/surfaces.rs`, then against the committed
//! record. Exit 2 means BLOCKED, exit 1 a failed verdict.

#[path = "reference_stage.rs"]
mod reference_stage;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use reference_stage::{
    GOOGLE_OBSERVER, Result, ScratchDir, Stop, blocked, build_google, check_inputs, check_tools,
    cxxflags, failed, google_scores, hash_file, pinned_downloads, run_logged, sandbox, score_pairs,
    write_pairs,
};
use serde_json::{Value, json};
use verifyzimtohrli::surfaces::{
    Channel, Folded, PAIRS, Record, SAMPLES, SCHEMA, SHARED, Shared, check, go_word, pcm16,
    pins_sha256, separations, waveforms, word,
};

const COMMITTED: &str = include_str!("../verification/surface-matrix.json");

/// compare.go imports this package for `--pipe_metric`. Google's version pulls in SQLite and
/// three more modules, so we replace it with one that fails when called.
const PIPE_GO: &str = r#"package pipe

import (
	"errors"

	"github.com/google/zimtohrli/go/audio"
)

type Metric struct{}

func StartMetric(string) (*Metric, error)                            { return nil, errors.New("stand-in") }
func (*Metric) Close() error                                         { return nil }
func (*Metric) ScoreType() (string, error)                           { return "", errors.New("stand-in") }
func (*Metric) Measure(*audio.Audio, *audio.Audio) (float64, error) { return 0, errors.New("stand-in") }
"#;

/// Mono clips as (name, reference, estimate).
type Clips = Vec<(String, Vec<f32>, Vec<f32>)>;

fn borrowed(clips: &Clips) -> Vec<(&str, &[f32], &[f32])> {
    clips.iter().map(|(name, a, b)| (name.as_str(), &a[..], &b[..])).collect()
}

/// A 44-byte header, then interleaved binary32 samples.
fn wav(channels: &[&[f32]]) -> Vec<u8> {
    let count = channels.len() as u32;
    let data: Vec<u8> = (0..channels[0].len())
        .flat_map(|i| channels.iter().flat_map(move |c| c[i].to_le_bytes()))
        .collect();
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(3u16.to_le_bytes());
    out.extend((count as u16).to_le_bytes());
    out.extend(48_000u32.to_le_bytes());
    out.extend((48_000 * 4 * count).to_le_bytes());
    out.extend((4 * count as u16).to_le_bytes());
    out.extend(32u16.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

struct Built<'a> {
    stage: &'a Path,
    adapter: PathBuf,
    logs: &'a Path,
}

impl Built<'_> {
    fn output(&self, argv: &[&str]) -> Result<String> {
        let out = sandbox(&[("/stage", self.stage, false)], argv).output().map_err(failed)?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(failed(format!("{argv:?}: {}\n{stderr}", out.status)));
        }
        String::from_utf8(out.stdout).map_err(failed)
    }

    fn step(&self, what: &str, argv: &[&str]) -> Result {
        let mounts: [(&str, &Path, bool); 2] = [("/stage", self.stage, true), ("/cli", &self.adapter, false)];
        run_logged(sandbox(&mounts, argv), &self.logs.join(format!("{}.log", what.replace(' ', "-"))), what)
    }

    /// Link both commands and the library probe to the objects of the Python extension.
    fn commands(&self) -> Result {
        let mut objects = Vec::new();
        find_objects(&self.stage.join("source/build"), self.stage, &mut objects)?;
        objects.sort();
        if !objects.iter().any(|path| path.ends_with("/zimtohrli.o")) {
            return Err(failed("the Google build kept no zimtohrli.o"));
        }
        let flags = cxxflags();
        let mut compiler = vec!["/usr/bin/g++", "-std=c++20"];
        compiler.extend(flags.split_whitespace());
        // The stand-ins come first, so they replace zimt/audio.h and zimt/visqol.h.
        compiler.extend(["-I", "/cli/include", "-I", "/stage/source/cpp", "-I", "/stage/source/third_party/highway"]);
        let objects: Vec<&str> = objects.iter().map(String::as_str).collect();
        for (name, source) in [("compare", "/stage/source/cpp/zimt/compare.cc"), ("surfaces", "/cli/surfaces.cc")] {
            let target = format!("/stage/{name}");
            self.step(name, &[&compiler[..], &[source], &objects[..], &["-o", &target]].concat())?;
        }

        let binding = "/stage/goohrli.o";
        let go = "/stage/source/go/goohrli";
        self.step("goohrli", &[&compiler[..], &["-I", go, "-c", "/stage/source/cpp/zimt/goohrli.cc", "-o", binding]].concat())?;
        // cgo asks for these two libraries, which only ViSQOL and audio.cc need.
        fs::create_dir(self.stage.join("empty")).map_err(failed)?;
        for name in ["soxr", "z"] {
            self.step(&format!("empty lib{name}"), &["/usr/bin/ar", "rcs", &format!("/stage/empty/lib{name}.a")])?;
        }
        let archive = format!("{go}/goohrli.a");
        self.step("goohrli archive", &[&["/usr/bin/ar", "rcs", &archive, binding], &objects[..]].concat())?;
        fs::write(self.stage.join("pipe.go"), PIPE_GO).map_err(failed)?;
        let overlay = json!({"Replace": {"/stage/source/go/pipe/metric.go": "/stage/pipe.go"}});
        fs::write(self.stage.join("overlay.json"), overlay.to_string()).map_err(failed)?;
        self.step(
            "Go command",
            &[
                "/usr/bin/env", "GOCACHE=/tmp/go", "GOPATH=/tmp/gopath", "GOFLAGS=-mod=mod", "GOPROXY=off",
                "GOTOOLCHAIN=local", "GOMAXPROCS=4", "CGO_ENABLED=1", "CGO_LDFLAGS=-L/stage/empty",
                GO, "-C", "/stage/source", "build", "-buildvcs=false", "-overlay", "/stage/overlay.json",
                "-o", "/stage/compare_go", "./go/bin/compare",
            ],
        )
    }

    fn compare_cc(&self, reference: &str, estimates: &[&str], flags: &[&str]) -> Result<Vec<String>> {
        let estimates: Vec<_> = estimates.iter().map(|name| format!("/stage/wav/{name}.estimate.wav")).collect();
        let a = format!("--path_a=/stage/wav/{reference}.reference.wav");
        let b = format!("--path_b={}", estimates.join(","));
        let text = self.output(&[&["/stage/compare", &a, &b], flags].concat())?;
        Ok(text.lines().map(str::to_owned).collect())
    }

    fn compare_go(&self, pair: &str, flags: &[&str]) -> Result<Vec<String>> {
        let a = format!("--path_a=/stage/wav/{pair}.reference.wav");
        let b = format!("--path_b=/stage/wav/{pair}.estimate.wav");
        let text = self.output(&[&["/stage/compare_go", &a, &b], flags].concat())?;
        let strip = |(i, line): (usize, &str)| {
            let name = if flags.contains(&"--per_channel=true") { format!("Zimtohrli#{i}=") } else { "Zimtohrli=".into() };
            line.strip_prefix(&name).map(str::to_owned).ok_or_else(|| failed(format!("compare.go printed {line:?}")))
        };
        text.lines().enumerate().map(strip).collect()
    }

    /// Words of the library probe for each pair.
    fn library(&self, mode: &str, names: &[&str]) -> Result<BTreeMap<String, Vec<String>>> {
        let text = self.output(&[&["/stage/surfaces", mode, "/stage/pairs"], names].concat())?;
        let mut words = BTreeMap::new();
        for line in text.lines() {
            let mut fields = line.split(' ').map(str::to_owned);
            words.insert(fields.next().unwrap_or_default(), fields.collect());
        }
        if words.len() == names.len() { Ok(words) } else { Err(failed("the library probe skipped a pair")) }
    }

    /// The wheel's wrapper has the bytes of Google's `pyohrli.py` under another name, and the
    /// observer imports it by that name. We check both files against the sealed build first.
    fn wheel(&self, clips: &Clips) -> Result<BTreeMap<String, f64>> {
        let built = fs::read(self.stage.join("built.json")).map_err(failed)?;
        let built: Value = serde_json::from_slice(&built).map_err(failed)?;
        let sealed = built["files"]["challenge_era"].as_object().ok_or_else(|| failed("built.json: no wheel"))?;
        let alias = self.stage.join("challenge_alias");
        fs::create_dir(&alias).map_err(failed)?;
        let mut expected = BTreeMap::new();
        for (name, sha) in sealed {
            let to = match name.as_str() {
                "zimtohrli.py" => "pyohrli.py",
                name if name.starts_with("_pyohrli") && name.ends_with(".so") => name,
                _ => continue,
            };
            let from = self.stage.join("challenge_era").join(name);
            if hash_file(&from).map_err(failed)? != sha.as_str().unwrap_or_default() {
                return Err(failed(format!("{name} differs from the wheel")));
            }
            fs::copy(from, alias.join(to)).map_err(failed)?;
            expected.insert(format!("/stage/challenge_alias/{to}"), sha.as_str().unwrap_or_default().to_owned());
        }
        let seen = score_pairs(self.stage, "challenge_alias", &borrowed(clips))?;
        if expected.len() != 2 || seen.loaded != expected {
            return Err(failed(format!("the observer loaded {:?}, expected {expected:?}", seen.loaded)));
        }
        Ok(seen.scores)
    }
}

const GO: &str = "/usr/local/bin/go";
const RAW: [&str; 2] = ["--output_zimtohrli_distance=true", "--per_channel=true"];

fn find_objects(directory: &Path, stage: &Path, found: &mut Vec<String>) -> Result {
    for entry in fs::read_dir(directory).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        if path.is_dir() {
            find_objects(&path, stage, found)?;
        } else if path.extension().is_some_and(|e| e == "o") && !path.ends_with("pyohrli.o") {
            let inside = path.strip_prefix(stage).map_err(failed)?;
            found.push(format!("/stage/{}", inside.display()));
        }
    }
    Ok(())
}

fn distance(scores: &BTreeMap<String, f64>, name: &str) -> Result<String> {
    let x = scores[name];
    if f64::from(x as f32) == x { Ok(word(x as f32)) } else { Err(failed(format!("{name}: {x} is not binary32"))) }
}

fn measure(built: &Built) -> Result<Record> {
    let stage = built.stage;
    fs::create_dir(stage.join("wav")).map_err(failed)?;
    let (mut clips, mut rounded, mut truncated) = (Clips::new(), Clips::new(), Clips::new());
    for pair in PAIRS {
        let channels = waveforms(pair).map_err(failed)?;
        for (i, (a, b)) in channels.iter().enumerate() {
            let cut = |x: &[f32]| x.iter().map(|v| (v * 32768.0).trunc() / 32768.0).collect();
            clips.push((format!("{pair}.{i}"), a.clone(), b.clone()));
            rounded.push((format!("{pair}.{i}.pcm16"), pcm16(a), pcm16(b)));
            truncated.push((format!("{pair}.{i}.cut"), cut(a), cut(b)));
        }
        let (a, b): (Vec<_>, Vec<_>) = channels.iter().map(|(a, b)| (&a[..], &b[..])).unzip();
        fs::write(stage.join(format!("wav/{pair}.reference.wav")), wav(&a)).map_err(failed)?;
        fs::write(stage.join(format!("wav/{pair}.estimate.wav")), wav(&b)).map_err(failed)?;
    }

    // One Pyohrli object scores every pair, then every pair again.
    let again: Clips = clips.iter().map(|(n, a, b)| (format!("{n}.again"), a.clone(), b.clone())).collect();
    let pyohrli = google_scores(stage, "google_latest", &borrowed(&[clips.clone(), again].concat()))?;
    let wheel = built.wheel(&clips)?;
    let probes = [rounded, truncated].concat();
    write_pairs(stage, &borrowed(&probes))?;
    let names: Vec<_> = clips.iter().chain(&probes).map(|(name, _, _)| name.as_str()).collect();
    let library = built.library("pairs", &names)?;

    let (mut channels, mut folded) = (Vec::new(), Vec::new());
    for pair in PAIRS {
        let cc = built.compare_cc(pair, &[pair], &RAW)?;
        let go = built.compare_go(pair, &RAW)?;
        let count = clips.iter().filter(|(name, _, _)| name.split('.').next() == Some(pair)).count();
        if cc.len() != count || go.len() != count {
            return Err(failed(format!("{pair}: compare.cc printed {cc:?}, compare.go {go:?}")));
        }
        for (channel, (compare_cc, compare_go)) in cc.into_iter().zip(go).enumerate() {
            let name = format!("{pair}.{channel}");
            let [fresh, repeated, streamed, one] = &library[&name][..] else {
                return Err(failed(format!("{name}: library probe gave {:?}", library[&name])));
            };
            channels.push(Channel {
                pair: pair.into(),
                channel,
                library: fresh.clone(),
                library_repeated: repeated.clone(),
                library_pcm16: library[&format!("{name}.pcm16")][0].clone(),
                chunked_analyzer: streamed.clone(),
                chunked_analyzer_reused: one.clone(),
                compare_cc,
                compare_go,
                pyohrli: distance(&pyohrli, &name)?,
                pyohrli_repeated: distance(&pyohrli, &format!("{name}.again"))?,
                wheel: distance(&wheel, &name)?,
            });
        }
        folded.push(one_line(built, pair, &RAW[..1])?);
    }
    // Planted mistake: truncating to 16 bits must not explain the Go command.
    let explained = |row: &Channel| go_word(&row.compare_go).ok() == Some(library[&format!("{}.{}.cut", row.pair, row.channel)][0].clone());
    if channels.iter().all(explained) {
        return Err(failed("negative control: truncation to 16 bits also matched compare.go"));
    }

    let mut shared_reference = Vec::new();
    for order in SHARED {
        let names = order.map(|pair| format!("{pair}.0"));
        let words = built.library("shared", &[&names[0], &names[1]])?;
        let printed = built.compare_cc(order[0], &order, &RAW)?;
        let compare_cc = printed.try_into().map_err(|p| failed(format!("{order:?}: compare.cc printed {p:?}")))?;
        shared_reference.push(Shared {
            estimates: order.map(str::to_owned),
            library: names.map(|name| words[&name][0].clone()),
            compare_cc,
        });
    }
    Ok(Record {
        schema: SCHEMA.into(),
        pins_sha256: pins_sha256(),
        samples: SAMPLES,
        channels,
        folded,
        shared_reference,
        default_output: one_line(built, "center", &[])?,
    })
}

fn one_line(built: &Built, pair: &str, flags: &[&str]) -> Result<Folded> {
    let (cc, go) = (built.compare_cc(pair, &[pair], flags)?, built.compare_go(pair, flags)?);
    match (&cc[..], &go[..]) {
        ([cc], [go]) => Ok(Folded { pair: pair.into(), compare_cc: cc.clone(), compare_go: go.clone() }),
        _ => Err(failed(format!("{pair}: expected one line, got {cc:?} and {go:?}"))),
    }
}

fn run() -> Result {
    let directory = env::var_os("REFERENCE_INPUTS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| blocked("REFERENCE_INPUTS is unset, name the directory of pre-staged pinned inputs"))?;
    let mut inputs = pinned_downloads()?;
    inputs.push((GOOGLE_OBSERVER.0.into(), GOOGLE_OBSERVER.1.into()));
    check_inputs(&directory, &inputs)?;
    check_tools()?;
    for tool in [GO, "/usr/bin/ffmpeg", "/usr/bin/ar"] {
        if !Path::new(tool).exists() {
            return Err(blocked(format!("missing tool {tool}")));
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let scratch = ScratchDir::new("surface-matrix").map_err(failed)?;
    let stage = build_google(root, &directory, &inputs, scratch.path())?;
    let built = Built { stage: &stage, adapter: root.join("adapters/reference/cli"), logs: scratch.path() };
    for argv in [&[GO, "version"][..], &["/usr/bin/ffmpeg", "-version"], &["/usr/bin/ldd", "--version"]] {
        println!("{}", built.output(argv)?.lines().next().unwrap_or_default());
    }
    eprintln!("Building the C++ and Go commands offline");
    built.commands()?;
    let record = measure(&built)?;
    let path = root.join("target/surface-matrix.json");
    fs::write(&path, serde_json::to_string_pretty(&record).map_err(failed)? + "\n").map_err(failed)?;
    println!("wrote {}", path.display());
    for ((x, y), fixtures) in separations(&record).map_err(failed)? {
        println!("{x:?} / {y:?}: {}", if fixtures.is_empty() { "nothing".into() } else { fixtures.join(", ") });
    }
    check(&record).map_err(failed)?;
    let committed: Record = serde_json::from_str(COMMITTED).map_err(failed)?;
    if record != committed {
        return Err(failed("the scores differ from verification/surface-matrix.json"));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => {
            println!("surface-matrix passed");
            ExitCode::SUCCESS
        }
        Err(Stop::Blocked(reason)) => {
            eprintln!("BLOCKED make surface-matrix: {reason}");
            ExitCode::from(2)
        }
        Err(Stop::Failed(message)) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
