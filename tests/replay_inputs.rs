//! ci.yml may skip the Lean replay only when no changed file can affect it. We take the
//! files the replay reads from the compiler and from the checkers' own lists, then run the
//! workflow's decision on a change to each one.
use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const WORKFLOW: &str = include_str!("../.github/workflows/ci.yml");
const STEP: &str = "Decide whether this change can affect the replay";
// Every program the replay job builds or runs.
const PROGRAMS: [(&str, &str); 5] = [
    ("stage-bubblewrap", env!("CARGO_BIN_EXE_stage-bubblewrap")),
    ("toolchains", env!("CARGO_BIN_EXE_toolchains")),
    ("check_statement", env!("CARGO_BIN_EXE_check_statement")),
    ("check_axioms", env!("CARGO_BIN_EXE_check_axioms")),
    ("check_kernels", env!("CARGO_BIN_EXE_check_kernels")),
];
// Read by Cargo, rustup or the running programs, or part of the extraction proof.
const READ_AT_RUN_TIME: &[&str] = &[
    ".github/workflows/ci.yml",
    "Cargo.lock",
    "Cargo.toml",
    "build.rs",
    "extraction.toml",
    "extraction/Cargo.toml",
    "extraction/StepChallenge.lean",
    "extraction/StepRefinement.lean",
    "extraction/StepRules.lean",
    "extraction/check.rs",
    "extraction/comparator.json",
    "lean-toolchain",
    "rust-toolchain.toml",
    "src/alignment_step.rs",
];
// Absent today. Adding one can change the build or the proofs, and nobody has classified
// the last four.
const ADDABLE: &[&str] = &[
    ".cargo/config.toml",
    ".gitattributes",
    "extraction/.gitattributes",
    "lakefile.lean",
    "rust-toolchain",
    "src/.gitattributes",
    "New.lean",
    "scripts/new_checker.rs",
    "src/new_module.rs",
    "unclassified",
];

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// The value of a key of the decision step, as the runner sees it.
fn step(workflow: &str) -> (String, String) {
    let doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(workflow).unwrap();
    let steps = doc["jobs"]["replay"]["steps"].as_sequence().unwrap();
    let step = steps.iter().find(|s| s["name"].as_str() == Some(STEP)).unwrap();
    let text = |value: &serde_yaml_ng::Value| value.as_str().unwrap().to_owned();
    (text(&step["run"]), text(&step["env"]["UNRELATED"]))
}

/// Resolve `..` without touching the disk, and keep only paths inside the repository.
fn inside(path: &Path) -> Option<String> {
    let mut clean = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => drop(clean.pop()),
            Component::CurDir => {}
            part => clean.push(part),
        }
    }
    let path = clean.strip_prefix(root()).ok()?;
    Some(path.to_str().unwrap().to_owned())
}

/// Every repository file rustc read to build the replay's programs and our library, which
/// each of them links. Cargo keeps rustc's list of them beside each result.
fn compiled() -> BTreeSet<String> {
    let mut files = BTreeSet::new();
    let library = |out: &Path| {
        let mut names = fs::read_dir(out).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap());
        // The library's own tests read more, but only this build leaves an rlib.
        let rlib = names.find(|n| n.starts_with("libverifyzimtohrli-") && n.ends_with(".rlib"))?;
        Some(rlib.strip_prefix("lib")?.replace(".rlib", ".d"))
    };
    let built = Path::new(PROGRAMS[0].1).with_file_name("build").join("verifyzimtohrli");
    let mut found = BTreeSet::new();
    for unit in fs::read_dir(&built).unwrap_or_else(|e| panic!("{}: {e}", built.display())) {
        let out = unit.unwrap().path().join("out");
        if !out.is_dir() {
            continue;
        }
        let lists = PROGRAMS
            .iter()
            .map(|(name, _)| (*name, format!("{}.d", name.replace('-', "_"))))
            .chain(library(&out).map(|list| ("library", list)));
        for (name, list) in lists {
            let Ok(list) = fs::read_to_string(out.join(list)) else {
                continue;
            };
            found.insert(name);
            // rustc ends with one empty rule, `FILE:`, for each file it read.
            let read = list.lines().filter_map(|line| line.strip_suffix(':'));
            files.extend(read.filter_map(|path| inside(&root().join(path))));
        }
    }
    assert_eq!(found.len(), PROGRAMS.len() + 1, "missing a list of sources: {found:?}");
    // An older build in the same folder can name a file that is gone.
    files.retain(|path| root().join(path).is_file());
    files
}

/// The files `check_statement` copies into each sandbox.
fn staged() -> BTreeSet<String> {
    let source = include_str!("../scripts/check_statement.rs");
    let (_, rest) = source.split_once("const STAGE_FILES").unwrap();
    let (_, rest) = rest.split_once("= [").unwrap();
    let mut files: BTreeSet<_> = rest
        .split_once(']')
        .unwrap()
        .0
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect();
    files.insert("VerifyZimtohrli.lean".into());
    files
}

/// A scratch repository that runs the workflow's own command.
struct Scratch {
    repo: PathBuf,
    run: String,
    unrelated: String,
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.repo);
    }
}

impl Scratch {
    fn new(run: &str, unrelated: &str) -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let repo = std::env::temp_dir().join(format!("skip-{}-{nonce}", std::process::id()));
        fs::create_dir(&repo).unwrap();
        let scratch = Self { repo, run: run.into(), unrelated: unrelated.into() };
        scratch.git(&["init", "-q"]);
        scratch
    }

    fn git(&self, args: &[&str]) {
        let status = Command::new("git")
            .current_dir(&self.repo)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "{args:?}");
    }

    fn commit(&self, paths: &[&str], text: &str) {
        for path in paths {
            let path = self.repo.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        self.git(&["add", "-A"]);
        self.git(&["commit", "-qm", "change"]);
    }

    fn replays_on(&self, event: &str, base: &str) -> bool {
        let output = Command::new("bash")
            .current_dir(&self.repo)
            .args(["--noprofile", "--norc", "-eo", "pipefail", "-c", &self.run])
            .env("GITHUB_EVENT_NAME", event)
            .env("GITHUB_BASE_REF", base)
            .env("GITHUB_OUTPUT", "/dev/stdout")
            .env("UNRELATED", &self.unrelated)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        match String::from_utf8_lossy(&output.stdout).trim() {
            "replay=true" => true,
            "replay=false" => false,
            other => panic!("unexpected decision {other:?}"),
        }
    }

    fn replays(&self) -> bool {
        self.replays_on("pull_request", "main")
    }
}

/// The first path whose change skips the replay.
fn skipped<'a>(unrelated: &str, paths: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let (run, _) = step(WORKFLOW);
    let scratch = Scratch::new(&run, unrelated);
    scratch.commit(&["docs/start.md"], "words");
    paths.into_iter().find(|path| {
        scratch.commit(&[path], "changed");
        !scratch.replays()
    })
}

#[test]
fn a_change_to_any_input_replays() {
    let (_, unrelated) = step(WORKFLOW);
    let (compiled, staged) = (compiled(), staged());
    // One known file from each source, so an empty list cannot pass.
    for known in ["src/json.rs", "scripts/check_axioms.rs", "verification/guarded_child.rs", "fixtures/synthetic/v1.json"] {
        assert!(compiled.contains(known), "{known}");
    }
    assert!(staged.contains("Challenge.lean") && staged.contains("lakefile.toml"));
    for path in staged.iter().map(String::as_str).chain(READ_AT_RUN_TIME.iter().copied()) {
        assert!(root().join(path).is_file(), "{path}");
    }
    let found = compiled.iter().chain(&staged).map(String::as_str);
    let inputs: BTreeSet<_> = found.chain(READ_AT_RUN_TIME.iter().chain(ADDABLE).copied()).collect();
    assert_eq!(skipped(&unrelated, inputs.iter().copied()), None);
    // Planted mistakes: listing an input, or a folder that holds one, must be caught.
    for (planted, caught) in [
        ("Challenge.lean", "Challenge.lean"),
        ("src/json.rs", "src/json.rs"),
        ("extraction", "extraction/.gitattributes"),
        ("fixtures", "fixtures/synthetic/v1.json"),
    ] {
        assert_eq!(skipped(&format!("{unrelated} {planted}"), inputs.iter().copied()), Some(caught));
    }
}

#[test]
fn only_a_pull_request_of_unrelated_files_skips_the_replay() {
    let (run, unrelated) = step(WORKFLOW);
    // A skipped step is recorded as skipped, never as a passed replay.
    let replay = "      - name: Replay the model and reject a weaker theorem in a clean sandbox\n        if: steps.inputs.outputs.replay != 'false'\n        run: target/debug/check_statement";
    assert!(WORKFLOW.contains(replay));
    assert!(WORKFLOW.contains("\n          fetch-depth: 2\n"));
    let mut scratch = Scratch::new(&run, &unrelated);
    // Without a parent commit we cannot compare, so we replay.
    scratch.commit(&["Challenge.lean"], "theorem");
    assert!(scratch.replays());
    for path in unrelated.split_whitespace() {
        assert!(root().join(path).exists(), "{path} is listed but absent");
        // A listed folder covers its contents.
        let file = if root().join(path).is_dir() { format!("{path}/file") } else { path.into() };
        scratch.commit(&[&file], "words");
        assert!(!scratch.replays(), "{path}");
    }
    // A stacked pull request can be retargeted without a new run.
    assert!(scratch.replays_on("pull_request", "stacked-base"));
    for event in ["push", "workflow_dispatch"] {
        assert!(scratch.replays_on(event, "main"), "{event}");
    }
    // An unrelated file cannot hide an input, and a move away from an input is a change.
    scratch.commit(&["README.md", "Challenge.lean"], "more words");
    assert!(scratch.replays());
    scratch.git(&["mv", "Challenge.lean", "docs/moved.md"]);
    scratch.git(&["commit", "-qm", "move an input away"]);
    assert!(scratch.replays());
    // Names that only start like a listed one are not listed.
    scratch.commit(&["docs.lean", "src/bin.rs"], "code");
    assert!(scratch.replays());
    // An empty list would exclude every file.
    scratch.commit(&["Challenge.lean"], "again");
    scratch.unrelated.clear();
    assert!(scratch.replays());
}
