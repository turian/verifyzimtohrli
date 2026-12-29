//! Judge a shrinking search for inputs on which torchzimtohrli and pinned Google differ.
//! <https://github.com/turian/verifyzimtohrli/issues/399>
//!
//! `mutate PACKAGE OUT` writes one changed copy of the scorer for each planted mistake.
//! torchzimtohrli's `tools/pyohrli_fuzz/shrink.py` then searches the scorer and each copy.
//! `check PACKAGE OBSERVATIONS cpu|cuda` recounts everything it saw. The observer reports
//! scores and paths. The budget, the required inputs and the verdict are ours. So is the verdict
//! on each near tie that the search set aside with a proof.
//! Exit 0 is PASS, 1 is FAIL and 2 is BLOCKED.
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::{parse_record, record_from_value};
use verifyzimtohrli::schema::lower_hex;

/// Discovery threshold, as in `scripts/reference_differential.rs`. Not a release budget.
const BUDGET: f64 = 1e-6;
/// How far rounding may move a value of our spectrograms from Google's. The values run from 6 to about 64.
const SPECTROGRAM_BUDGET: f64 = 1e-3;
/// Near ties on more distinct inputs of one surface suggest a mistake in our spectrograms.
const MOST_NEAR_TIES: usize = 3;
/// Fewer distinct inputs on any surface leave the search incomplete.
const LEAST_INPUTS: usize = 100;
const PINS: &str = include_str!("../../adapters/reference/pins.json");
const HOP: usize = 564;
const SURFACES: [&str; 6] = ["short", "boundary", "unequal", "channels", "views", "spectra"];
const LAYOUTS: [&str; 4] =
    ["interleaved", "every_other_sample", "every_other_channel", "repeated_channel"];

struct Mistake {
    name: &'static str,
    file: &'static str,
    right: &'static str,
    wrong: &'static str,
    /// The search must find the mistake on each of these surfaces.
    seen: &'static [&'static str],
    /// It must not find it on these, so the finding names the mistake.
    unseen: &'static [&'static str],
}

const MISTAKES: [Mistake; 4] = [
    Mistake {
        // One band too many in the mean. It changes the score of any two unlike clips.
        name: "window",
        file: "_nsim.py",
        right: "min(channel_window, bins)",
        wrong: "min(channel_window + 1, bins)",
        seen: &SURFACES,
        unseen: &[],
    },
    Mistake {
        // Leave an exact tie with the diagonal step by a step on one side.
        name: "tie",
        file: "_alignment.py",
        right: "down_only = (down < diagonal)",
        wrong: "down_only = (down <= diagonal)",
        seen: &["spectra"],
        unseen: &[],
    },
    Mistake {
        // The same mistake in the CUDA kernel, which walks only grids of equal length.
        name: "kernel",
        file: "_alignment.py",
        right: "if (diag <= down && diag <= right)",
        wrong: "if (diag < down && diag <= right)",
        seen: &["boundary", "channels", "spectra"],
        unseen: &["unequal"],
    },
    Mistake {
        // Read the estimate's memory in order and ignore its strides.
        name: "strides",
        file: "functional.py",
        right: "preds_view.reshape(batch, channels, samples)",
        wrong: "preds_view.as_strided((batch, channels, samples), (channels * samples, samples, 1))",
        seen: &["views"],
        unseen: &["short", "boundary", "unequal", "channels", "spectra"],
    },
];

enum Stop {
    Failed(String),
    Blocked(String),
}
type Result<T = ()> = std::result::Result<T, Stop>;

fn failed(message: impl std::fmt::Display) -> Stop {
    Stop::Failed(message.to_string())
}

fn blocked(message: impl std::fmt::Display) -> Stop {
    Stop::Blocked(message.to_string())
}

/// The Python files of a package by relative path.
type Package = BTreeMap<String, String>;

fn read_package(root: &Path) -> Result<Package> {
    let mut files = Package::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(&folder).map_err(|e| blocked(format!("{}: {e}", folder.display())))? {
            let path = entry.map_err(blocked)?.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|x| x == "py") {
                let name = path.strip_prefix(root).map_err(blocked)?;
                files.insert(name.to_string_lossy().into_owned(), fs::read_to_string(&path).map_err(blocked)?);
            }
        }
    }
    if files.is_empty() {
        return Err(blocked(format!("no Python files in {}", root.display())));
    }
    Ok(files)
}

/// Must equal `package_sha256` in the observer.
fn package_sha256(files: &Package) -> String {
    let mut digest = Sha256::new();
    for (name, text) in files {
        for part in [name.as_bytes(), b"\0", text.as_bytes(), b"\0"] {
            digest.update(part);
        }
    }
    to_hex(digest.finalize())
}

fn mutate(files: &Package, mistake: &Mistake) -> Result<Package> {
    let mut files = files.clone();
    let text = files.get_mut(mistake.file).ok_or_else(|| blocked(format!("no {}", mistake.file)))?;
    if text.matches(mistake.right).count() != 1 {
        return Err(blocked(format!("mistake {} no longer applies to {}", mistake.name, mistake.file)));
    }
    *text = text.replace(mistake.right, mistake.wrong);
    Ok(files)
}

fn copy_folder(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            if entry.file_name() != "__pycache__" {
                copy_folder(&entry.path(), &target)?;
            }
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn write_mistakes(package: &Path, out: &Path) -> Result {
    let files = read_package(package)?;
    for mistake in &MISTAKES {
        let changed = mutate(&files, mistake)?;
        let target = out.join(mistake.name).join("torchzimtohrli");
        copy_folder(package, &target).map_err(blocked)?;
        fs::write(target.join(mistake.file), &changed[mistake.file]).map_err(blocked)?;
        println!("{} {}", mistake.name, package_sha256(&changed));
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize)]
struct Header {
    schema: u32,
    scorer_commit: String,
    scorer_sha256: String,
    google_commit: String,
    highway_commit: String,
    google_compiler: String,
    torch: String,
    device: String,
    backends: Vec<String>,
    seed: u64,
}

#[derive(Clone, Debug, Deserialize)]
struct Footer {
    complete: bool,
    cases: usize,
    worker_restarts: usize,
    /// Older files have none.
    #[serde(default)]
    near_ties: Vec<Value>,
}

#[derive(Clone, Debug, Deserialize)]
struct Observed {
    score: String,
    path_length: usize,
    path_sha256: String,
    details_score: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct Case {
    surface: String,
    recipe: Value,
    shapes: [[usize; 2]; 2],
    samples_sha256: [String; 2],
    error: Option<String>,
    #[serde(default)]
    google: Vec<Observed>,
    #[serde(default)]
    torch: BTreeMap<String, Vec<Observed>>,
    contiguous: Option<bool>,
    public_refusal: Option<BTreeMap<String, Option<String>>>,
    exact_tie: Option<bool>,
    /// Leaves out exact ties.
    smallest_margin: Option<f64>,
}

/// What Google returned when the observer checked another path. Rounding in the spectrograms explains
/// it if Google takes our path from ours, and if ours hardly differ from Google's.
#[derive(Clone, Debug, Deserialize)]
struct Proof {
    backend: String,
    channel: usize,
    google_again: Observed,
    google_from_our_spectrograms: Observed,
    spectrogram_difference: f64,
}

/// What a comparison holds beside its scores if the search set it aside.
#[derive(Clone, Debug, Deserialize)]
struct Excuse {
    near_ties: Vec<Proof>,
    channels_sha256: Vec<String>,
}

#[derive(Debug, PartialEq)]
enum Finding {
    /// A finite difference, which we may describe.
    Difference(String),
    /// A crash or a nonfinite score. It may be security-relevant, so we name no input.
    Withheld,
}

fn word(text: &str) -> Option<f32> {
    lower_hex(text, 8).then(|| u32::from_str_radix(text, 16).ok().map(f32::from_bits)).flatten()
}

impl Observed {
    fn path(&self) -> (usize, &str) {
        (self.path_length, &self.path_sha256)
    }
}

impl Proof {
    /// Return why this does not prove that a near tie explains our path, or nothing.
    fn fault(&self, ours: &Observed, google: &Observed) -> Option<Finding> {
        let scores = [&self.google_from_our_spectrograms.score, &ours.score, &self.google_again.score];
        let [Some(aligned), Some(score), Some(again)] = scores.map(|text| word(text)) else {
            return Some(Finding::Difference("a score is not a binary32 word".into()));
        };
        if !(aligned.is_finite() && score.is_finite() && again.is_finite()) {
            return Some(Finding::Withheld);
        }
        let why = if (self.google_again.path(), &self.google_again.score) != (google.path(), &google.score) {
            "Google did not repeat its result"
        } else if self.google_from_our_spectrograms.path() != ours.path() {
            "Google takes another path from our spectrograms too"
        } else if (f64::from(aligned) - f64::from(score)).abs() > BUDGET {
            "Google gives another score from our spectrograms"
        } else if !(0.0..=SPECTROGRAM_BUDGET).contains(&self.spectrogram_difference) {
            "our spectrograms differ from Google's by more than rounding"
        } else {
            return None;
        };
        Some(Finding::Difference(why.into()))
    }
}

impl Case {
    fn lanes(&self) -> usize {
        if self.surface == "spectra" { 1 } else { self.shapes[0][0] }
    }

    /// Whether the shapes and strides are those of the kind that this input claims. Spectrograms have no such test.
    fn fits_its_kind(&self) -> bool {
        let [[lanes, samples], [_, estimate]] = self.shapes;
        let (mono, equal) = (lanes == 1, samples == estimate);
        let strided = self.contiguous == Some(false);
        self.shapes[1][0] == lanes
            && match self.surface.as_str() {
                "short" => mono && equal && !strided && samples < HOP,
                "boundary" => mono && equal && !strided && [HOP - 1, 0, 1].contains(&(samples % HOP)),
                "unequal" => mono && !equal && !strided,
                "channels" => !mono && equal && !strided,
                "views" => equal && strided,
                _ => false,
            }
    }

    fn size(&self) -> usize {
        self.shapes.iter().map(|[a, b]| a * b).sum()
    }

    /// Return what is wrong with this comparison, or nothing.
    fn judge(&self, backends: &[String]) -> Option<Finding> {
        self.judge_with(backends, &[])
    }

    /// Accept another path only where one of `proofs` explains it.
    fn judge_with(&self, backends: &[String], proofs: &[Proof]) -> Option<Finding> {
        use Finding::{Difference, Withheld};
        let mut used = 0;
        if self.error.is_some() {
            return Some(Withheld);
        }
        if self.google.len() != self.lanes() || !self.torch.keys().eq(backends) {
            return Some(Difference("scores are missing".into()));
        }
        let public = !matches!(self.surface.as_str(), "unequal" | "spectra");
        for (backend, rows) in &self.torch {
            if rows.len() != self.google.len() {
                return Some(Difference(format!("{backend}: scores are missing")));
            }
            for (lane, (got, want)) in rows.iter().zip(&self.google).enumerate() {
                let (Some(x), Some(y)) = (word(&got.score), word(&want.score)) else {
                    return Some(Difference(format!("{backend}: a score is not a binary32 word")));
                };
                if !x.is_finite() || !y.is_finite() {
                    return Some(Withheld);
                }
                if got.path() != want.path() {
                    let Some(proof) = proofs.iter().find(|p| p.backend == *backend && p.channel == lane) else {
                        return Some(Difference(format!(
                            "{backend} channel {lane}: another path, scores {x:e} and Google {y:e}"
                        )));
                    };
                    match proof.fault(got, want) {
                        Some(Difference(why)) => {
                            return Some(Difference(format!("{backend} channel {lane}: {why}")));
                        }
                        Some(Withheld) => return Some(Withheld),
                        None => used += 1,
                    }
                } else if (f64::from(x) - f64::from(y)).abs() > BUDGET {
                    return Some(Difference(format!("{backend} channel {lane}: {x:e}, Google {y:e}")));
                }
                if public && got.details_score.as_ref() != Some(&got.score) {
                    return Some(Difference(format!("{backend} channel {lane}: the two public calls differ")));
                }
            }
        }
        if self.surface == "unequal" {
            // Google scores unequal lengths. Our public call must refuse them.
            let refused = self.public_refusal.as_ref().is_some_and(|by| {
                by.keys().eq(backends) && by.values().all(Option::is_some)
            });
            if !refused {
                return Some(Difference("the public call accepted unequal lengths".into()));
            }
        }
        (used != proofs.len()).then(|| Difference(format!("{} proofs for {used} other paths", proofs.len())))
    }
}

/// A comparison that the search set aside, so it is not among the cases.
struct NearTie {
    case: Case,
    excuse: Excuse,
}

impl NearTie {
    /// Return why we do not accept this near tie, or nothing.
    fn judge(&self, backends: &[String]) -> Option<Finding> {
        let Self { case, excuse } = self;
        if let Some(finding) = case.judge_with(backends, &excuse.near_ties) {
            return Some(finding);
        }
        let why = if excuse.near_ties.is_empty() {
            "set aside without a proof"
        } else if case.surface == "spectra" || !SURFACES.contains(&case.surface.as_str()) {
            // Both programs start from the same supplied spectrograms, so rounding explains nothing.
            "near ties are not excused here"
        } else if !case.fits_its_kind() {
            // Each kind has its own limit, so a wrong label would add room.
            "its shapes or strides belong to another kind"
        } else if excuse.channels_sha256.len() != case.lanes()
            || !excuse.channels_sha256.iter().all(|text| lower_hex(text, 64))
        {
            "the channels are not identified"
        } else {
            return None;
        };
        Some(Finding::Difference(why.into()))
    }
}

struct Search {
    header: Header,
    cases: Vec<Case>,
    near_ties: Vec<NearTie>,
}

fn read_search(text: &str) -> Result<Search> {
    let mut lines = text.lines();
    let last = lines.next_back().ok_or_else(|| blocked("no observations"))?;
    let footer: Footer =
        parse_record(last.as_bytes()).map_err(|_| blocked("the search did not finish"))?;
    let first = lines.next().ok_or_else(|| blocked("no observations"))?;
    let header: Header = parse_record(first.as_bytes()).map_err(blocked)?;
    let cases = lines
        .map(|line| parse_record::<Case>(line.as_bytes()).map_err(blocked))
        .collect::<Result<Vec<_>>>()?;
    if !footer.complete || footer.cases != cases.len() {
        return Err(blocked(format!("{} of {} cases were saved", cases.len(), footer.cases)));
    }
    let worker_errors = cases.iter().any(|c| c.error.is_some());
    if footer.worker_restarts > 0 && !worker_errors {
        return Err(failed("Google's program restarted without a recorded error. Investigate privately."));
    }
    let near_ties = footer
        .near_ties
        .into_iter()
        .map(|value| Ok(NearTie { case: record_from_value(value.clone())?, excuse: record_from_value(value)? }))
        .collect::<std::result::Result<Vec<_>, serde_json::Error>>()
        // The error could quote the input.
        .map_err(|_| failed("the search set a comparison aside without a readable proof"))?;
    Ok(Search { header, cases, near_ties })
}

/// Both searches must have run the pinned reference on the expected backends and scorer.
fn check_header(header: &Header, scorer: &str, cuda: bool) -> Result {
    let pins: Value = serde_json::from_str(PINS).map_err(blocked)?;
    let pinned = |name: &str, commit: &str| {
        commit.len() == 40 && pins["downloads"][name]["url"].as_str().is_some_and(|url| url.ends_with(commit))
    };
    if header.schema != 1 || !pinned("google", &header.google_commit) || !pinned("highway", &header.highway_commit)
    {
        return Err(blocked("the search did not use the pinned Google and Highway sources"));
    }
    if !header.google_compiler.starts_with("gcc-14.2.0 ") {
        return Err(blocked(format!("Google was built with {}", header.google_compiler)));
    }
    if header.scorer_sha256 != scorer {
        return Err(blocked(format!("searched scorer {}, expected {scorer}", header.scorer_sha256)));
    }
    let wanted: &[&str] = if cuda { &["cpu/torch", "cuda/cuda_fused"] } else { &["cpu/torch"] };
    if header.backends != wanted {
        return Err(blocked(format!("searched {:?}, expected {wanted:?}", header.backends)));
    }
    Ok(())
}

/// Report each required kind of input that the search never reached.
fn missing(cases: &[Case]) -> Vec<String> {
    let mut gaps = Vec::new();
    let of = |surface: &'static str| cases.iter().filter(move |c| c.surface == surface);
    for surface in SURFACES {
        let distinct: BTreeSet<_> = of(surface).map(|c| (&c.samples_sha256, c.shapes)).collect();
        if distinct.len() < LEAST_INPUTS {
            gaps.push(format!("{surface}: {} distinct inputs, need {LEAST_INPUTS}", distinct.len()));
        }
    }
    let mut need = |what: &str, reached: bool| {
        if !reached {
            gaps.push(format!("never reached {what}"));
        }
    };
    let samples = |c: &Case| c.shapes[0][1];
    need("only clips shorter than one frame in `short`", of("short").all(Case::fits_its_kind));
    for (rest, what) in [(HOP - 1, "one sample below"), (0, "exactly"), (1, "one sample above")] {
        need(
            &format!("a length {what} a frame boundary, beyond the first"),
            of("boundary").any(|c| samples(c) % HOP == rest && samples(c) > 2 * HOP),
        );
    }
    need("a longer reference", of("unequal").any(|c| c.shapes[0][1] > c.shapes[1][1]));
    need("a longer estimate", of("unequal").any(|c| c.shapes[0][1] < c.shapes[1][1]));
    need("only unequal lengths in `unequal`", of("unequal").all(Case::fits_its_kind));
    need("more than two channels", of("channels").any(|c| c.shapes[0][0] > 2));
    for layout in LAYOUTS {
        need(&format!("the layout {layout}"), of("views").any(|c| c.recipe["layout"] == layout));
    }
    need("only views that are not contiguous", of("views").all(Case::fits_its_kind));
    need("an exact tie", of("spectra").any(|c| c.exact_tie == Some(true)));
    need(
        "a near tie between spectrograms of equal length",
        of("spectra").any(|c| c.shapes[0] == c.shapes[1] && c.smallest_margin.is_some_and(|m| m > 0.0 && m < 1e-6)),
    );
    gaps
}

/// The first failing case of each surface, its shortened form and what is wrong with it.
type Found<'a> = (&'a Case, &'a Case, Finding);

fn differences(search: &Search) -> BTreeMap<&str, Found<'_>> {
    collect(search.cases.iter().map(|case| (case, case.judge(&search.header.backends))))
}

fn collect<'a>(judged: impl Iterator<Item = (&'a Case, Option<Finding>)>) -> BTreeMap<&'a str, Found<'a>> {
    let mut found: BTreeMap<&str, Found<'_>> = BTreeMap::new();
    for (case, finding) in judged {
        let Some(finding) = finding else {
            continue;
        };
        // Hypothesis ends by running the shortened input again, so the last one is it.
        // One withheld input withholds its whole surface.
        let (first, finding) = match found.remove(case.surface.as_str()) {
            Some((first, _, Finding::Withheld)) => (first, Finding::Withheld),
            Some((first, ..)) => (first, finding),
            None => (case, finding),
        };
        found.insert(&case.surface, (first, case, finding));
    }
    found
}

fn describe(surface: &str, (first, last, why): &Found) -> String {
    match why {
        Finding::Withheld => format!("{surface}: withheld input. Investigate privately."),
        Finding::Difference(why) => format!(
            "{surface}: {why}\n  first differing input {}\n  shortened to {}\n  samples {}",
            first.recipe,
            last.recipe,
            last.samples_sha256.join(" ")
        ),
    }
}

fn describe_all(found: &BTreeMap<&str, Found>) -> String {
    found.iter().map(|(surface, entry)| describe(surface, entry)).collect::<Vec<_>>().join("\n")
}

/// Judge every comparison that the search set aside, and limit how many inputs that may be.
/// The limit counts the observer's channel hashes, so we also compare them with its sample hashes.
fn check_near_ties(search: &Search) -> Result {
    let found = collect(search.near_ties.iter().map(|near| (&near.case, near.judge(&search.header.backends))));
    if !found.is_empty() {
        return Err(failed(format!("a near tie is not proven\n{}", describe_all(&found))));
    }
    let mut inputs: BTreeMap<&str, Vec<BTreeSet<&String>>> = BTreeMap::new();
    let mut samples = BTreeMap::new();
    for near in &search.near_ties {
        // A channel hash covers the length and every sample of both clips.
        let seen = (&near.case.samples_sha256, near.case.shapes);
        if *samples.entry(&near.excuse.channels_sha256).or_insert(seen) != seen {
            return Err(failed(format!("{}: two near ties share their channel hashes but not their samples", near.case.surface)));
        }
        let channels: BTreeSet<_> = near.excuse.channels_sha256.iter().collect();
        let known = inputs.entry(&near.case.surface).or_default();
        // Hypothesis may repeat an input, also with fewer channels.
        if !known.iter().any(|input| channels.is_subset(input)) {
            known.push(channels);
        }
        if known.len() > MOST_NEAR_TIES {
            return Err(failed(format!(
                "{}: near ties on more than {MOST_NEAR_TIES} distinct inputs",
                near.case.surface
            )));
        }
    }
    Ok(())
}

fn check_scorer(search: &Search) -> Result {
    let found = differences(search);
    if !found.is_empty() {
        return Err(failed(describe_all(&found)));
    }
    check_near_ties(search)?;
    let gaps = missing(&search.cases);
    if gaps.is_empty() { Ok(()) } else { Err(blocked(gaps.join("\n"))) }
}

fn check_mistake(search: &Search, mistake: &Mistake) -> Result {
    let found = differences(search);
    // A crash or a nonfinite score does not show that the search can see a wrong score.
    if let Some((surface, entry)) = found.iter().find(|(_, entry)| matches!(entry.2, Finding::Withheld)) {
        return Err(failed(format!("planted mistake {}: {}", mistake.name, describe(surface, entry))));
    }
    check_near_ties(search)?;
    for surface in mistake.seen {
        if !found.contains_key(surface) {
            return Err(failed(format!("the search missed the planted mistake {} in {surface}", mistake.name)));
        }
    }
    for surface in mistake.unseen {
        if let Some(entry) = found.get(surface) {
            return Err(failed(format!("planted mistake {}: {}", mistake.name, describe(surface, entry))));
        }
    }
    let size = |pick: fn(&Found) -> usize| found.values().map(pick).sum::<usize>();
    let (first, last) = (size(|f| f.0.size()), size(|f| f.1.size()));
    if last >= first {
        return Err(failed(format!("the search did not shorten the planted mistake {}", mistake.name)));
    }
    println!(
        "planted mistake {}: found in {}, shortened from {first} to {last} values",
        mistake.name,
        found.keys().copied().collect::<Vec<_>>().join(", ")
    );
    Ok(())
}

/// Count the scores and those identical to Google's, and return the largest difference.
fn count<'a>(cases: impl Iterator<Item = &'a Case>) -> (usize, usize, f64) {
    let (mut scores, mut exact, mut largest) = (0, 0, 0.0f64);
    for (got, want) in cases.flat_map(|c| c.torch.values().flat_map(|rows| rows.iter().zip(&c.google))) {
        if let (Some(x), Some(y)) = (word(&got.score), word(&want.score)) {
            scores += 1;
            exact += usize::from(got.score == want.score);
            largest = largest.max((f64::from(x) - f64::from(y)).abs());
        }
    }
    (scores, exact, largest)
}

fn check(package: &Path, observations: &Path, cuda: bool) -> Result {
    let files = read_package(package)?;
    let read = |name: &str| -> Result<Search> {
        let path = observations.join(format!("{name}.jsonl"));
        let text = fs::read_to_string(&path).map_err(|e| blocked(format!("{}: {e}", path.display())))?;
        read_search(&text)
    };
    let search = read("scorer")?;
    let header = &search.header;
    check_header(header, &package_sha256(&files), cuda)?;
    println!(
        "torchzimtohrli {} on {} with torch {}, Google {} built with {}, seed {}",
        header.scorer_commit, header.device, header.torch, header.google_commit, header.google_compiler, header.seed
    );
    let (scores, exact, largest) = count(search.cases.iter());
    println!(
        "{} inputs, {scores} scores, {exact} identical, largest difference {largest:e} (budget {BUDGET:e})",
        search.cases.len()
    );
    let (_, _, largest) = count(search.near_ties.iter().map(|near| &near.case));
    println!("{} near ties set aside, largest difference {largest:e}", search.near_ties.len());
    check_scorer(&search)?;
    for mistake in &MISTAKES {
        let planted = read(mistake.name)?;
        check_header(&planted.header, &package_sha256(&mutate(&files, mistake)?), cuda)?;
        check_mistake(&planted, mistake)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    let words: Vec<_> = args.iter().map(String::as_str).collect();
    let result = match words[..] {
        ["mutate", package, out] => write_mistakes(Path::new(package), Path::new(out)),
        ["check", package, observations, device @ ("cpu" | "cuda")] => {
            check(&PathBuf::from(package), Path::new(observations), device == "cuda").map(|()| println!("PASS"))
        }
        _ => Err(blocked("usage: differential-fuzz mutate PACKAGE OUT | check PACKAGE OBSERVATIONS cpu|cuda")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(Stop::Failed(message)) => {
            eprintln!("FAIL {message}");
            ExitCode::FAILURE
        }
        Err(Stop::Blocked(message)) => {
            eprintln!("BLOCKED {message}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const BACKENDS: [&str; 2] = ["cpu/torch", "cuda/cuda_fused"];

    #[test]
    fn a_score_has_one_spelling() {
        assert_eq!(word("3f4ccccd"), Some(0.8));
        // Rust parses each of these planted words as a score.
        for planted in ["3F4CCCCD", "+3000000"] {
            assert!(u32::from_str_radix(planted, 16).is_ok() && word(planted).is_none(), "{planted}");
        }
    }

    fn row(score: f32) -> Value {
        json!({"score": format!("{:08x}", score.to_bits()), "path_length": 3, "path_sha256": "aa",
               "details_score": format!("{:08x}", score.to_bits())})
    }

    /// One agreeing case with the shape its surface needs.
    fn case(surface: &str, index: usize) -> Value {
        let (channels, samples) = match surface {
            "short" => (1, 1 + index),
            "boundary" => (1, HOP * (3 + index) + index % 3 - 1),
            "channels" | "views" => (3, 600 + index),
            _ => (1, 600 + index),
        };
        let estimate = match surface {
            "unequal" if index.is_multiple_of(2) => samples + 5,
            "unequal" => samples - 5,
            _ => samples,
        };
        let shapes = if surface == "spectra" {
            json!([[2 + index, 128], [2 + index, 128]])
        } else {
            json!([[channels, samples], [channels, estimate]])
        };
        let rows: Vec<_> = (0..channels).map(|_| row(0.25)).collect();
        json!({
            "surface": surface, "recipe": {"layout": LAYOUTS[index % 4], "seed": index},
            "shapes": shapes, "samples_sha256": [format!("{surface}{index}"), "b"],
            "google": rows, "torch": {BACKENDS[0]: rows, BACKENDS[1]: rows},
            "contiguous": (surface == "views").then_some(false), "exact_tie": true, "smallest_margin": 1e-9,
            "public_refusal": {BACKENDS[0]: "RuntimeError", BACKENDS[1]: "RuntimeError"},
        })
    }

    fn all() -> Vec<Value> {
        SURFACES.iter().flat_map(|s| (0..LEAST_INPUTS).map(|i| case(s, i))).collect()
    }

    fn search(cases: &[Value]) -> Search {
        read(cases, json!({"complete": true, "cases": cases.len(), "worker_restarts": 0})).ok().unwrap()
    }

    fn read(cases: &[Value], footer: Value) -> Result<Search> {
        let header = json!({
            "schema": 1, "scorer_commit": "c", "scorer_sha256": "s", "torch": "t", "device": "d",
            "google_commit": "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94",
            "highway_commit": "7fff3c667fb62475cdfb2b6c441452c8223c1a67",
            "google_compiler": "gcc-14.2.0 glibc-2.36", "backends": BACKENDS, "seed": 1,
        });
        let lines: Vec<_> = [&header].into_iter().chain(cases).chain([&footer]).map(Value::to_string).collect();
        read_search(&lines.join("\n"))
    }

    fn hash(input: usize) -> String {
        format!("{input:064x}")
    }

    /// A comparison that the search set aside. Our path differs from Google's on the first channel.
    fn near_tie(surface: &str, index: usize) -> Value {
        let mut near = case(surface, index);
        let mut ours = row(0.251);
        ours["path_sha256"] = json!("bb");
        let mut proofs = Vec::new();
        for backend in BACKENDS {
            near["torch"][backend][0] = ours.clone();
            proofs.push(json!({
                "backend": backend, "channel": 0, "google_again": near["google"][0],
                "google_from_our_spectrograms": ours, "spectrogram_difference": 5e-4,
            }));
        }
        near["near_ties"] = json!(proofs);
        let first = 100 * index + 1000 * SURFACES.iter().position(|s| *s == surface).unwrap_or(SURFACES.len());
        near["channels_sha256"] = (0..near["google"].as_array().unwrap().len()).map(|c| hash(first + c)).collect();
        near
    }

    fn verdict(cases: &[Value], near_ties: &[Value]) -> String {
        let footer = json!({"complete": true, "cases": cases.len(), "worker_restarts": 0, "near_ties": near_ties});
        message(read(cases, footer).and_then(|search| check_scorer(&search)))
    }

    #[test]
    fn a_proven_near_tie_passes_on_every_waveform_surface() {
        for surface in SURFACES {
            let text = verdict(&all(), &[near_tie(surface, 7)]);
            if surface == "spectra" {
                assert!(text.contains("not excused here"), "{text}");
            } else {
                assert_eq!(text, "PASS", "{surface}");
            }
            // Beside the proof, it still fails among the cases, as it does in an older file.
            let text = verdict(&[all(), vec![near_tie(surface, 7)]].concat(), &[]);
            assert!(text.starts_with(&format!("FAIL {surface}: cpu/torch channel 0: another path")), "{text}");
        }
        assert!(verdict(&all(), &[near_tie("elsewhere", 7)]).contains("not excused here"));
    }

    #[test]
    fn each_mistake_in_a_near_tie_fails() {
        let nan = json!("7fc00000");
        let changes: [(&str, Value, &str); 22] = [
            ("/near_ties/1/google_from_our_spectrograms/path_sha256", json!("aa"), "another path from our"),
            ("/near_ties/1/google_from_our_spectrograms/path_length", json!(4), "another path from our"),
            ("/near_ties/1/google_from_our_spectrograms/score", row(0.251 + 2e-6)["score"].clone(), "another score"),
            ("/near_ties/1/google_from_our_spectrograms/score", json!("1"), "binary32"),
            ("/near_ties/1/google_again/path_sha256", json!("bb"), "repeat"),
            ("/near_ties/1/google_again/score", json!("3e800001"), "repeat"),
            ("/near_ties/1/spectrogram_difference", json!(1.1e-3), "more than rounding"),
            ("/near_ties/1/spectrogram_difference", json!(-1.0), "more than rounding"),
            ("/near_ties/1/spectrogram_difference", Value::Null, "readable proof"),
            // Two proofs of one path, and none of the other.
            ("/near_ties/1/backend", json!("cpu/torch"), "another path, scores"),
            // This channel has Google's path.
            ("/near_ties/1/channel", json!(1), "another path, scores"),
            ("/near_ties", json!([]), "another path, scores"),
            ("/near_ties", Value::Null, "readable proof"),
            // A near tie excuses nothing else.
            ("/torch/cpu~1torch/1", row(0.25 + 2e-6), "cpu/torch channel 1: 2.50002e-1, Google 2.5e-1"),
            ("/torch/cpu~1torch/1/path_sha256", json!("bb"), "channel 1: another path"),
            ("/torch/cpu~1torch/0/details_score", json!("3e800001"), "two public calls"),
            ("/torch/cpu~1torch/1/details_score", json!("3e800001"), "two public calls"),
            ("/channels_sha256", json!([hash(1)]), "not identified"),
            ("/channels_sha256/0", json!("x"), "not identified"),
            ("/near_ties/1/google_from_our_spectrograms/score", nan.clone(), "withheld"),
            ("/near_ties/1/google_again/score", nan, "withheld"),
            ("/error", json!("ProtocolError"), "withheld"),
        ];
        for (place, value, why) in changes {
            let mut near = near_tie("channels", 7);
            near["error"] = Value::Null;
            near["recipe"] = json!("RECIPE");
            assert_eq!(verdict(&all(), &[near.clone()]), "PASS");
            *near.pointer_mut(place).unwrap() = value;
            let text = verdict(&all(), std::slice::from_ref(&near));
            assert!(text.starts_with("FAIL ") && text.contains(why), "{place}: {text}");
            assert_eq!(text.contains("RECIPE"), !["withheld", "readable proof"].contains(&why), "{text}");
            // A proven near tie before or after it hides nothing.
            let [first, last] = [[near_tie("short", 7), near.clone()], [near, near_tie("short", 7)]];
            assert_eq!([verdict(&all(), &first), verdict(&all(), &last)], [text.clone(), text]);
        }
        let mut twice = near_tie("channels", 7);
        let proof = twice["near_ties"][0].clone();
        twice["near_ties"].as_array_mut().unwrap().push(proof);
        assert!(verdict(&all(), &[twice]).contains("3 proofs for 2 other paths"));
        let mut none = case("channels", 7);
        none["near_ties"] = json!([]);
        none["channels_sha256"] = json!([hash(1), hash(2), hash(3)]);
        assert!(verdict(&all(), &[none]).contains("without a proof"));
        let mut accepted = near_tie("unequal", 7);
        accepted["public_refusal"]["cpu/torch"] = Value::Null;
        assert!(verdict(&all(), &[accepted]).contains("accepted unequal lengths"));
    }

    #[test]
    fn near_ties_are_limited_to_three_inputs_of_each_kind() {
        let near = |surface: &str, count| (0..count).map(|i| near_tie(surface, i)).collect::<Vec<_>>();
        let mut allowed = [near("channels", 3), near("short", 3)].concat();
        // The same input again, with fewer channels.
        let mut again = near_tie("channels", 2);
        for list in ["/google", "/torch/cpu~1torch", "/torch/cuda~1cuda_fused", "/channels_sha256"] {
            again.pointer_mut(list).unwrap().as_array_mut().unwrap().truncate(2);
        }
        for side in 0..2 {
            again["shapes"][side][0] = json!(2);
            again["samples_sha256"][side] = json!("fewer");
        }
        allowed.push(again);
        assert_eq!(verdict(&all(), &allowed), "PASS");
        // An input that shares only a channel is another one.
        let mut shares = near_tie("channels", 2);
        shares["channels_sha256"][2] = json!(hash(9999));
        for extra in [shares, near_tie("channels", 3)] {
            let text = verdict(&all(), &[allowed.clone(), vec![extra]].concat());
            assert_eq!(text, "FAIL channels: near ties on more than 3 distinct inputs");
        }
    }

    #[test]
    fn near_ties_that_share_channel_hashes_share_their_samples() {
        let same = |place: Option<&str>| {
            let mut near = near_tie("channels", 7);
            if let Some(place) = place {
                *near.pointer_mut(place).unwrap() = if place.contains("shapes") { json!([[3, 9], [3, 9]]) } else { json!("c") };
            }
            near
        };
        assert_eq!(verdict(&all(), &[same(None), same(None), same(None), same(None)]), "PASS");
        for place in ["/samples_sha256/0", "/samples_sha256/1", "/shapes"] {
            let text = verdict(&all(), &[same(None), same(None), same(Some(place))]);
            assert_eq!(text, "FAIL channels: two near ties share their channel hashes but not their samples", "{place}");
        }
        // Inputs of two kinds may not share a hash either.
        let mut near = [near_tie("short", 7), near_tie("boundary", 7)];
        for near in &mut near {
            near["channels_sha256"] = json!([hash(1)]);
        }
        assert!(verdict(&all(), &near).contains("not their samples"));
        // Many inputs under one hash would otherwise count as one.
        let many: Vec<_> = (0..50)
            .map(|index| {
                let mut near = near_tie("short", index);
                near["channels_sha256"] = json!([hash(1)]);
                near
            })
            .collect();
        assert!(verdict(&all(), &many).contains("not their samples"));
    }

    #[test]
    fn a_near_tie_belongs_to_the_kind_that_it_claims() {
        let kinds = &SURFACES[..5];
        for kind in kinds {
            for label in kinds {
                let mut near = near_tie(kind, 7);
                near["surface"] = json!(label);
                let text = verdict(&all(), &[near]);
                assert!(if kind == label { text == "PASS" } else { text.contains("another kind") }, "{kind} as {label}: {text}");
            }
        }
        // Three channels of a length that fits the label.
        for (label, shapes) in [
            ("short", json!([[3, 8], [3, 8]])),
            ("boundary", json!([[3, HOP], [3, HOP]])),
            ("unequal", json!([[3, 8], [3, 9]])),
        ] {
            let mut near = near_tie("channels", 7);
            near["surface"] = json!(label);
            near["shapes"] = shapes;
            assert!(verdict(&all(), &[near]).contains("another kind"), "{label}");
        }
        // One change each to an input that otherwise fits.
        for (kind, place, value) in [
            ("short", "/shapes", json!([[1, HOP], [1, HOP]])),
            ("short", "/shapes", json!([[1, 8], [1, 9]])),
            ("short", "/contiguous", json!(false)),
            ("boundary", "/shapes", json!([[1, 2 * HOP + 2], [1, 2 * HOP + 2]])),
            ("boundary", "/shapes", json!([[1, HOP], [1, HOP + 1]])),
            ("boundary", "/contiguous", json!(false)),
            ("unequal", "/shapes", json!([[1, 8], [1, 8]])),
            ("unequal", "/shapes", json!([[1, 8], [2, 9]])),
            ("unequal", "/contiguous", json!(false)),
            ("channels", "/shapes", json!([[3, 8], [3, 9]])),
            ("views", "/shapes", json!([[3, 8], [3, 9]])),
            ("views", "/contiguous", json!(true)),
        ] {
            let mut near = near_tie(kind, 7);
            *near.pointer_mut(place).unwrap() = value.clone();
            assert!(verdict(&all(), &[near]).contains("another kind"), "{kind} {value}");
        }
    }

    #[test]
    fn a_near_tie_is_no_input_that_the_search_reached_and_finds_no_planted_mistake() {
        let mut cases = all();
        cases.remove(0);
        assert!(verdict(&cases, &[near_tie("short", 0)]).starts_with("BLOCKED short: 99 distinct"));
        let mut wrong = case("views", 90);
        wrong["torch"]["cpu/torch"][0] = row(0.5);
        let mut shortened = case("views", 7);
        shortened["torch"]["cpu/torch"][0] = row(0.5);
        let cases = [all(), vec![wrong, shortened]].concat();
        let strides = MISTAKES.iter().find(|m| m.name == "strides").unwrap();
        let run = |near: Value| {
            let footer = json!({"complete": true, "cases": cases.len(), "worker_restarts": 0, "near_ties": [near]});
            message(read(&cases, footer).and_then(|search| check_mistake(&search, strides)))
        };
        assert_eq!(run(near_tie("channels", 7)), "PASS");
        let mut unproven = near_tie("views", 7);
        unproven["near_ties"][0]["spectrogram_difference"] = json!(2e-3);
        assert!(run(unproven).contains("not proven"));
    }

    fn message(result: Result) -> String {
        match result {
            Ok(()) => "PASS".into(),
            Err(Stop::Failed(m)) => format!("FAIL {m}"),
            Err(Stop::Blocked(m)) => format!("BLOCKED {m}"),
        }
    }

    #[test]
    fn agreement_on_every_surface_passes() {
        assert_eq!(message(check_scorer(&search(&all()))), "PASS");
    }

    #[test]
    fn each_kind_of_difference_fails_and_keeps_the_first_and_shortened_inputs() {
        let changes: [(&str, &str, Value); 5] = [
            ("short", "/torch/cpu~1torch/0/score", json!("3e800100")),
            ("boundary", "/torch/cuda~1cuda_fused/0/path_sha256", json!("bb")),
            ("channels", "/torch/cpu~1torch/2/details_score", json!("3e800001")),
            ("views", "/torch/cuda~1cuda_fused/1/path_length", json!(4)),
            ("unequal", "/public_refusal/cpu~1torch", Value::Null),
        ];
        for (surface, place, value) in changes {
            let mut cases = all();
            for index in [90, 7] {
                let mut wrong = case(surface, index);
                wrong["recipe"] = json!({"wrong": index});
                *wrong.pointer_mut(place).unwrap() = value.clone();
                cases.push(wrong);
            }
            let text = message(check_scorer(&search(&cases)));
            assert!(text.starts_with(&format!("FAIL {surface}")), "{text}");
            assert!(text.contains("first differing input {\"wrong\":90}"), "{text}");
            assert!(text.contains("shortened to {\"wrong\":7}"), "{text}");
        }
    }

    #[test]
    fn one_step_beyond_the_budget_fails() {
        for (difference, fails) in [(0.9e-6, false), (1.1e-6, true)] {
            let mut cases = all();
            cases[0]["torch"]["cpu/torch"][0] = row(0.25 + difference);
            assert_eq!(check_scorer(&search(&cases)).is_err(), fails, "{difference}");
        }
    }

    #[test]
    fn a_crash_or_nonfinite_score_names_no_input() {
        for (key, value) in [("error", json!("ProtocolError")), ("google", json!([row(f32::NAN)]))] {
            let mut cases = all();
            cases[0]["recipe"] = json!("SECRET");
            cases[0][key] = value;
            let text = message(check_scorer(&search(&cases)));
            assert!(text.starts_with("FAIL short: withheld") && !text.contains("SECRET"), "{text}");
        }
    }

    #[test]
    fn a_search_that_missed_a_required_input_is_blocked() {
        for surface in SURFACES {
            let cases: Vec<_> = all().into_iter().filter(|c| c["surface"] != surface).collect();
            assert!(message(check_scorer(&search(&cases))).starts_with("BLOCKED"), "{surface}");
        }
        // One agreeing input of another kind among the right ones.
        for (kind, label, gap) in [
            ("boundary", "short", "only clips shorter than one frame"),
            ("short", "unequal", "only unequal lengths"),
        ] {
            let mut other = case(kind, 7);
            other["surface"] = json!(label);
            let text = message(check_scorer(&search(&[all(), vec![other]].concat())));
            assert!(text.starts_with("BLOCKED") && text.contains(gap), "{text}");
        }
        for (place, value, gap) in [
            ("contiguous", json!(true), "not contiguous"),
            ("smallest_margin", json!(0.5), "a near tie"),
            ("exact_tie", json!(false), "an exact tie"),
        ] {
            let mut cases = all();
            for case in &mut cases {
                case[place] = value.clone();
            }
            assert!(message(check_scorer(&search(&cases))).contains(gap), "{gap}");
        }
    }

    #[test]
    fn a_planted_mistake_must_be_found_where_expected_and_shortened() {
        let strides = MISTAKES.iter().find(|m| m.name == "strides").unwrap();
        let wrong = |surface: &str, index| {
            let mut case = case(surface, index);
            case["torch"]["cpu/torch"][0] = row(0.5);
            case
        };
        let run = |extra: Vec<Value>| message(check_mistake(&search(&[all(), extra].concat()), strides));
        assert_eq!(run(vec![wrong("views", 90), wrong("views", 7)]), "PASS");
        assert!(run(vec![]).contains("missed the planted mistake"));
        assert!(run(vec![wrong("views", 90)]).contains("did not shorten"));
        assert!(run(vec![wrong("views", 90), wrong("views", 7), wrong("short", 9)]).contains("short"));
        for (key, value) in [("error", json!("ProtocolError")), ("google", json!([row(f32::NAN), row(0.25), row(0.25)]))] {
            let crash = |index| {
                let mut case = case("views", index);
                case["recipe"] = json!("SECRET");
                case[key] = value.clone();
                case
            };
            for extra in [vec![crash(90), crash(7)], vec![wrong("views", 90), crash(8), wrong("views", 7)]] {
                let text = run(extra);
                assert!(text.contains("views: withheld") && !text.contains("SECRET"), "{text}");
            }
        }
    }

    #[test]
    fn another_reference_scorer_or_device_is_blocked() {
        let good = search(&all()).header;
        assert!(check_header(&good, "s", true).is_ok());
        assert!(check_header(&good, "other", true).is_err());
        assert!(check_header(&good, "s", false).is_err());
        let changes: [fn(&mut Header); 3] = [
            |h| h.google_commit = "0".repeat(40),
            |h| h.google_compiler = "clang-20.0.0 glibc-2.41".into(),
            |h| h.backends = vec!["cpu/torch".into()],
        ];
        for change in changes {
            let mut header = good.clone();
            change(&mut header);
            assert!(check_header(&header, "s", true).is_err());
        }
    }

    #[test]
    fn an_unfinished_search_is_blocked() {
        let text = [json!({"schema": 1}).to_string(), case("short", 0).to_string()].join("\n");
        assert!(matches!(read_search(&text), Err(Stop::Blocked(_))));
    }

    #[test]
    fn a_mistake_that_no_longer_applies_is_blocked() {
        let files = Package::from([("_nsim.py".into(), "nothing here".into())]);
        assert!(matches!(mutate(&files, &MISTAKES[0]), Err(Stop::Blocked(_))));
    }
}
