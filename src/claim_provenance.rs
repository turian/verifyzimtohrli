//! Common file hashing, argument validation and pin checks for paired claim replays.
use crate::hex::to_hex;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinPolicy {
    PinnedRelease,
    CandidateFormat,
}

/// The release whose known failures the claims pin, and the published release with every fix.
const KNOWN_VERSION: &str = "0.9.5";
pub const FIXED_VERSION: &str = "0.9.10";
pub const FIXED_WHEEL: &str = "ddfa1795d84531a0887aa6d72ebb44aa0a369d5dfce6f0ebc6bc343328ccd9c5";

/// The version and wheel to require of an observation that names version `seen`. A claim
/// that pins a known failure also accepts the published fix, and nothing else.
pub fn accepted_release<'a>(seen: &str, version: &'a str, wheel: &'a str) -> (&'a str, &'a str) {
    if version == KNOWN_VERSION && seen == FIXED_VERSION {
        (FIXED_VERSION, FIXED_WHEEL)
    } else {
        (version, wheel)
    }
}

/// The published releases that load and merge a sum of distances above one per example.
/// Leave this list alone when the pin moves: every later release must refuse such a sum.
const ACCEPT_IMPOSSIBLE_SUMS: [&str; 8] = [
    "0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7",
];

pub fn accepts_impossible_sums(version: &str) -> bool {
    ACCEPT_IMPOSSIBLE_SUMS.contains(&version)
}

/// Find the numbers of the recipe that an observation names. The archived recipe holds
/// impossible sums. We read it only from the releases that accept them, so a later
/// release cannot pass by accepting them too.
pub fn named_recipe<T>(
    sha256: &str,
    version: &str,
    recipe: impl Fn(&T) -> Vec<u8>,
    current: T,
    archived: T,
) -> Option<T> {
    if sha256 == sha256_hex(&recipe(&current)) {
        return Some(current);
    }
    (accepts_impossible_sums(version) && sha256 == sha256_hex(&recipe(&archived)))
        .then_some(archived)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProvenanceInput {
    pub wheel_sha256: Option<String>,
    pub observer_sha256: Option<String>,
    pub installation_helper_sha256: Option<String>,
}

impl ProvenanceInput {
    /// Require the pinned observer and helper, and return the digest of the wheel we were given.
    pub fn pinned_wheel(&self, observer: &str, helper: &str) -> Result<&str, String> {
        if self.observer_sha256.as_deref() != Some(observer)
            || self.installation_helper_sha256.as_deref() != Some(helper)
        {
            return Err(format!("expected observer {observer} and verify_wheel.py {helper}"));
        }
        self.wheel_sha256.as_deref().ok_or("name the installed wheel with --wheel".into())
    }
}

#[derive(Clone, Debug)]
pub struct CheckCliOptions {
    wheel_path: Option<PathBuf>,
    wheel_sha256: Option<String>,
    observer_path: Option<PathBuf>,
    observer_sha256: Option<String>,
    installation_helper_path: Option<PathBuf>,
    installation_sha256: Option<String>,
    pub pin_policy: PinPolicy,
}

pub fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn discover_installation_helper(observer_path: &Path) -> Option<PathBuf> {
    let parent = observer_path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    for candidate in [
        parent.join("installation.py"),
        parent.join("verify_wheel.py"),
        parent.join("verification/verify_wheel.py"),
    ] {
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

pub fn parse_check_args(program: &str, args: &[&str]) -> Result<CheckCliOptions, String> {
    let mut wheel_path: Option<PathBuf> = None;
    let mut wheel_sha256: Option<String> = None;
    let mut observer_path: Option<PathBuf> = None;
    let mut observer_sha256: Option<String> = None;
    let mut installation_helper_path: Option<PathBuf> = None;
    let mut installation_sha256: Option<String> = None;
    let mut allow_candidate_pins = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--wheel" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --wheel".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_path = Some(PathBuf::from(val));
            }
            "--wheel-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --wheel-sha256".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_sha256 = Some((*val).to_owned());
            }
            "--observer" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --observer".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_path = Some(PathBuf::from(val));
            }
            "--observer-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --observer-sha256".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_sha256 = Some((*val).to_owned());
            }
            "--installation-helper" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --installation-helper".into());
                };
                if installation_helper_path.is_some() || installation_sha256.is_some() {
                    return Err(
                        "duplicate --installation-helper / --installation-sha256 option".into(),
                    );
                }
                installation_helper_path = Some(PathBuf::from(val));
            }
            "--installation-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --installation-sha256".into());
                };
                if installation_helper_path.is_some() || installation_sha256.is_some() {
                    return Err(
                        "duplicate --installation-helper / --installation-sha256 option".into(),
                    );
                }
                installation_sha256 = Some((*val).to_owned());
            }
            "--allow-candidate-pins" => {
                allow_candidate_pins = true;
            }
            other => {
                return Err(format!(
                    "unsupported check option {other:?}; usage: {program} check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex>] [--installation-helper <path>|--installation-sha256 <hex>] [--allow-candidate-pins]"
                ));
            }
        }
        i += 1;
    }

    Ok(CheckCliOptions {
        wheel_path,
        wheel_sha256,
        observer_path,
        observer_sha256,
        installation_helper_path,
        installation_sha256,
        pin_policy: if allow_candidate_pins {
            PinPolicy::CandidateFormat
        } else {
            PinPolicy::PinnedRelease
        },
    })
}

pub fn resolve_cli_provenance(opts: &CheckCliOptions) -> Result<ProvenanceInput, String> {
    let wheel_sha256 = match (&opts.wheel_path, &opts.wheel_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => return Err("duplicate --wheel / --wheel-sha256 option".into()),
    };

    let observer_sha256 = match (&opts.observer_path, &opts.observer_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => return Err("duplicate --observer / --observer-sha256 option".into()),
    };

    let installation_helper_sha256 = match (
        &opts.installation_helper_path,
        &opts.installation_sha256,
        &opts.observer_path,
    ) {
        (Some(path), None, _) => Some(sha256_file(path)?),
        (None, Some(hex), _) => Some(hex.clone()),
        (None, None, Some(obs_path)) => {
            if let Some(helper) = discover_installation_helper(obs_path) {
                Some(sha256_file(&helper)?)
            } else if opts.pin_policy == PinPolicy::PinnedRelease {
                return Err(format!(
                    "missing sibling installation helper (installation.py or verify_wheel.py) beside observer {}",
                    obs_path.display()
                ));
            } else {
                None
            }
        }
        (None, None, None) => None,
        (Some(_), Some(_), _) => {
            return Err("duplicate --installation-helper / --installation-sha256 option".into());
        }
    };

    Ok(ProvenanceInput {
        wheel_sha256,
        observer_sha256,
        installation_helper_sha256,
    })
}

/// The published artifacts that a pinned replay must have used.
pub struct ReleasePins {
    pub version: &'static str,
    pub wheel: &'static str,
    pub observer: &'static str,
    /// The digest of the installed metric module, for observations that record one.
    pub module: Option<&'static str>,
    pub helper: &'static str,
}

const VERSION_LABEL: &str = "torchzimtohrli_version";

/// The first pin that a replay missed. `Display` gives the metric-state wording.
#[derive(Debug, PartialEq, Eq)]
pub enum PinRefusal {
    /// A digest that is not 64 lowercase hex digits, which every policy refuses.
    Malformed { label: &'static str, digest: String },
    Module { expected: Option<&'static str>, observed: Option<String> },
    Pin { label: &'static str, expected: &'static str, observed: Option<String> },
}

impl PinRefusal {
    pub fn is_version(&self) -> bool {
        matches!(self, Self::Pin { label, .. } if *label == VERSION_LABEL)
    }
}

impl fmt::Display for PinRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { label, digest } => {
                write!(f, "invalid {label} (expected 64 lowercase hex): {digest:?}")
            }
            Self::Module { expected, observed } => write!(
                f,
                "metric_module_sha256 mismatch: expected pinned {expected:?}, observed {observed:?}"
            ),
            Self::Pin { label, expected, observed: Some(seen) } if *label == VERSION_LABEL => {
                write!(f, "{label} mismatch: expected pinned {expected:?}, observed {seen:?}")
            }
            Self::Pin { label, expected, observed: Some(seen) } => {
                write!(f, "{label} mismatch: expected pinned {expected}, observed {seen}")
            }
            Self::Pin { label, observed: None, .. } => {
                let hint = match *label {
                    "wheel_sha256" => "--wheel or --wheel-sha256, or --allow-candidate-pins",
                    "observer_sha256" => {
                        "--observer or --observer-sha256, or --allow-candidate-pins"
                    }
                    _ => {
                        "--installation-helper, --installation-sha256, or sibling installation.py/verify_wheel.py"
                    }
                };
                write!(f, "missing CLI {label} provenance (pass {hint})")
            }
        }
    }
}

impl From<PinRefusal> for String {
    fn from(refusal: PinRefusal) -> Self {
        refusal.to_string()
    }
}

impl ReleasePins {
    /// Refuse a malformed digest under every policy. Under `PinnedRelease`, also require
    /// this release's version, metric module, wheel, observer and installation helper. The
    /// published fix replaces the version and wheel where [`accepted_release`] allows it.
    pub fn verify(
        &self,
        version: &str,
        module: Option<&str>,
        cli: &ProvenanceInput,
        policy: PinPolicy,
    ) -> Result<(), PinRefusal> {
        let (release, wheel) = accepted_release(version, self.version, self.wheel);
        let digests = [
            ("wheel_sha256", &cli.wheel_sha256, wheel),
            ("observer_sha256", &cli.observer_sha256, self.observer),
            ("installation helper sha256", &cli.installation_helper_sha256, self.helper),
        ];
        for (label, digest, _) in &digests {
            if let Some(digest) = digest.as_ref().filter(|hex| !is_lower_hex_64(hex)) {
                return Err(PinRefusal::Malformed { label, digest: digest.clone() });
            }
        }
        if policy == PinPolicy::CandidateFormat {
            return Ok(());
        }
        if version != release {
            return Err(PinRefusal::Pin {
                label: VERSION_LABEL,
                expected: release,
                observed: Some(version.into()),
            });
        }
        if module != self.module {
            return Err(PinRefusal::Module {
                expected: self.module,
                observed: module.map(str::to_owned),
            });
        }
        for (label, seen, expected) in digests {
            if seen.as_deref() != Some(expected) {
                return Err(PinRefusal::Pin { label, expected, observed: seen.clone() });
            }
        }
        Ok(())
    }
}

/// The command line of a claim that prints its inputs and judges one observation on stdin.
pub struct ClaimCli {
    pub program: &'static str,
    pub usage: &'static str,
    /// What a failure starts with on stderr.
    pub failure: &'static str,
    pub recipe: fn() -> Vec<u8>,
    pub check: fn(&str, &ProvenanceInput, PinPolicy) -> Result<String, String>,
    /// Plant the mistakes and report how many were rejected, for claims with `--controls`.
    pub controls: Option<fn() -> Result<String, String>>,
}

/// An observation is a few numbers.
const MAX_OBSERVATION: u64 = 1 << 20;

/// Read an observation, and refuse one that is too long. Reading only the start of it would
/// accept valid JSON followed by padding and then anything else.
pub fn read_observation(input: impl Read) -> Result<String, String> {
    let mut text = String::new();
    let read = input.take(MAX_OBSERVATION + 1).read_to_string(&mut text).map_err(|e| e.to_string())?;
    if read as u64 > MAX_OBSERVATION {
        return Err(format!("observation exceeds {MAX_OBSERVATION} bytes"));
    }
    Ok(text)
}

impl ClaimCli {
    pub fn main(&self) -> ExitCode {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let result = self.run(&args, io::stdin()).and_then(|out| {
            io::stdout().write_all(&out).map_err(|e| e.to_string())
        });
        match result {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("{}{message}", self.failure);
                ExitCode::FAILURE
            }
        }
    }

    fn run(&self, args: &[&str], stdin: impl Read) -> Result<Vec<u8>, String> {
        let line = |message: String| (message + "\n").into_bytes();
        match (args, self.controls) {
            (["inputs"], _) => Ok((self.recipe)()),
            (["--controls"], Some(controls)) => controls().map(line),
            (["check", rest @ ..], _) => {
                let opts = parse_check_args(self.program, rest)?;
                let cli = resolve_cli_provenance(&opts)?;
                let text = read_observation(stdin)?;
                (self.check)(&text, &cli, opts.pin_policy).map(line)
            }
            _ => Err(self.usage.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const C: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    const PINS: ReleasePins =
        ReleasePins { version: "1.2.3", wheel: A, observer: B, module: None, helper: C };

    fn pinned() -> ProvenanceInput {
        ProvenanceInput {
            wheel_sha256: Some(A.into()),
            observer_sha256: Some(B.into()),
            installation_helper_sha256: Some(C.into()),
        }
    }

    #[test]
    fn a_named_wheel_needs_the_pinned_observer_and_helper() {
        assert_eq!(pinned().pinned_wheel(B, C), Ok(A));
        let wrong = "expected observer";
        assert!(pinned().pinned_wheel(A, C).unwrap_err().starts_with(wrong));
        assert!(pinned().pinned_wheel(B, A).unwrap_err().starts_with(wrong));
        let missing = ProvenanceInput { wheel_sha256: None, ..pinned() };
        assert!(missing.pinned_wheel(B, C).unwrap_err().starts_with("name the installed wheel"));
    }

    #[test]
    fn a_pinned_release_needs_every_pin() {
        let refusal = |version: &str, module, cli: &ProvenanceInput| {
            PINS.verify(version, module, cli, PinPolicy::PinnedRelease).unwrap_err().to_string()
        };
        assert_eq!(PINS.verify("1.2.3", None, &pinned(), PinPolicy::PinnedRelease), Ok(()));
        assert!(refusal("1.2.4", None, &pinned()).starts_with("torchzimtohrli_version mismatch"));
        assert!(refusal("1.2.3", Some(A), &pinned()).starts_with("metric_module_sha256 mismatch"));
        let fields: [(&str, fn(&mut ProvenanceInput) -> &mut Option<String>); 3] = [
            ("wheel_sha256", |p| &mut p.wheel_sha256),
            ("observer_sha256", |p| &mut p.observer_sha256),
            ("installation helper sha256", |p| &mut p.installation_helper_sha256),
        ];
        for (label, field) in fields {
            for (value, text) in [
                (Some("d".repeat(64)), format!("{label} mismatch: expected pinned ")),
                (None, format!("missing CLI {label} provenance (pass --")),
                (Some("D".repeat(64)), format!("invalid {label} (expected 64 lowercase hex)")),
            ] {
                let mut cli = pinned();
                *field(&mut cli) = value.clone();
                assert!(refusal("1.2.3", None, &cli).starts_with(&text), "{label} {value:?}");
                // A candidate has no pins, but its digests must still be digests.
                let candidate = PINS.verify("9", None, &cli, PinPolicy::CandidateFormat);
                assert_eq!(candidate.is_err(), text.starts_with("invalid"), "{label} {value:?}");
            }
        }
    }

    #[test]
    fn only_a_known_failure_accepts_the_published_fix() {
        let fixed = ProvenanceInput { wheel_sha256: Some(FIXED_WHEEL.into()), ..pinned() };
        let known = ReleasePins { version: KNOWN_VERSION, ..PINS };
        let check = |pins: &ReleasePins, version: &str, cli: &ProvenanceInput| {
            pins.verify(version, None, cli, PinPolicy::PinnedRelease).is_ok()
        };
        assert!(check(&known, KNOWN_VERSION, &pinned()));
        assert!(check(&known, FIXED_VERSION, &fixed));
        // Neither release may stand in for the other, and other claims accept no fix.
        assert!(!check(&known, FIXED_VERSION, &pinned()));
        assert!(!check(&known, KNOWN_VERSION, &fixed));
        assert!(!check(&PINS, FIXED_VERSION, &fixed));
    }

    #[test]
    fn an_overlong_observation_is_refused_even_after_valid_json() {
        let padded = |length| (&b"{}"[..]).chain(io::repeat(b' ')).take(length);
        assert_eq!(read_observation(padded(MAX_OBSERVATION)).unwrap().trim_end(), "{}");
        let error = read_observation(padded(MAX_OBSERVATION).chain(&b"junk"[..])).unwrap_err();
        assert!(error.starts_with("observation exceeds"), "{error}");
    }

    #[test]
    fn the_command_line_reads_checks_and_refuses() {
        let cli = ClaimCli {
            program: "claims",
            usage: "usage: claims",
            failure: "",
            recipe: || b"recipe\n".to_vec(),
            check: |text, cli, policy| {
                (text == "good" && cli.wheel_sha256.is_some())
                    .then(|| format!("{policy:?}"))
                    .ok_or("bad".into())
            },
            controls: Some(|| Ok("planted".into())),
        };
        let run = |args: &[&str], text: &str| cli.run(args, text.as_bytes());
        assert_eq!(run(&["inputs"], ""), Ok(b"recipe\n".to_vec()));
        assert_eq!(run(&["--controls"], ""), Ok(b"planted\n".to_vec()));
        let wheel = ["check", "--wheel-sha256", A];
        assert_eq!(run(&wheel, "good"), Ok(b"PinnedRelease\n".to_vec()));
        assert_eq!(run(&wheel, "other"), Err("bad".into()));
        assert_eq!(run(&["check"], "good"), Err("bad".into()));
        assert!(run(&["check", "--other"], "good").unwrap_err().contains("usage: claims check"));
        assert_eq!(run(&[], ""), Err("usage: claims".into()));
        let plain = ClaimCli { controls: None, ..cli };
        assert_eq!(plain.run(&["--controls"], io::empty()), Err("usage: claims".into()));
    }
}
