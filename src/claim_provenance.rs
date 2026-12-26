//! Common file hashing and argument validation for paired claim replays.
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinPolicy {
    PinnedRelease,
    CandidateFormat,
}

/// The release whose known failures the claims pin, and the published release with every fix.
const KNOWN_VERSION: &str = "0.9.5";
pub const FIXED_VERSION: &str = "0.9.7";
pub const FIXED_WHEEL: &str = "cbe9ffe0d3a02781f2e226022a6a08eaa4aa5f28831eb0162704c963d03f337d";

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
    format!("{:x}", Sha256::digest(bytes))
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
