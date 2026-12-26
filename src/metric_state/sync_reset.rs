//! Totals and means of `Zimtohrli` around a manual sync and an interrupted reset.
//! See "torchzimtohrli returns a cached mean after a manual sync" in docs/reference-bugs.md.
use super::*;
use crate::json::record_from_value;
use serde::{Deserialize, Serialize};

pub(super) const VERSION: &str = "0.9.5";
pub(super) const WHEEL: &str = "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645";
pub(super) const OBSERVER: &str =
    "fba1e5652a93ba0c3203df37873bd17f2111b5dfeb8d0cbbb21c21a36b2490ad";
/// The helper for 0.9.4 rejects this wheel, which has separate Torch requirements for Python 3.15.
pub(super) const HELPER: &str = "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";
const PINS: ReleasePins = ReleasePins {
    version: VERSION,
    wheel: WHEEL,
    observer: OBSERVER,
    // The wheel digest already fixes the module, and this observer does not report it.
    module: None,
    helper: HELPER,
};
const RECIPE: &str = "metric-sync-reset-recipe-v1";
pub(super) const OBSERVATION: &str = "metric-sync-reset-observation-v1";
/// The releases whose wrong results we measured.
/// Leave this list alone when the pin moves: every later release must be right.
const PUBLISHED: [&str; 6] = ["0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5"];

/// The sum over 2 pairs in this process, and over 1 pair in the other.
#[derive(Clone, Copy, Debug)]
struct Sums {
    local: f64,
    other: f64,
}
/// The local mean is 0.125, the global mean 0.375 and the total 1.125. These and both sums
/// differ and are exact in binary, so no mistake can pass for another value.
const POSSIBLE: Sums = Sums { local: 0.25, other: 0.875 };
/// Our first sums, which archived observations name. No distance exceeds 1.
const ARCHIVED: Sums = Sums { local: 20.0, other: 70.0 };

impl Sums {
    fn local_mean(self) -> f64 {
        self.local / 2.0
    }

    fn global_mean(self) -> f64 {
        (self.local + self.other) / 3.0
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Means {
    local: f64,
    synced: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SyncedFirst {
    /// Two calls in a row before the caller unsyncs.
    synced: Vec<f64>,
    unsync_error: Option<String>,
    local: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Reset {
    interrupted: bool,
    sum: f64,
    total: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Change {
    error: Option<String>,
    sum: f64,
    total: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WhileSynced {
    update: Change,
    merge_state: Change,
    load_state_dict: Change,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    automatic: Vec<f64>,
    local_first: Means,
    synced_first: SyncedFirst,
    interrupted_reset: Reset,
    interrupted_unsync: Reset,
    while_synced: WhileSynced,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torchzimtohrli_version: String,
    observed: Observed,
}

pub(super) fn recipe() -> Vec<u8> {
    recipe_of(&POSSIBLE)
}

fn recipe_of(sums: &Sums) -> Vec<u8> {
    let recipe = json!({
        "schema": RECIPE,
        "local": {"sum": sums.local, "total": 2},
        "other": {"sum": sums.other, "total": 1},
        "samples": 4800
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Three attempted changes that all leave the local totals alone.
fn while_synced(sums: Sums, error: Option<&str>) -> WhileSynced {
    let change = Change { error: error.map(String::from), sum: sums.local, total: 2 };
    WhileSynced { update: change.clone(), merge_state: change.clone(), load_state_dict: change }
}

fn right(sums: Sums) -> Observed {
    let (local, global) = (sums.local_mean(), sums.global_mean());
    Observed {
        automatic: vec![global; 2],
        local_first: Means { local, synced: global },
        synced_first: SyncedFirst { synced: vec![global; 2], unsync_error: None, local },
        interrupted_reset: Reset { interrupted: true, sum: sums.local, total: 2 },
        interrupted_unsync: Reset { interrupted: true, sum: sums.local + sums.other, total: 3 },
        while_synced: while_synced(sums, Some("TorchMetricsUserError")),
    }
}

/// Each mean is the one cached before, `compute()` ends the sync by itself, an
/// interrupt leaves mixed totals, and changes while synced disappear without an
/// error. The automatic sync is right.
fn wrong(sums: Sums) -> Observed {
    let (local, global) = (sums.local_mean(), sums.global_mean());
    Observed {
        local_first: Means { local, synced: local },
        synced_first: SyncedFirst {
            synced: vec![global; 2],
            unsync_error: Some("TorchMetricsUserError".into()),
            local: global,
        },
        interrupted_reset: Reset { interrupted: true, sum: 0.0, total: 2 },
        // The local sum beside the global count.
        interrupted_unsync: Reset { interrupted: true, sum: sums.local, total: 3 },
        while_synced: while_synced(sums, None),
        ..right(sums)
    }
}

fn same<T: PartialEq + std::fmt::Debug>(label: &str, seen: &T, want: &T) -> Result<(), String> {
    if seen == want {
        return Ok(());
    }
    Err(format!("{label}: expected {want:?}, observed {seen:?}"))
}

fn verdict(version: &str, sums: Sums, seen: &Observed) -> Result<String, String> {
    let known = PUBLISHED.contains(&version);
    let want = if known { wrong(sums) } else { right(sums) };
    // Without a right automatic sync, a broken probe could look like the known failure.
    same("automatic sync", &seen.automatic, &want.automatic)?;
    same("compute, then sync", &seen.local_first, &want.local_first)?;
    same("sync, then compute", &seen.synced_first, &want.synced_first)?;
    same("interrupted reset", &seen.interrupted_reset, &want.interrupted_reset)?;
    same("interrupted unsync", &seen.interrupted_unsync, &want.interrupted_unsync)?;
    same("update while synced", &seen.while_synced.update, &want.while_synced.update)?;
    same("merge while synced", &seen.while_synced.merge_state, &want.while_synced.merge_state)?;
    same("load while synced", &seen.while_synced.load_state_dict, &want.while_synced.load_state_dict)?;
    Ok(if known {
        format!(
            "KNOWN FAILURE in torchzimtohrli {version}: a cached mean after a manual sync, changes lost while synced, and mixed totals after an interrupt"
        )
    } else {
        format!("PASS torchzimtohrli {version}, manual sync and interrupted reset")
    })
}

pub(super) fn check(root: &Value, cli: &ProvenanceInput, pin_policy: PinPolicy) -> Result<String, String> {
    if pin_policy == PinPolicy::CandidateFormat {
        return Err("the sync-reset check requires the pinned release wheel and observer".into());
    }
    let obs: Observation = record_from_value(root.clone())
        .map_err(|e| format!("invalid sync-reset observation: {e}"))?;
    let sha = &obs.recipe_sha256;
    let sums = named_recipe(sha, &obs.torchzimtohrli_version, recipe_of, POSSIBLE, ARCHIVED);
    let (OBSERVATION, Some(sums)) = (obs.schema.as_str(), sums) else {
        let current = sha256_hex(&recipe());
        return Err(format!("expected {OBSERVATION} and sync-reset recipe {current}"));
    };
    if obs.python.is_empty() || obs.torch.is_empty() || obs.torchmetrics.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(&PINS, &obs.torchzimtohrli_version, None, cli, pin_policy)?;
    let result = verdict(&obs.torchzimtohrli_version, sums, &obs.observed)?;
    let (_, wheel) = accepted_release(&obs.torchzimtohrli_version, PINS.version, PINS.wheel);
    Ok(format!(
        "{result}\non wheel {wheel}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
        obs.python, obs.torch, obs.torchmetrics
    ))
}

/// Plant each known wrong result on a later release, and right results on 0.9.5.
/// Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    Ok(controls_of(POSSIBLE)? + controls_of(ARCHIVED)?)
}

fn controls_of(sums: Sums) -> Result<usize, String> {
    let (right, wrong) = (|| right(sums), || wrong(sums));
    let verdict = |version: &str, seen: &Observed| verdict(version, sums, seen);
    const LATER: &str = "0.9.6";
    if !verdict(LATER, &right())?.starts_with("PASS") {
        return Err("the right results did not pass".into());
    }
    if !verdict(VERSION, &wrong())?.starts_with("KNOWN FAILURE") {
        return Err("the wrong results were not reported as a known failure".into());
    }
    let bad = wrong();
    // Dropping the cache without keeping the sync gives this rank's mean on the second call.
    let mut unsynced = right();
    unsynced.synced_first.synced[1] = sums.local_mean();
    let with = |change: fn(&mut WhileSynced, Change)| {
        let mut seen = right();
        change(&mut seen.while_synced, wrong().while_synced.update);
        seen
    };
    let planted = [
        (
            "a stale mean after a sync",
            LATER,
            Observed { local_first: bad.local_first, ..right() },
            "compute, then sync:",
        ),
        (
            "a stale mean after an unsync",
            LATER,
            Observed { synced_first: bad.synced_first, ..right() },
            "sync, then compute:",
        ),
        ("a local mean on the second call", LATER, unsynced, "sync, then compute:"),
        (
            "a half-finished reset",
            LATER,
            Observed { interrupted_reset: bad.interrupted_reset, ..right() },
            "interrupted reset:",
        ),
        (
            "a batch lost while synced",
            LATER,
            with(|seen, lost| seen.update = lost),
            "update while synced:",
        ),
        (
            "a merge lost while synced",
            LATER,
            with(|seen, lost| seen.merge_state = lost),
            "merge while synced:",
        ),
        (
            "a loaded state lost while synced",
            LATER,
            with(|seen, lost| seen.load_state_dict = lost),
            "load while synced:",
        ),
        (
            "a half-finished unsync",
            LATER,
            Observed { interrupted_unsync: bad.interrupted_unsync, ..right() },
            "interrupted unsync:",
        ),
        (
            "a wrong automatic sync",
            LATER,
            Observed { automatic: vec![sums.local_mean(); 2], ..right() },
            "automatic sync:",
        ),
        ("right results from a published release", VERSION, right(), "compute, then sync:"),
    ];
    for (name, version, seen, reason) in &planted {
        match verdict(version, seen) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with(*reason) => {}
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    Ok(planted.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_values_differ_and_the_archived_recipe_keeps_its_digest() {
        let Sums { local, other } = POSSIBLE;
        let mut values = vec![
            0.0, local, other, local + other, POSSIBLE.local_mean(), POSSIBLE.global_mean(),
            // The mean of the two ranks' means, which ignores the counts.
            (POSSIBLE.local_mean() + other) / 2.0,
        ];
        assert_eq!(values[4..6], [0.125, 0.375]);
        values.sort_by(f64::total_cmp);
        values.dedup();
        assert_eq!(values.len(), 7);
        assert_eq!(sha256_hex(&recipe_of(&ARCHIVED)), "e9a69706ef7fe520feaf5b6669ca17297b11916af5405996166796332222b423");
    }

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 20);
    }

    #[test]
    fn each_release_accepts_only_its_own_installation_helper() {
        for (pins, own, other) in [
            (&PINS, HELPER, PINNED_INSTALLATION_HELPER_SHA256),
            (&V2_RELEASE, PINNED_INSTALLATION_HELPER_SHA256, HELPER),
        ] {
            let check = |helper: &str| {
                let cli = ProvenanceInput {
                    wheel_sha256: Some(pins.wheel.into()),
                    observer_sha256: Some(pins.observer.into()),
                    installation_helper_sha256: Some(helper.into()),
                };
                verify_provenance(pins, pins.version, pins.module, &cli, PinPolicy::PinnedRelease)
            };
            assert_eq!(check(own), Ok(()));
            assert!(check(other).unwrap_err().starts_with("installation helper sha256 mismatch"));
        }
    }

    #[test]
    fn the_published_fix_must_be_right_and_name_its_own_wheel() {
        use crate::claim_provenance::{FIXED_VERSION, FIXED_WHEEL};
        let (right, wrong) = (|| right(POSSIBLE), || wrong(POSSIBLE));
        let judge_sums = |sums: Sums, version: &str, wheel: &str, observed: Observed| {
            let obs = serde_json::to_value(Observation {
                schema: OBSERVATION.into(),
                recipe_sha256: sha256_hex(&recipe_of(&sums)),
                python: "3".into(),
                torch: "2".into(),
                torchmetrics: "1".into(),
                torchzimtohrli_version: version.into(),
                observed,
            })
            .unwrap();
            let cli = ProvenanceInput {
                wheel_sha256: Some(wheel.into()),
                observer_sha256: Some(OBSERVER.into()),
                installation_helper_sha256: Some(HELPER.into()),
            };
            super::check(&obs, &cli, PinPolicy::PinnedRelease)
        };
        let judge = |version: &str, wheel: &str, observed| judge_sums(POSSIBLE, version, wheel, observed);
        // Archived observations stay readable, and each recipe requires its own values.
        let known = judge_sums(ARCHIVED, VERSION, WHEEL, super::wrong(ARCHIVED)).unwrap();
        assert!(known.starts_with("KNOWN FAILURE"));
        assert!(judge_sums(ARCHIVED, FIXED_VERSION, FIXED_WHEEL, super::right(ARCHIVED)).is_ok());
        assert!(judge_sums(ARCHIVED, VERSION, WHEEL, wrong()).is_err());
        assert!(judge_sums(POSSIBLE, VERSION, WHEEL, super::wrong(ARCHIVED)).is_err());
        let error = judge_sums(ARCHIVED, "0.9.8", FIXED_WHEEL, super::right(ARCHIVED)).unwrap_err();
        assert!(error.contains("sync-reset recipe"), "{error}");
        assert!(judge(VERSION, WHEEL, wrong()).unwrap().starts_with("KNOWN FAILURE"));
        let passed = judge(FIXED_VERSION, FIXED_WHEEL, right()).unwrap();
        assert!(passed.starts_with("PASS") && passed.contains(FIXED_WHEEL));
        let known = judge(FIXED_VERSION, FIXED_WHEEL, wrong()).unwrap_err();
        assert!(known.starts_with("compute, then sync:"), "{known}");
        for (version, wheel) in [(FIXED_VERSION, WHEEL), (VERSION, FIXED_WHEEL)] {
            let error = judge(version, wheel, right()).unwrap_err();
            assert!(error.starts_with("wheel_sha256 mismatch"), "{error}");
        }
        let error = judge("0.9.6", FIXED_WHEEL, right()).unwrap_err();
        assert!(error.starts_with("torchzimtohrli_version mismatch"), "{error}");
    }
}
