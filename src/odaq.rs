//! Shared validation for the full ODAQ study and raw channel distances.
use crate::{compare::Budget, json::{is_blank, parse_record}};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

pub const VERSION: &str = "odaq-v1-bsu";
pub const TRIALS: usize = 30;
pub const DEFAULT_HUB_DATASET: &str = "turian/ODAQ-Collection";
pub const DEFAULT_HUB_REVISION: &str = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b";
pub const DEFAULT_HUB_TAG: &str = "zenodo-23425817";
pub const EXPLICIT_ZENODO_SOURCE: &str = "zenodo";
const PER_TRIAL: usize = 7;
const GOOGLE_SCALE: f64 = (1 << 24) as f64;

/// Both profiles promise binary32. Google returns 1 - s for clamped binary32
/// similarity s. For s >= 1/2, s is a multiple of 2^-24 and subtraction is
/// exact (Sterbenz). Otherwise rounding to nearest puts the result in
/// [1/2, 1], where consecutive binary32 values are spaced 2^-24 apart.
/// Both profiles accept IEEE 754 `-0.0` within `[0.0, 1.0]` so downstream
/// bit-level comparators preserve and detect sign-bit differences on zero.
pub fn valid_distance(d: f64, google: bool) -> bool {
    (0.0..=1.0).contains(&d)
        && f64::from(d as f32) == d
        && (!google || (d * GOOGLE_SCALE).fract() == 0.0)
}

/// Exact stereo RMS order and ties for channels validated with `google = true`.
/// With q = 2^24 d, RMS² = (q₀² + q₁²) / 2^49. The numerator is at most
/// 2^49, so binary64 squares, sum and halving are exact. Distinct squared
/// RMS values differ by at least 2^-49. Dividing by the sum of the roots
/// (at most 2) leaves a gap of at least 2^-50, wider than a binary64
/// rounding interval on [0, 1]. Thus rounding the roots preserves order.
/// Returns `None` if either channel lies outside the Google distance domain.
pub fn checked_google_rank_key(channels: [f64; 2]) -> Option<u64> {
    if !channels.iter().all(|&d| valid_distance(d, true)) {
        return None;
    }
    let [l, r] = channels.map(|d| (d * GOOGLE_SCALE) as u64);
    Some(l * l + r * r)
}

#[derive(Deserialize)]
pub struct Manifest {
    pub version: String,
    pub sample_rate: u32,
    pub pairs: Vec<Pair>,
}

#[derive(Deserialize)]
pub struct Pair {
    pub id: String,
    pub reference_sha256: String,
    pub estimate_sha256: String,
    pub channels: u32,
    pub samples_per_channel: u64,
    pub mos: f64,
    pub ratings: u32,
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

fn trial_id(id: &str) -> Option<&str> {
    let (trial, file) = id.split_once('/')?;
    let stem = file.strip_suffix(".wav")?;
    let valid = |s: &str| {
        !s.is_empty() && !s.starts_with('.')
            && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    };
    (valid(trial) && valid(stem) && !stem.eq_ignore_ascii_case("reference")).then_some(trial)
}

pub fn validate_manifest(manifest: &Manifest) -> Result<(), String> {
    if manifest.version != VERSION || manifest.sample_rate != 48_000 {
        return Err("wrong study or sample rate".into());
    }
    if manifest.pairs.len() != TRIALS * PER_TRIAL {
        return Err("expected 210 manifest pairs".into());
    }
    let mut trials = HashMap::new();
    let mut ids = HashSet::new();
    for pair in &manifest.pairs {
        let id = &pair.id;
        let trial = trial_id(id).ok_or_else(|| format!("invalid trial/file ID {id}"))?;
        if pair.channels != 2 || pair.samples_per_channel == 0 || pair.ratings != 42
            || !(0.0..=100.0).contains(&pair.mos) || pair.mos.is_sign_negative()
            || !digest(&pair.reference_sha256) || !digest(&pair.estimate_sha256)
        {
            return Err(format!("{id}: invalid stereo metadata, digest or ratings"));
        }
        let (count, reference, samples) = trials.entry(trial)
            .or_insert((0usize, &pair.reference_sha256, pair.samples_per_channel));
        if *reference != &pair.reference_sha256 || *samples != pair.samples_per_channel {
            return Err(format!("{id}: inconsistent trial reference or length"));
        }
        *count += 1;
        if !ids.insert(id) {
            return Err(format!("{id}: duplicate pair"));
        }
    }
    if trials.len() != TRIALS || trials.values().any(|(n, _, _)| *n != PER_TRIAL) {
        return Err("expected 30 trials with 7 non-reference files each".into());
    }
    Ok(())
}

// The v1 comparison envelope. Here we can check the score rules before
// independently measured reference operands exist.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    version: u32,
    id: String,
    budgets: Vec<Budget>,
}

pub struct ScorePolicy {
    pub id: String,
    pub channel: Budget,
    pub rms: Option<Budget>,
}

pub fn score_policy(raw: &[u8]) -> Result<ScorePolicy, &'static str> {
    let p: Policy = parse_record(raw).map_err(|_| "invalid score policy")?;
    if p.version != 1 || is_blank(&p.id) {
        return Err("invalid score policy version or ID");
    }
    let mut channel = None;
    let mut reduced = None;
    for b in p.budgets {
        if b.units != "dimensionless"
            || !Budget::valid_allowance(b.absolute, b.relative)
        {
            return Err("invalid score units or allowance");
        }
        match b.field.as_str() {
            "channel_distance" if channel.is_none() => channel = Some(b),
            "distance" if reduced.is_none() => reduced = Some(b),
            _ => return Err("unexpected or duplicate score rule"),
        }
    }
    Ok(ScorePolicy {
        id: p.id,
        channel: channel.ok_or("missing channel_distance rule")?,
        rms: reduced,
    })
}

#[cfg(kani)]
#[path = "proofs/odaq.rs"]
mod proofs;

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_HUB_DATASET, DEFAULT_HUB_REVISION, DEFAULT_HUB_TAG, EXPLICIT_ZENODO_SOURCE,
        Manifest, Pair, VERSION, checked_google_rank_key, score_policy, valid_distance,
        validate_manifest,
    };
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Whole conditions, so that an added `|| true` or a dropped clause fails.
    const HUB_IF: &str = "(inputs.full_odaq || inputs.google_variation) && steps.odaq_source.outputs.source == 'hub'";
    const ZENODO_IF: &str = "(inputs.full_odaq || inputs.google_variation) && steps.odaq_source.outputs.source == 'zenodo'";
    const HISTORICAL_MANIFEST: &str =
        "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d";

    // The workflow's bash guard decides this. These mirror it for the default.
    #[derive(Debug, PartialEq, Eq)]
    enum OdaqSource {
        Hub,
        Zenodo,
    }

    fn is_valid_hub_revision(revision: &str) -> bool {
        revision.len() == 40
            && revision
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    }

    fn select_source(odaq_source: &str) -> Result<OdaqSource, &'static str> {
        if odaq_source == EXPLICIT_ZENODO_SOURCE {
            Ok(OdaqSource::Zenodo)
        } else if is_valid_hub_revision(odaq_source) {
            Ok(OdaqSource::Hub)
        } else {
            Err("bad_revision")
        }
    }

    fn reads_unvalidated_source(value: &serde_json::Value) -> bool {
        use serde_json::Value;
        match value {
            Value::String(text) => {
                let compact = text.to_ascii_lowercase().replace(char::is_whitespace, "");
                compact.contains("inputs.odaq_source")
                    || compact.contains("inputs['odaq_source']")
                    || compact.contains("inputs[\"odaq_source\"]")
            }
            Value::Array(items) => items.iter().any(reads_unvalidated_source),
            Value::Object(map) => map.values().any(reads_unvalidated_source),
            _ => false,
        }
    }

    fn verify_reference_workflow_source_policy(workflow_yaml: &str) -> Result<(), String> {
        let mut doc: serde_yaml_ng::Value =
            serde_yaml_ng::from_str(workflow_yaml).map_err(|e| format!("invalid yaml: {e}"))?;
        doc.apply_merge()
            .map_err(|e| format!("invalid yaml merge: {e}"))?;
        let mut root = serde_json::to_value(doc).map_err(|e| format!("invalid yaml value: {e}"))?;

        let input = root
            .pointer("/on/workflow_dispatch/inputs/odaq_source")
            .ok_or_else(|| "missing on.workflow_dispatch.inputs.odaq_source".to_owned())?;
        if input.get("type").and_then(serde_json::Value::as_str) != Some("string") {
            return Err("odaq_source input must have type string".to_owned());
        }
        if input.get("required").and_then(serde_json::Value::as_bool) != Some(true) {
            return Err("odaq_source input must be required".to_owned());
        }
        let default = input
            .get("default")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "missing string default on workflow_dispatch".to_owned())?;
        if default == EXPLICIT_ZENODO_SOURCE {
            return Err("workflow_dispatch default must not be zenodo".to_owned());
        }
        if default != DEFAULT_HUB_REVISION {
            return Err("workflow_dispatch default is not the pinned Hub commit".to_owned());
        }
        if select_source(default) != Ok(OdaqSource::Hub) {
            return Err("workflow_dispatch default failed Hub source selection".to_owned());
        }
        let description = input
            .get("description")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "missing description on workflow_dispatch".to_owned())?;
        if !description.contains(DEFAULT_HUB_DATASET)
            || !description.contains(EXPLICIT_ZENODO_SOURCE)
            || !description.contains("disabled by default")
        {
            return Err(format!(
                "workflow_dispatch description must document {DEFAULT_HUB_DATASET} as primary and {EXPLICIT_ZENODO_SOURCE} as disabled by default"
            ));
        }

        let steps = root
            .pointer("/jobs/smoke/steps")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| "missing jobs.smoke.steps".to_owned())?;

        let mut source_validate_index = None;
        let mut hub_fetch_index = None;
        let mut hub_stage_index = None;
        let mut hub_manifest_index = None;
        let mut hub_verify_index = None;
        let mut zenodo_index = None;

        for (index, step) in steps.iter().enumerate() {
            let id = step
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let cond = step
                .get("if")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let run = step
                .get("run")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();

            if id == "odaq_source" {
                if source_validate_index.is_some() {
                    return Err("duplicate odaq_source validation step".to_owned());
                }
                if step.get("if").is_some() {
                    return Err("odaq_source validation step must run unconditionally".to_owned());
                }
                let shell = step
                    .get("shell")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                let env = step
                    .get("env")
                    .and_then(serde_json::Value::as_object)
                    .ok_or_else(|| "odaq_source validation step missing env".to_owned())?;
                if shell != "bash"
                    || env.get("LC_ALL").and_then(serde_json::Value::as_str) != Some("C")
                    || env.get("EVENT_NAME").and_then(serde_json::Value::as_str)
                        != Some("${{ github.event_name }}")
                    || env.get("STUDY_ENABLED").and_then(serde_json::Value::as_str)
                        != Some("${{ inputs.full_odaq || inputs.google_variation }}")
                    || env.get("ODAQ_SOURCE").and_then(serde_json::Value::as_str)
                        != Some("${{ inputs.odaq_source }}")
                    || !run.contains("\"$ODAQ_SOURCE\" = \"zenodo\"")
                    || !run.contains("\"${#ODAQ_SOURCE}\" -eq 40")
                    || !run.contains("^[0-9a-f]{40}$")
                    || !run.contains("source=none")
                    || !run.contains("source=zenodo")
                    || !run.contains("source=hub")
                    || !run.contains("revision=%s")
                    || !run.contains("ODAQ acquisition failed: bad_revision")
                {
                    return Err("odaq_source validation step has invalid script or env".to_owned());
                }
                source_validate_index = Some(index);
            }
            if run.contains("benchmarks/odaq_collection.py") {
                if cond != HUB_IF {
                    return Err(
                        "Hub reader fetch must be gated on study and validated source == 'hub'"
                            .to_owned(),
                    );
                }
                hub_fetch_index = Some(index);
            }
            if run.contains("python3 -I collection.py") {
                if cond != HUB_IF {
                    return Err(
                        "Hub staging must be gated on study and validated source == 'hub'"
                            .to_owned(),
                    );
                }
                if step
                    .pointer("/env/REVISION")
                    .and_then(serde_json::Value::as_str)
                    != Some("${{ steps.odaq_source.outputs.revision }}")
                {
                    return Err(
                        "Hub staging must consume validated steps.odaq_source.outputs.revision"
                            .to_owned(),
                    );
                }
                hub_stage_index = Some(index);
            }
            if run.contains(&format!("echo '{HISTORICAL_MANIFEST}' > manifest.sha256")) {
                if cond != HUB_IF {
                    return Err(
                        "Hub manifest pin must be gated on study and validated source == 'hub'"
                            .to_owned(),
                    );
                }
                hub_manifest_index = Some(index);
            }
            if run.contains("--verify-receipt odaq") && run.contains("2>>stage.stderr") {
                if cond != HUB_IF {
                    return Err(
                        "Hub receipt verification must be gated on study and validated source == 'hub'"
                            .to_owned(),
                    );
                }
                hub_verify_index = Some(index);
            }
            if run.contains("https://zenodo.org/") || run.contains("ODAQ.zip BSU.zip odaq") {
                if cond != ZENODO_IF {
                    return Err(
                        "Zenodo staging must require study and validated source == 'zenodo'"
                            .to_owned(),
                    );
                }
                if !run.contains(&format!(
                    "echo '{HISTORICAL_MANIFEST}  odaq/manifest.json' | sha256sum -c -"
                )) {
                    return Err("Zenodo staging must check the historical manifest".to_owned());
                }
                zenodo_index = Some(index);
            }
        }

        let source_validate_index = source_validate_index
            .ok_or_else(|| "missing unconditional case-sensitive odaq_source guard".to_owned())?;
        // Exempt the one exact binding checked above. All other workflow values,
        // including job conditions and action inputs, must use validated outputs.
        root["jobs"]["smoke"]["steps"][source_validate_index]["env"]["ODAQ_SOURCE"] =
            serde_json::Value::Null;
        if reads_unvalidated_source(&root) {
            return Err("unvalidated ODAQ source outside the validation binding".to_owned());
        }
        let hub_fetch_index =
            hub_fetch_index.ok_or_else(|| "missing Hub reader fetch step".to_owned())?;
        let hub_stage_index =
            hub_stage_index.ok_or_else(|| "missing Hub staging step".to_owned())?;
        let hub_manifest_index =
            hub_manifest_index.ok_or_else(|| "missing Hub manifest pin step".to_owned())?;
        let hub_verify_index =
            hub_verify_index.ok_or_else(|| "missing Hub receipt check step".to_owned())?;
        let zenodo_index =
            zenodo_index.ok_or_else(|| "missing explicit Zenodo fallback step".to_owned())?;

        if !(source_validate_index < hub_fetch_index
            && hub_fetch_index < hub_stage_index
            && hub_stage_index < hub_manifest_index
            && hub_manifest_index < hub_verify_index
            && hub_verify_index < zenodo_index)
        {
            return Err(
                "Hub validation and staging steps must precede the explicit Zenodo fallback"
                    .to_owned(),
            );
        }
        Ok(())
    }

    #[test]
    fn default_hub_source_is_pinned_commit_and_zenodo_is_explicit_opt_in() {
        assert_eq!(DEFAULT_HUB_DATASET, "turian/ODAQ-Collection");
        assert_eq!(
            DEFAULT_HUB_REVISION,
            "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b"
        );
        assert_eq!(DEFAULT_HUB_TAG, "zenodo-23425817");
        assert_ne!(DEFAULT_HUB_REVISION, EXPLICIT_ZENODO_SOURCE);
        assert!(is_valid_hub_revision(DEFAULT_HUB_REVISION));
        assert_eq!(select_source(DEFAULT_HUB_REVISION), Ok(OdaqSource::Hub));
        assert_eq!(
            select_source(EXPLICIT_ZENODO_SOURCE),
            Ok(OdaqSource::Zenodo)
        );

        let short = &DEFAULT_HUB_REVISION[..39];
        let long = format!("{DEFAULT_HUB_REVISION}0");
        let upper = DEFAULT_HUB_REVISION.to_uppercase();
        let non_hex = format!("g{}", &DEFAULT_HUB_REVISION[1..]);
        let trailing_newline = format!("{DEFAULT_HUB_REVISION}\n");
        let leading_space = format!(" {DEFAULT_HUB_REVISION}");
        for bad in [
            "",
            "main",
            "hub",
            "hf",
            DEFAULT_HUB_TAG,
            "ZENODO",
            "zenodo ",
            " zenodo",
            "--help",
            "-h",
            "https://zenodo.org/records/10405774",
            short,
            &long,
            &upper,
            &non_hex,
            &trailing_newline,
            &leading_space,
        ] {
            assert_eq!(
                select_source(bad),
                Err("bad_revision"),
                "unexpectedly accepted odaq_source {bad:?}"
            );
            assert!(
                !is_valid_hub_revision(bad),
                "unexpectedly accepted Hub revision {bad:?}"
            );
        }
    }

    #[test]
    fn raw_source_has_exactly_one_binding_in_the_workflow() {
        let mut workflow: serde_yaml_ng::Value =
            serde_yaml_ng::from_str(include_str!("../.github/workflows/reference.yml")).unwrap();
        workflow.apply_merge().unwrap();
        let original = serde_json::to_value(workflow).unwrap();
        verify_reference_workflow_source_policy(&original.to_string()).unwrap();
        for pointer in [
            "/jobs/smoke/env/OTHER",
            "/jobs/smoke/if",
            "/jobs/smoke/timeout-minutes",
            "/jobs/smoke/steps/0/env/OTHER",
            "/jobs/smoke/steps/1/if",
            "/jobs/smoke/steps/1/run",
            "/jobs/smoke/steps/1/with/ref",
        ] {
            let mut changed = original.clone();
            let (parent, key) = pointer.rsplit_once('/').unwrap();
            changed.pointer_mut(parent).unwrap()[key] =
                serde_json::Value::from("${{ inputs.odaq_source }}");
            assert_eq!(
                verify_reference_workflow_source_policy(&changed.to_string()).unwrap_err(),
                "unvalidated ODAQ source outside the validation binding",
                "{pointer}"
            );
        }

        let mut duplicate = original;
        let steps = duplicate["jobs"]["smoke"]["steps"].as_array_mut().unwrap();
        steps.insert(1, steps[0].clone());
        assert_eq!(
            verify_reference_workflow_source_policy(&duplicate.to_string()).unwrap_err(),
            "duplicate odaq_source validation step"
        );
    }

    #[test]
    fn reference_workflow_defaults_to_pinned_hub_commit_and_gates_zenodo_opt_in() {
        let workflow = include_str!("../.github/workflows/reference.yml");
        verify_reference_workflow_source_policy(workflow).unwrap();

        let default_needle = format!("default: {DEFAULT_HUB_REVISION}");
        assert_eq!(workflow.matches(&default_needle).count(), 1);
        for mutated in [
            workflow.replacen(&default_needle, "default: zenodo", 1),
            workflow.replacen(
                &default_needle,
                &format!("default: {}", &DEFAULT_HUB_REVISION[..39]),
                1,
            ),
            workflow.replacen(
                &default_needle,
                &format!("default: {DEFAULT_HUB_REVISION}0"),
                1,
            ),
            workflow.replacen(
                &default_needle,
                &format!("default: {}", DEFAULT_HUB_REVISION.to_uppercase()),
                1,
            ),
            workflow.replacen(&default_needle, &format!("default: {DEFAULT_HUB_TAG}"), 1),
            workflow.replacen(&default_needle, "default: \"\"", 1),
            workflow.replacen(
                "steps.odaq_source.outputs.source == 'zenodo'",
                "steps.odaq_source.outputs.source == 'hub'",
                1,
            ),
            workflow.replacen(
                "steps.odaq_source.outputs.source == 'zenodo'",
                "inputs.odaq_source == 'zenodo'",
                1,
            ),
            workflow.replacen(
                "steps.odaq_source.outputs.source == 'hub'",
                "inputs.odaq_source != 'zenodo'",
                1,
            ),
            workflow.replacen(
                "        id: odaq_source\n",
                "        id: odaq_source\n        if: inputs.full_odaq || inputs.google_variation\n",
                1,
            ),
            workflow.replacen(
                "REVISION: ${{ steps.odaq_source.outputs.revision }}",
                "REVISION: ${{ inputs.odaq_source }}",
                1,
            ),
            workflow.replacen(
                "if: &hub (inputs.full_odaq || inputs.google_variation) && steps.odaq_source.outputs.source == 'hub'",
                "if: &hub steps.odaq_source.outputs.source == 'hub'",
                1,
            ),
            workflow.replacen(
                "ODAQ acquisition failed: bad_revision",
                "ODAQ acquisition failed: other",
                1,
            ),
            workflow.replacen(
                "steps.odaq_source.outputs.source == 'zenodo'",
                "steps.odaq_source.outputs.source == 'zenodo' || true",
                1,
            ),
            workflow.replacen(
                "steps.odaq_source.outputs.source == 'hub'",
                "steps.odaq_source.outputs.source == 'hub' || true",
                1,
            ),
            workflow.replacen("  odaq/manifest.json' | sha256sum -c -", "'", 1),
        ] {
            assert_ne!(mutated, workflow);
            assert!(verify_reference_workflow_source_policy(&mutated).is_err());
        }

        let hub_marker = "      - name: Fetch the shared ODAQ collection reader\n";
        let zenodo_marker =
            "      - name: Stage both original archives on this worker only (explicit opt-in fallback)\n";
        let after_zenodo_marker =
            "      - name: Validate and bind the full Google study before preparing the candidate\n";
        let (before_hub, from_hub) = workflow.split_once(hub_marker).unwrap();
        let (hub_block, from_zenodo) = from_hub.split_once(zenodo_marker).unwrap();
        let (zenodo_block, after_zenodo) = from_zenodo.split_once(after_zenodo_marker).unwrap();
        let zenodo_before_hub = format!(
            "{before_hub}{zenodo_marker}{zenodo_block}{hub_marker}{hub_block}{after_zenodo_marker}{after_zenodo}"
        );
        assert!(verify_reference_workflow_source_policy(&zenodo_before_hub).is_err());

        // Execute the exact extracted workflow bash snippet to prove case-sensitive acceptance
        // and fail-closed rejection on mixed-case Zenodo, uppercase/short/long SHAs, and whitespace.
        let mut doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(workflow).unwrap();
        doc.apply_merge().unwrap();
        let root = serde_json::to_value(doc).unwrap();
        let validate_run = root
            .pointer("/jobs/smoke/steps")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s.get("id").and_then(serde_json::Value::as_str) == Some("odaq_source"))
            .unwrap()
            .get("run")
            .unwrap()
            .as_str()
            .unwrap();
        let run_step = |event_name: &str, study_enabled: &str, input: &str| -> (Option<i32>, String, String) {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "reference-odaq-source-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            let out_file = dir.join("github_output");
            fs::write(&out_file, b"").unwrap();
            let output = Command::new("/bin/bash")
                .args(["--noprofile", "--norc", "-eo", "pipefail", "-c", validate_run])
                .env_clear()
                .env("LC_ALL", "C")
                .env("EVENT_NAME", event_name)
                .env("STUDY_ENABLED", study_enabled)
                .env("ODAQ_SOURCE", input)
                .env("GITHUB_OUTPUT", &out_file)
                .output()
                .unwrap();
            let outputs = fs::read_to_string(&out_file).unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            fs::remove_dir_all(&dir).unwrap();
            (output.status.code(), outputs, stderr)
        };
        assert_eq!(
            run_step("pull_request", "", ""),
            (Some(0), "source=none\n".to_owned(), String::new())
        );
        assert_eq!(
            run_step("push", "", ""),
            (Some(0), "source=none\n".to_owned(), String::new())
        );
        assert_eq!(
            run_step("workflow_dispatch", "true", EXPLICIT_ZENODO_SOURCE),
            (Some(0), "source=zenodo\n".to_owned(), String::new())
        );
        assert_eq!(
            run_step("workflow_dispatch", "true", DEFAULT_HUB_REVISION),
            (
                Some(0),
                format!("source=hub\nrevision={DEFAULT_HUB_REVISION}\n"),
                String::new()
            )
        );
        assert_eq!(
            run_step("workflow_dispatch", "false", DEFAULT_HUB_REVISION),
            (
                Some(0),
                format!("source=hub\nrevision={DEFAULT_HUB_REVISION}\n"),
                String::new()
            )
        );
        let upper = DEFAULT_HUB_REVISION.to_uppercase();
        let trailing_newline = format!("{DEFAULT_HUB_REVISION}\n");
        let long = format!("{DEFAULT_HUB_REVISION}0");
        for (event_name, study_enabled) in [
            ("workflow_dispatch", "true"),
            ("workflow_dispatch", "false"),
            ("pull_request", "true"),
        ] {
            for bad in [
                "ZENODO",
                "Zenodo",
                "zEnOdO",
                "HF",
                "hf",
                "zenodo ",
                " zenodo",
                "zenodo\n",
                "",
                "main",
                DEFAULT_HUB_TAG,
                upper.as_str(),
                trailing_newline.as_str(),
                &DEFAULT_HUB_REVISION[..39],
                long.as_str(),
            ] {
                let (code, outputs, stderr) = run_step(event_name, study_enabled, bad);
                assert_eq!(
                    code,
                    Some(2),
                    "expected exit 2 for ({event_name}, {study_enabled}, {bad:?})"
                );
                assert!(
                    outputs.is_empty(),
                    "must not emit output for ({event_name}, {study_enabled}, {bad:?}): {outputs:?}"
                );
                assert_eq!(
                    stderr,
                    "ODAQ acquisition failed: bad_revision\n",
                    "unexpected stderr for ({event_name}, {study_enabled}, {bad:?})"
                );
            }
        }

        let docs = include_str!("../docs/odaq.md");
        for expected in [
            DEFAULT_HUB_DATASET,
            DEFAULT_HUB_REVISION,
            DEFAULT_HUB_TAG,
            "odaq_source=zenodo",
            "disabled by default",
        ] {
            assert!(
                docs.contains(expected),
                "docs/odaq.md must document {expected}"
            );
        }
    }

    #[test]
    fn raw_distance_domains() {
        let step = 2.0_f64.powi(-24);
        for google in [false, true] {
            for d in [-0.0, 0.0, step, 0.25, 1.0 - step, 1.0] {
                assert!(valid_distance(d, google), "{d}");
            }
            for d in [
                -0.25,
                f64::from(1.0_f32.next_up()),
                0.5_f64.next_up(),
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ] {
                assert!(!valid_distance(d, google), "{d}");
            }
            assert_eq!(valid_distance(step / 2.0, google), !google);
        }
    }

    #[test]
    fn binary32_rms_merges_distinct_google_keys() {
        let a = [1.0, 0.0];
        let b = [1.0, 2.0_f64.powi(-24)];
        let rms = |[l, r]: [f64; 2]| ((l * l + r * r) / 2.0).sqrt();
        let rms32 = |[l, r]: [f32; 2]| ((l * l + r * r) / 2.0).sqrt();
        assert!(rms(a) < rms(b));
        assert_eq!(rms(a) as f32, rms(b) as f32);
        assert_eq!(rms32(a.map(|d| d as f32)), rms32(b.map(|d| d as f32)));
        assert_eq!(checked_google_rank_key(a), Some(1 << 48));
        assert_eq!(checked_google_rank_key(b), Some((1 << 48) + 1));
        assert_eq!(
            checked_google_rank_key(b),
            checked_google_rank_key([b[1], b[0]])
        );
        assert_eq!(checked_google_rank_key([1.0; 2]), Some(1 << 49));
    }

    #[test]
    fn checked_google_rank_key_rejects_invalid_and_overflowing_channels() {
        assert_eq!(checked_google_rank_key([0.0, 0.0]), Some(0));
        assert_eq!(checked_google_rank_key([-0.0, 0.0]), Some(0));
        assert_eq!(checked_google_rank_key([0.0, -0.0]), Some(0));
        assert_eq!(checked_google_rank_key([2.0_f64.powi(-24), 0.0]), Some(1));
        assert_eq!(checked_google_rank_key([1.0, 0.0]), Some(1 << 48));
        assert_eq!(checked_google_rank_key([1.0, 1.0]), Some(1 << 49));
        for bad in [
            256.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            f64::NAN,
            2.0_f64.powi(-25),
            f64::from(1.0_f32.next_up()),
            0.5_f64.next_up(),
        ] {
            assert_eq!(checked_google_rank_key([bad, 0.0]), None, "{bad}");
            assert_eq!(checked_google_rank_key([0.0, bad]), None, "{bad}");
        }
    }

    fn valid_manifest() -> Manifest {
        let pairs = (0..210)
            .map(|i| Pair {
                id: format!("trial{}/file{}.wav", i / 7, i % 7),
                reference_sha256: format!("{:064x}", i / 7 + 1),
                estimate_sha256: format!("{:064x}", 1000 + i),
                channels: 2,
                samples_per_channel: 48_000,
                mos: 50.0,
                ratings: 42,
            })
            .collect();
        Manifest {
            version: VERSION.into(),
            sample_rate: 48_000,
            pairs,
        }
    }

    #[test]
    fn validate_manifest_rejects_malformed_short_long_and_uppercase_digests() {
        let mut manifest = valid_manifest();
        assert!(validate_manifest(&manifest).is_ok());

        let valid_ref = manifest.pairs[0].reference_sha256.clone();
        let valid_est = manifest.pairs[0].estimate_sha256.clone();
        let short = "a".repeat(63);
        let long = "a".repeat(65);
        let leading_upper = format!("A{}", "a".repeat(63));
        let all_upper = "F".repeat(64);
        let non_hex = format!("g{}", "a".repeat(63));

        for bad in [
            "",
            short.as_str(),
            long.as_str(),
            leading_upper.as_str(),
            all_upper.as_str(),
            non_hex.as_str(),
        ] {
            manifest.pairs[0].reference_sha256 = bad.into();
            let err = validate_manifest(&manifest).unwrap_err();
            assert!(
                err.contains("invalid stereo metadata, digest or ratings"),
                "reference_sha256={bad:?}: {err}"
            );
            manifest.pairs[0].reference_sha256 = valid_ref.clone();

            manifest.pairs[0].estimate_sha256 = bad.into();
            let err = validate_manifest(&manifest).unwrap_err();
            assert!(
                err.contains("invalid stereo metadata, digest or ratings"),
                "estimate_sha256={bad:?}: {err}"
            );
            manifest.pairs[0].estimate_sha256 = valid_est.clone();
        }
        assert!(validate_manifest(&manifest).is_ok());
    }

    #[test]
    fn validate_manifest_and_score_policy_reject_negative_zero() {
        let mut manifest = valid_manifest();
        for valid_mos in [0.0_f64, 100.0] {
            manifest.pairs[0].mos = valid_mos;
            assert!(validate_manifest(&manifest).is_ok());
        }
        for bad_mos in [
            f64::from_bits(0x8000_0000_0000_0000),
            -1.0,
            100.0_f64.next_up(),
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            manifest.pairs[0].mos = bad_mos;
            let err = validate_manifest(&manifest).unwrap_err();
            assert!(
                err.contains("invalid stereo metadata, digest or ratings"),
                "mos={bad_mos:?}: {err}"
            );
        }
        manifest.pairs[0].mos = 50.0;
        assert!(validate_manifest(&manifest).is_ok());

        let policy_bytes = |absolute: &str, relative: &str| {
            format!(
                r#"{{"version":1,"id":"p","budgets":[{{"field":"channel_distance","units":"dimensionless","absolute":{absolute},"relative":{relative}}}]}}"#
            )
            .into_bytes()
        };
        let ok = score_policy(&policy_bytes("0.0", "0.0")).unwrap();
        assert_eq!(ok.channel.absolute.to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(ok.channel.relative.to_bits(), 0x0000_0000_0000_0000);
        // `str::trim` keeps a byte order mark, which nobody can see.
        let unnamed = String::from_utf8(policy_bytes("0.0", "0.0")).unwrap();
        let unnamed = unnamed.replace(r#""id":"p""#, "\"id\":\"\u{feff}\"");
        assert_eq!(
            score_policy(unnamed.as_bytes()).err(),
            Some("invalid score policy version or ID")
        );
        for (abs, rel) in [
            ("-0.0", "-0.0"),
            ("-0.0", "0.0"),
            ("0.0", "-0.0"),
            ("-1.0", "0.0"),
            ("0.0", "-1.0"),
        ] {
            assert_eq!(
                score_policy(&policy_bytes(abs, rel)).err(),
                Some("invalid score units or allowance"),
                "absolute={abs}, relative={rel}"
            );
        }
    }
}
