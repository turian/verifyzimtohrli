//! Workflow configuration, ODAQ disclosure, and documentation consistency policy tests.
use serde_json::Value;
use std::path::Path;

fn parse_yaml(yaml: &str) -> Result<Value, String> {
    let mut doc: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(yaml).map_err(|e| format!("invalid yaml: {e}"))?;
    doc.apply_merge()
        .map_err(|e| format!("invalid yaml merge: {e}"))?;
    serde_json::to_value(doc).map_err(|e| format!("invalid yaml value: {e}"))
}

fn contains_uv_override(value: &Value) -> bool {
    match value {
        Value::String(s) => s.contains("UV_CONFIG_FILE") || s.contains("producer-uv.toml"),
        Value::Array(items) => items.iter().any(contains_uv_override),
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| k == "UV_CONFIG_FILE" || contains_uv_override(v)),
        _ => false,
    }
}

fn verify_producer_uv_retired(
    candidate_yml: &str,
    reference_yml: &str,
    omnibus_md: &str,
) -> Result<(), String> {
    let candidate = parse_yaml(candidate_yml)?;
    let reference = parse_yaml(reference_yml)?;
    if contains_uv_override(&candidate) {
        return Err("candidate.yml must not set UV_CONFIG_FILE or reference producer-uv.toml".into());
    }
    if contains_uv_override(&reference) {
        return Err("reference.yml must not set UV_CONFIG_FILE or reference producer-uv.toml".into());
    }
    if omnibus_md.contains("../.github/producer-uv.toml") {
        return Err("docs/omnibus.md must not link to retired .github/producer-uv.toml".into());
    }
    Ok(())
}

// The low-pass anchor names describe conditions shared by many trials.
// A trial prefix, filename or explicit pair index identifies an observation.
fn verify_odaq_public_docs(path: &Path, text: &str) -> Result<(), String> {
    let lower = text.to_ascii_lowercase();
    let trial = lower.split("pe_").skip(1).any(|suffix| {
        suffix.split_once('_').is_some_and(|(number, _)| {
            !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())
        })
    });
    let index = lower
        .split("pair_idx")
        .skip(1)
        .any(|suffix| suffix.trim_start().starts_with('='));
    if trial
        || index
        || ["39_clapping.wav", "odaq_clapping", "odaq_castanets"]
            .iter()
            .any(|&name| lower.contains(name))
    {
        return Err(format!("{} exposes an ODAQ trial identifier", path.display()));
    }
    Ok(())
}

fn scan_public_path(path: &Path) {
    let kind = path.symlink_metadata().unwrap().file_type();
    if kind.is_dir() {
        for entry in path.read_dir().unwrap() {
            scan_public_path(&entry.unwrap().path());
        }
    } else {
        assert!(
            kind.is_file(),
            "expected a regular file at {}",
            path.display()
        );
        let text = std::fs::read_to_string(path).unwrap();
        verify_odaq_public_docs(path, &text).unwrap();
    }
}

fn verify_doc_consistency(
    check_statement_rs: &str,
    run_controls_rs: &str,
    release_md: &str,
    omnibus_md: &str,
    controls_md: &str,
    profiles_md: &str,
    readme_md: &str,
) -> Result<(), String> {
    if !check_statement_rs.contains("const WEAKENINGS: &[(&str, &str, &str)]")
        || !check_statement_rs.contains("const TOTAL_PHASES: u64 = WEAKENINGS.len() as u64 + 4;")
    {
        return Err("unexpected statement-checker phase constants; update doc assertions".into());
    }
    let config: Value = serde_json::from_str(include_str!("../comparator.json")).unwrap();
    let weak = check_statement_rs
        .split_once("const WEAKENINGS:")
        .and_then(|(_, tail)| tail.split_once("];"))
        .ok_or("missing statement weakening table")?.0;
    for target in config["theorem_names"].as_array().unwrap() {
        let name = target.as_str().unwrap().strip_prefix("VerifyZimtohrli.")
            .ok_or("unexpected Comparator namespace")?;
        if weak.matches(&format!("\"{name}\"")).count() != 1 {
            return Err(format!("missing or duplicate weakening for {name}"));
        }
    }
    let groups = check_statement_rs
        .split_once("const GROUPS: &[&[&str]] = &[")
        .and_then(|(_, tail)| tail.split_once("\n];"))
        .ok_or("missing groups of weakenings")?.0
        .matches("\n    &[")
        .count();
    if release_md.contains("seven phases") || release_md.contains("three weaker")
        || !release_md.contains("`N + 4` phases") || !release_md.contains("one weakening per target")
    {
        return Err("release guide must describe the four fixed phases and each weakening".into());
    }
    if omnibus_md.contains("five separate copies") || omnibus_md.contains("Three weaken one statement")
        || !omnibus_md.contains(&format!("checkout and {} mutated copies", groups + 2))
        || !omnibus_md.contains(&format!("each of the {groups} groups of weakenings"))
        || !omnibus_md.contains("one weakening per target")
    {
        return Err("research guide must count the groups of weakenings and two extra mutations".into());
    }

    if !run_controls_rs.contains("fn encode_frame") || !run_controls_rs.contains("fn decode_frame") {
        return Err("scripts/run_controls.rs missing length-prefixed framing helpers".into());
    }
    if controls_md.contains("literal NUL byte") {
        return Err("docs/controls.md still claims NUL-byte framing instead of length-prefixed frames".into());
    }
    if !controls_md.contains("length-prefixed frames") {
        return Err("docs/controls.md must document length-prefixed frames".into());
    }

    if profiles_md.contains("UNMEASURED in this ledger for every row") {
        return Err("docs/profiles.md still claims every row is UNMEASURED".into());
    }

    for heading_or_level in [
        "## Five-level evidence matrix",
        "1. Mathematical proofs",
        "2. Refinement and extraction",
        "3. Floating-point fidelity",
        "4. Installed artifact identity",
        "5. Perceptual and training usefulness",
    ] {
        if !omnibus_md.contains(heading_or_level) {
            return Err(format!("docs/omnibus.md missing {heading_or_level:?}"));
        }
    }
    if !readme_md.contains("docs/omnibus.md#five-level-evidence-matrix") {
        return Err("README.md must link to docs/omnibus.md#five-level-evidence-matrix".into());
    }
    Ok(())
}

#[test]
fn producer_uv_override_is_retired_with_negative_controls() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        !manifest_dir.join(".github/producer-uv.toml").exists(),
        ".github/producer-uv.toml must remain retired"
    );

    let candidate_yml = include_str!("../.github/workflows/candidate.yml");
    let reference_yml = include_str!("../.github/workflows/reference.yml");
    let omnibus_md = include_str!("../docs/omnibus.md");

    verify_producer_uv_retired(candidate_yml, reference_yml, omnibus_md).unwrap();

    // Planted-mistake negative controls: reintroducing UV_CONFIG_FILE or the dead link must fail.
    let bad_candidate = candidate_yml.replacen(
        "      UV_PYTHON: 3.13.18\n",
        "      UV_CONFIG_FILE: ${{ github.workspace }}/.github/producer-uv.toml\n      UV_PYTHON: 3.13.18\n",
        1,
    );
    assert_ne!(bad_candidate, candidate_yml);
    assert!(verify_producer_uv_retired(&bad_candidate, reference_yml, omnibus_md).is_err());

    let bad_reference = reference_yml.replacen(
        "          UV_PYTHON: 3.13.18\n",
        "          UV_CONFIG_FILE: ${{ github.workspace }}/.github/producer-uv.toml\n          UV_PYTHON: 3.13.18\n",
        1,
    );
    assert_ne!(bad_reference, reference_yml);
    assert!(verify_producer_uv_retired(candidate_yml, &bad_reference, omnibus_md).is_err());

    let bad_omnibus = format!("{omnibus_md}\nSee [patched](../.github/producer-uv.toml).\n");
    assert!(verify_producer_uv_retired(candidate_yml, reference_yml, &bad_omnibus).is_err());
}

#[test]
fn public_docs_enforce_odaq_aggregate_disclosure_with_negative_controls() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        include_str!("../docs/odaq.md")
            .contains("exclude the recordings, ratings and individual observations")
    );
    scan_public_path(&root.join("docs"));
    scan_public_path(&root.join("README.md"));

    let path = Path::new("docs/new/nested/report.html");
    verify_odaq_public_docs(path, "LP35.wav and LP70.wav are low-pass anchors.").unwrap();
    for leak in [
        "PE_123456789_synthetic/LP35.wav",
        "pe_1_unseen",
        "odaq_clapping",
        "odaq_castanets",
        "pair_idx=999",
        "pair_idx = 1",
    ] {
        let error = verify_odaq_public_docs(path, leak).unwrap_err();
        assert!(error.contains("nested/report.html") && !error.contains(leak));
    }
}

#[test]
fn docs_match_live_code_and_evidence_matrix_with_negative_controls() {
    let check_statement_rs = include_str!("../scripts/check_statement.rs");
    let run_controls_rs = include_str!("../scripts/run_controls.rs");
    let release_md = include_str!("../docs/release.md");
    let omnibus_md = include_str!("../docs/omnibus.md");
    let controls_md = include_str!("../docs/controls.md");
    let profiles_md = include_str!("../docs/profiles.md");
    let readme_md = include_str!("../README.md");

    verify_doc_consistency(
        check_statement_rs,
        run_controls_rs,
        release_md,
        omnibus_md,
        controls_md,
        profiles_md,
        readme_md,
    )
    .unwrap();

    // Planted-mistake negative controls: reintroducing stale doc text or dropping the matrix must fail.
    let stale_release = release_md.replacen("`N + 4` phases", "`N + 3` phases", 1);
    assert!(verify_doc_consistency(
        check_statement_rs,
        run_controls_rs,
        &stale_release,
        omnibus_md,
        controls_md,
        profiles_md,
        readme_md,
    )
    .is_err());

    // A stale number in the guide, or a new group in the code, must fail for that reason.
    let stale_copies = omnibus_md.replacen("checkout and 9 mutated copies", "checkout and 8 mutated copies", 1);
    let stale_groups = omnibus_md.replacen("each of the 7 groups", "each of the 6 groups", 1);
    let more_groups = check_statement_rs.replacen("= &[\n    &[", "= &[\n    &[],\n    &[", 1);
    for (code, guide) in [
        (check_statement_rs, stale_copies.as_str()),
        (check_statement_rs, stale_groups.as_str()),
        (more_groups.as_str(), omnibus_md),
    ] {
        assert!(code != check_statement_rs || guide != omnibus_md);
        let error = verify_doc_consistency(
            code,
            run_controls_rs,
            release_md,
            guide,
            controls_md,
            profiles_md,
            readme_md,
        )
        .unwrap_err();
        assert!(error.contains("groups of weakenings"), "{error}");
    }

    let stale_controls = controls_md.replacen("length-prefixed frames", "a literal NUL byte", 1);
    assert!(verify_doc_consistency(
        check_statement_rs,
        run_controls_rs,
        release_md,
        omnibus_md,
        &stale_controls,
        profiles_md,
        readme_md,
    )
    .is_err());

    let stale_profiles = format!("{profiles_md}\nUNMEASURED in this ledger for every row\n");
    assert!(verify_doc_consistency(
        check_statement_rs,
        run_controls_rs,
        release_md,
        omnibus_md,
        controls_md,
        &stale_profiles,
        readme_md,
    )
    .is_err());

    let unlinked_readme = readme_md.replace("docs/omnibus.md#five-level-evidence-matrix", "docs/omnibus.md");
    assert!(verify_doc_consistency(
        check_statement_rs,
        run_controls_rs,
        release_md,
        omnibus_md,
        controls_md,
        profiles_md,
        &unlinked_readme,
    )
    .is_err());
}

// Comparator compares only the theorems it names. An unnamed challenge theorem is
// frozen only if a named one restates it under no stronger hypotheses.
const BUNDLED: &[(&str, &str)] = &[
    ("forward_walk_strictly_suboptimal", "forward_walk_incomplete_and_suboptimal"),
    ("gammatone_decay_strict_bounds_and_monotone", "jasa_and_unit_interval_claims"),
    ("glasberg_moore_erb_strict_order", "jasa_and_unit_interval_claims"),
    ("level_norm_contraction_vs_reversal", "jasa_and_unit_interval_claims"),
    ("dtw_lp_quasinorm_and_exponent_separation", "jasa_and_unit_interval_claims"),
    ("dtw_diagonal_discount_unique_minimizer", "jasa_and_unit_interval_claims"),
    ("monotone_path_full_diagonal_unique", "jasa_and_unit_interval_claims"),
    ("nsim_structural_clamp_kink", "jasa_and_unit_interval_claims"),
    ("unit_interval_f32_boundary_contract", "jasa_and_unit_interval_claims"),
    ("checked_int64_add_precondition", "metric_state_checked_addition_contract"),
    ("metric_state_consistency_preserved", "metric_state_checked_addition_contract"),
];

fn unfrozen_challenge_theorems(challenge: &str, config: &str) -> Vec<String> {
    let config: Value = serde_json::from_str(config).unwrap();
    let named = |name: &str| {
        let full = format!("VerifyZimtohrli.{name}");
        config["theorem_names"]
            .as_array()
            .unwrap()
            .iter()
            .any(|target| target.as_str() == Some(&full))
    };
    challenge
        .lines()
        .filter_map(|line| line.strip_prefix("theorem "))
        .filter_map(|rest| rest.split_whitespace().next())
        .filter(|name| {
            !named(name)
                && !BUNDLED
                    .iter()
                    .any(|(part, bundle)| part == name && named(bundle))
        })
        .map(str::to_owned)
        .collect()
}

#[test]
fn comparator_freezes_every_challenge_claim() {
    let challenge = include_str!("../Challenge.lean");
    let config = include_str!("../comparator.json");
    assert_eq!(unfrozen_challenge_theorems(challenge, config), Vec::<String>::new());

    // The bundle assumes axialWeight < 2 * diagWeight, so it cannot stand in for this.
    let dropped = config.replacen(
        "    \"VerifyZimtohrli.forward_walk_incomplete_endpoint\",\n",
        "",
        1,
    );
    assert_ne!(dropped, config);
    assert_eq!(
        unfrozen_challenge_theorems(challenge, &dropped),
        ["forward_walk_incomplete_endpoint"]
    );
}
