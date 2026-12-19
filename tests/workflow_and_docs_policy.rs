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

const FORBIDDEN_ODAQ_DISCLOSURES: &[&str] = &[
    "PE_39_clapping",
    "PE_27_castanets",
    "PE_2048_MS_",
    "39_clapping.wav",
    "LP35.wav",
    "LP70.wav",
    "odaq_clapping",
    "odaq_castanets",
    "pair_idx=110",
];

fn verify_odaq_public_docs(
    odaq_md: &str,
    reference_bugs_md: &str,
    scientific_findings_md: &str,
    report_md: &str,
    report_html: &str,
) -> Result<(), String> {
    if !odaq_md.contains("exclude the recordings, ratings and individual observations") {
        return Err("docs/odaq.md missing aggregate-only disclosure policy".into());
    }
    for (name, doc) in [
        ("docs/reference-bugs.md", reference_bugs_md),
        ("docs/scientific-findings.md", scientific_findings_md),
        ("docs/report/report.md", report_md),
        ("docs/report/index.html", report_html),
    ] {
        for forbidden in FORBIDDEN_ODAQ_DISCLOSURES {
            if doc.contains(forbidden) {
                return Err(format!(
                    "{name} exposes individual ODAQ observation identifier {forbidden:?}"
                ));
            }
        }
    }
    Ok(())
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
    if release_md.contains("seven phases") || release_md.contains("three weaker")
        || !release_md.contains("`N + 4` phases") || !release_md.contains("one weakening per target")
    {
        return Err("release guide must describe the four fixed phases and each weakening".into());
    }
    if omnibus_md.contains("five separate copies") || omnibus_md.contains("Three weaken one statement")
        || !omnibus_md.contains("`N + 2` mutated copies") || !omnibus_md.contains("one weakening per target")
    {
        return Err("research guide must count two extra mutations beyond the weakenings".into());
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
    let odaq_md = include_str!("../docs/odaq.md");
    let reference_bugs_md = include_str!("../docs/reference-bugs.md");
    let scientific_findings_md = include_str!("../docs/scientific-findings.md");
    let report_md = include_str!("../docs/report/report.md");
    let report_html = include_str!("../docs/report/index.html");

    verify_odaq_public_docs(
        odaq_md,
        reference_bugs_md,
        scientific_findings_md,
        report_md,
        report_html,
    )
    .unwrap();

    // Planted-mistake negative controls: exposing an individual ODAQ trial identifier must fail.
    for leaked in [
        "PE_39_clapping/LP35.wav",
        "PE_27_castanets/PE_2048_MS_NMR10.wav",
        "odaq_clapping",
        "pair_idx=110",
    ] {
        let bad_bugs = format!("{reference_bugs_md}\n{leaked}\n");
        assert!(
            verify_odaq_public_docs(odaq_md, &bad_bugs, scientific_findings_md, report_md, report_html)
                .is_err()
        );
        let bad_findings = format!("{scientific_findings_md}\n{leaked}\n");
        assert!(
            verify_odaq_public_docs(odaq_md, reference_bugs_md, &bad_findings, report_md, report_html)
                .is_err()
        );
        let bad_report_md = format!("{report_md}\n{leaked}\n");
        assert!(
            verify_odaq_public_docs(odaq_md, reference_bugs_md, scientific_findings_md, &bad_report_md, report_html)
                .is_err()
        );
        let bad_report_html = format!("{report_html}\n{leaked}\n");
        assert!(
            verify_odaq_public_docs(odaq_md, reference_bugs_md, scientific_findings_md, report_md, &bad_report_html)
                .is_err()
        );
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

    let stale_omnibus = omnibus_md.replacen("`N + 2` mutated copies", "`N + 1` mutated copies", 1);
    assert!(verify_doc_consistency(
        check_statement_rs,
        run_controls_rs,
        release_md,
        &stale_omnibus,
        controls_md,
        profiles_md,
        readme_md,
    )
    .is_err());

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
