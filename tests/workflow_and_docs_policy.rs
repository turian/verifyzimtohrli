//! Workflow configuration, ODAQ disclosure, and documentation consistency policy tests.
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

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

/// Add `file` and every source it compiles in outside its test module.
fn compiled_sources(root: &Path, file: &Path, sources: &mut BTreeSet<PathBuf>) {
    if !sources.insert(file.to_owned()) || file.extension().is_none_or(|e| e != "rs") {
        return;
    }
    let text = std::fs::read_to_string(root.join(file)).unwrap();
    let code = text.split("\n#[cfg(test)]\nmod ").next().unwrap();
    let dir = file.parent().unwrap();
    // `components` drops the `.` parts; `..` needs the parent removed by hand.
    let join = |relative: &str| {
        let mut path = PathBuf::new();
        for part in dir.join(relative).components() {
            match part {
                std::path::Component::ParentDir => assert!(path.pop(), "{relative} leaves the tree"),
                other => path.push(other),
            }
        }
        path
    };
    let mut path_attribute = None;
    for line in code.lines().map(str::trim) {
        if let Some(path) = line.strip_prefix("#[path = \"").and_then(|l| l.strip_suffix("\"]")) {
            path_attribute = Some(path.to_owned());
            continue;
        }
        let module = line
            .strip_prefix("mod ")
            .or_else(|| line.strip_prefix("pub mod "))
            .and_then(|l| l.strip_suffix(';'));
        if let Some(name) = module {
            let child = match path_attribute.take() {
                Some(path) => join(&path),
                None => {
                    let sibling = join(&format!("{name}.rs"));
                    if root.join(&sibling).exists() {
                        sibling
                    } else {
                        file.with_extension("").join(format!("{name}.rs"))
                    }
                }
            };
            compiled_sources(root, &child, sources);
        }
        path_attribute = None;
        for mac in ["include_str!(\"", "include_bytes!(\""] {
            for tail in line.split(mac).skip(1) {
                compiled_sources(root, &join(tail.split('"').next().unwrap()), sources);
            }
        }
    }
}

/// A pull request that changes only a file outside the filter skips the whole workflow.
fn verify_path_filter(workflow: &str, programs: &[&str]) -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow = parse_yaml(workflow)?;
    let filters: Vec<&str> = workflow["on"]["pull_request"]["paths"]
        .as_array()
        .ok_or("missing pull request path filter")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let mut sources = BTreeSet::new();
    for program in programs {
        compiled_sources(root, Path::new(program), &mut sources);
    }
    for source in sources {
        let covered = filters.iter().any(|filter| match filter.strip_suffix("/**") {
            Some(directory) => source.starts_with(directory),
            None => source == Path::new(filter),
        });
        if !covered {
            return Err(format!("path filter misses {}", source.display()));
        }
    }
    Ok(())
}

#[test]
fn path_filtered_workflows_run_when_their_programs_change() {
    let cases: [(&str, &[&str], &str); 2] = [
        (
            include_str!("../.github/workflows/pinned-claims.yml"),
            &[
                "src/bin/installed-gradient.rs",
                "src/bin/score-laws.rs",
                "src/bin/walk-paths.rs",
                "src/bin/front-end-gradient.rs",
                "verification/autograd_edges.rs",
                "verification/metric_state.rs",
            ],
            "verification/restore_report.rs",
        ),
        (
            include_str!("../.github/workflows/candidate.yml"),
            &[
                "scripts/check_permissions.rs",
                "scripts/stage_candidate.rs",
                "src/bin/candidate.rs",
            ],
            "scripts/archive_requirements.rs",
        ),
    ];
    for (workflow, programs, included) in cases {
        verify_path_filter(workflow, programs).unwrap();
        // Planted mistake: drop one included file from the filter.
        let dropped = workflow.replacen(&format!("      - {included}\n"), "", 1);
        assert_ne!(dropped, workflow);
        assert_eq!(
            verify_path_filter(&dropped, programs).unwrap_err(),
            format!("path filter misses {included}")
        );
    }
}
