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

/// What follows `mod` on a line that declares or opens a module.
fn module(line: &str) -> Option<&str> {
    let line = line.strip_prefix("pub(crate) ").or_else(|| line.strip_prefix("pub ")).unwrap_or(line);
    line.strip_prefix("mod ")
}

/// Drop the top-level test modules, declared or inline, and keep what follows them.
fn without_test_modules(text: &str) -> String {
    let mut code = String::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        // The attributes of one item, for example `#[cfg(test)]` and `#[path = "..."]`.
        let mut item = lines.clone();
        let mut attributes = vec![line];
        let next = item.find(|&next| {
            let attribute = line.starts_with("#[") && next.starts_with("#[");
            attributes.extend(attribute.then_some(next));
            !attribute
        });
        match next.and_then(module) {
            Some(test) if attributes.contains(&"#[cfg(test)]") => {
                if !test.ends_with(';') {
                    item.find(|&line| line == "}");
                }
                lines = item;
            }
            _ => code.extend([line, "\n"]),
        }
    }
    code
}

#[test]
fn modules_declared_after_a_test_module_are_kept() {
    let text = "mod a;\n#[cfg(test)]\nmod t;\nmod b;\n\
        #[cfg(test)]\npub(crate) mod tests {\n    mod c;\n}\nmod d;\n";
    assert_eq!(without_test_modules(text), "mod a;\nmod b;\nmod d;\n");
    let text = "#[cfg(test)]\n#[path = \"x\"]\nmod t {\n    mod c;\n}\n#[path = \"y.rs\"]\n#[cfg(test)]\nmod u;\n\
        #[path = \"z.rs\"]\nmod b;\n";
    assert_eq!(without_test_modules(text), "#[path = \"z.rs\"]\nmod b;\n");
}

/// Add `file` and every source it compiles in outside its test and Kani modules.
fn compiled_sources(root: &Path, file: &Path, sources: &mut BTreeSet<PathBuf>) {
    if !sources.insert(file.to_owned()) || file.extension().is_none_or(|e| e != "rs") {
        return;
    }
    let text = std::fs::read_to_string(root.join(file)).unwrap();
    let code = without_test_modules(&text);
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
    // Library modules reached by name. Listing lib.rs does not pull in every module.
    let library = file.starts_with("src") && !file.starts_with("src/bin");
    let mut prefixes = vec!["verifyzimtohrli::"];
    if library {
        prefixes.push("crate::");
    }
    for prefix in prefixes {
        for tail in code.split(prefix).skip(1) {
            sources.insert(PathBuf::from("src/lib.rs"));
            for name in first_segments(tail) {
                let module = PathBuf::from(format!("src/{name}.rs"));
                if root.join(&module).exists() {
                    compiled_sources(root, &module, sources);
                }
            }
        }
    }
    let mut path_attribute = None;
    // Only Kani compiles a `#[cfg(kani)]` module, not the programs these filters are for.
    let mut kani_only = false;
    for line in code.lines().map(str::trim) {
        if line == "#[cfg(kani)]" {
            kani_only = true;
            continue;
        }
        if let Some(path) = line.strip_prefix("#[path = \"").and_then(|l| l.strip_suffix("\"]")) {
            path_attribute = Some(path.to_owned());
            continue;
        }
        let module = module(line).and_then(|l| l.strip_suffix(';'));
        if let Some(name) = module.filter(|_| !kani_only) {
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
        kani_only = false;
        for mac in ["include_str!(\"", "include_bytes!(\""] {
            for tail in line.split(mac).skip(1) {
                compiled_sources(root, &join(tail.split('"').next().unwrap()), sources);
            }
        }
    }
}

/// The names that follow `crate::`, either one path or a braced group.
fn first_segments(tail: &str) -> Vec<&str> {
    fn name(path: &str) -> &str {
        let path = path.trim_start();
        let end = path.find(|c: char| !c.is_alphanumeric() && c != '_');
        &path[..end.unwrap_or(path.len())]
    }
    let Some(group) = tail.strip_prefix('{') else {
        return vec![name(tail)];
    };
    let mut names = vec![name(group)];
    let mut depth = 0;
    for (at, c) in group.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => break,
            '}' => depth -= 1,
            ',' if depth == 0 => names.push(name(&group[at + 1..])),
            _ => {}
        }
    }
    names
}

/// The sources of every binary that a workflow names with `--bin` or `target/debug/`.
fn named_programs(workflow: &str) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest: toml::Value = toml::from_str(include_str!("../Cargo.toml")).unwrap();
    let declared = manifest["bin"].as_array().unwrap();
    let mut programs = BTreeSet::new();
    for marker in ["--bin ", "--bin=", "target/debug/"] {
        for tail in workflow.split(marker).skip(1) {
            let end = tail.find(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
            let name = &tail[..end.unwrap_or(tail.len())];
            let program = declared
                .iter()
                .find(|bin| bin["name"].as_str() == Some(name))
                .and_then(|bin| bin["path"].as_str())
                .map_or_else(|| format!("src/bin/{name}.rs"), str::to_owned);
            assert!(root.join(&program).is_file(), "no source for binary {name:?}");
            programs.insert(program);
        }
    }
    programs.into_iter().collect()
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
    // The workflow, programs it runs without naming them, and one source to drop.
    let cases: [(&str, &[&str], &str); 5] = [
        (
            include_str!("../.github/workflows/pinned-claims.yml"),
            &[],
            "verification/restore_report.rs",
        ),
        (
            include_str!("../.github/workflows/candidate.yml"),
            // stage_candidate starts the candidate program.
            &["src/bin/candidate.rs"],
            "src/json.rs",
        ),
        (
            include_str!("../.github/workflows/sanitizer.yml"),
            &["adapters/reference/sanitizer_run.rs"],
            "src/lib.rs",
        ),
        (
            include_str!("../.github/workflows/metric-subclass.yml"),
            &[],
            "src/json.rs",
        ),
        (
            include_str!("../.github/workflows/extraction.yml"),
            &[],
            "src/json.rs",
        ),
    ];
    let check = |workflow: &str, extra: &[&str], included: &str| {
        let named = named_programs(workflow);
        let mut programs: Vec<&str> = named.iter().map(String::as_str).collect();
        programs.extend(extra);
        verify_path_filter(workflow, &programs).unwrap();
        // Planted mistake: drop one compiled file from the filter.
        let dropped = workflow.replacen(&format!("      - {included}\n"), "", 1);
        assert_ne!(dropped, workflow);
        assert_eq!(
            verify_path_filter(&dropped, &programs).unwrap_err(),
            format!("path filter misses {included}")
        );
    };
    for (workflow, extra, included) in cases {
        check(workflow, extra, included);
    }

    // The weekly workflow also compiles the library, in its mutation audits and `make kani`.
    // Its pull request filter need not cover those. We require only what the property,
    // fuzz and `weekly/bounds.rs` checks compile by path.
    let weekly = include_str!("../.github/workflows/weekly.yml");
    let programs = ["weekly/src/lib.rs", "weekly/bounds.rs"];
    verify_path_filter(weekly, &programs).unwrap();
    let dropped = weekly.replacen("      - src/alignment_step.rs\n", "", 1);
    assert_ne!(dropped, weekly);
    assert_eq!(
        verify_path_filter(&dropped, &programs).unwrap_err(),
        "path filter misses src/alignment_step.rs"
    );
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

/// Count the `uv build` commands whose output no recorded hash checks before the
/// next installation.
fn unchecked_builds(workflow: &str) -> usize {
    workflow
        .split("uv build")
        .skip(1)
        .filter(|after| {
            // wheel-claims.mk names its installation command in a variable.
            let after = after.replace("$(INSTALL)", "uv pip install");
            let before = after.split("uv pip install").next().unwrap_or_default();
            !before.contains("sha256sum --strict --check")
        })
        .count()
}

#[test]
fn every_development_wheel_is_checked_against_a_recorded_hash() {
    let workflow = include_str!("../.github/workflows/pinned-claims.yml");
    // The replay lanes install only published wheels, but a build added there must be checked too.
    let lanes = include_str!("../.github/wheel-claims.mk");
    let subclass = include_str!("../.github/workflows/metric-subclass.yml");
    assert!(workflow.contains("uv build"));
    for source in [workflow, lanes, subclass] {
        assert_eq!(unchecked_builds(source), 0);
    }
    // Planted mistake: build a wheel in the subclass workflow and install it unchecked.
    let planted = subclass.replacen("uv pip install", "uv build --wheel && uv pip install", 1);
    assert_eq!(unchecked_builds(&planted), 1);
    let printed_only = "uv build --wheel && sha256sum \"$wheel\" && uv pip install \"$wheel\"";
    assert_eq!(unchecked_builds(printed_only), 1);
    let checked_after = "uv build && uv pip install w && sha256sum --strict --check";
    assert_eq!(unchecked_builds(checked_after), 1);
    let hidden_install = "uv build && $(INSTALL) w && sha256sum --strict --check";
    assert_eq!(unchecked_builds(hidden_install), 1);
}

/// GitHub reports a failed step or job as a success when it may continue on error.
fn may_hide_a_failure(workflow: &Value) -> bool {
    let set = |part: &Value| part.get("continue-on-error").is_some();
    workflow["jobs"].as_object().unwrap().values().any(|job| {
        set(job) || job["steps"].as_array().is_some_and(|steps| steps.iter().any(set))
    })
}

#[test]
fn no_workflow_hides_a_failed_step_or_job() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    // A composite action could hide a failure too. We have none to read.
    assert!(!root.join("action.yml").exists() && !root.join(".github/actions").exists());
    let mut read = 0;
    for entry in std::fs::read_dir(root.join(".github/workflows")).unwrap() {
        let path = entry.unwrap().path();
        let mut workflow = parse_yaml(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(!may_hide_a_failure(&workflow), "{}", path.display());
        // Planted mistake: the same workflow with one job that may fail.
        let job = workflow["jobs"].as_object_mut().unwrap().values_mut().next().unwrap();
        job["continue-on-error"] = Value::Bool(true);
        assert!(may_hide_a_failure(&workflow), "{}", path.display());
        read += 1;
    }
    assert!(read > 0);
    let step = "jobs: {a: {steps: [{run: 'false', continue-on-error: '${{ true }}'}]}}";
    assert!(may_hide_a_failure(&parse_yaml(step).unwrap()));
}

/// Count the curl commands that may give up before two minutes. curl doubles its wait from one
/// second, so seven retries wait 127 seconds, and it does not retry a 404. A fixed
/// `--retry-delay` would replace those growing waits. In Rust and Python we look for the program
/// name "curl"; elsewhere for the word. A command ends where the next one starts.
fn short_retries(source: &str, code: bool) -> usize {
    let uncommented = |line: &str| {
        let line = format!(" {line}");
        let line = line.split(" #").next().unwrap_or_default();
        line.split(" //").next().unwrap_or_default().to_owned()
    };
    let mut text = source.lines().map(uncommented).collect::<Vec<_>>().join("\n");
    if code {
        text = text.replace('\'', "\"").replace("\"curl\"", " @curl ");
    }
    let words: Vec<_> = text
        .split(|c: char| c.is_whitespace() || "\"',;&|()[]".contains(c))
        .filter(|word| !word.is_empty())
        .collect();
    let at_least = |options: &[&str], name: &str, least: u32| {
        let given = options.windows(2).filter(|pair| pair[0] == name);
        let given: Vec<_> = given.map(|pair| pair[1].parse::<u32>().unwrap_or(0)).collect();
        !given.is_empty() && given.iter().all(|&value| value >= least)
    };
    words
        .split(|word| if code { *word == "@curl" } else { word.ends_with("curl") })
        .skip(1)
        .filter(|options| {
            let harmless = matches!(options.first(), Some(&("--version" | "=>")));
            let patient = at_least(options, "--retry", 7)
                && at_least(options, "--retry-max-time", 180)
                && !options.contains(&"--retry-delay");
            !harmless && !patient
        })
        .count()
}

/// Read every workflow, script, Rust and Python file below `dir`.
fn download_sources(dir: &Path, sources: &mut Vec<(PathBuf, String)>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if path.is_dir() {
            if name == ".github" || !(name.starts_with('.') || name == "target") {
                download_sources(&path, sources);
            }
        } else if [".yml", ".yaml", ".sh", ".mk", "Makefile", ".rs", ".py"]
            .iter()
            .any(|end| name.ends_with(end))
        {
            sources.push((path.clone(), std::fs::read_to_string(&path).unwrap()));
        }
    }
}

#[test]
fn a_short_or_missing_retry_is_found_in_every_form() {
    const URL: &str = "https://example.org/x";
    const LONG: &str = "--retry 7 --retry-max-time 180";
    for command in [
        format!("curl -fsSL -o x {URL}"),
        format!("curl -fsSL --retry 2 -o x {URL}"),
        format!("curl --proto '=https' -fsSL -o x {URL}"),
        format!("curl {URL} -o x"),
        format!("curl {URL} --retry 6 --retry-max-time 180 -o x"),
        format!("curl \\\n  -q {URL}"),
        format!("x=$(curl -fsS {URL})"),
        format!("/usr/bin/curl -O {URL}"),
        format!("curl -O --retry 7 {URL}"),
        format!("curl -O --retry 7 --retry-max-time 60 {URL}"),
        format!("curl -O {LONG} --retry 2 {URL}"),
        format!("curl -O {LONG} --retry-delay 1 {URL}"),
        format!("curl -O {URL} # {LONG}"),
        format!("curl -O {URL}\n# {LONG}"),
        format!("curl -O {URL} && curl -O {LONG} {URL}"),
        format!("curl -O {LONG} {URL}\ncurl -O {URL}"),
    ] {
        assert_eq!(short_retries(&command, false), 1, "{command}");
    }
    for command in [
        format!("curl -O {LONG} {URL}"),
        format!("curl {URL} -O {LONG}"),
        format!("curl -O --retry 9 --retry-max-time 600 {URL}"),
        "curl --version".to_owned(),
        "# curl --retry 2 gave up too soon".to_owned(),
        "make # then curl -O x".to_owned(),
    ] {
        assert_eq!(short_retries(&command, false), 0, "{command}");
    }
    let long = r#""--retry", "7", "--retry-max-time", "180""#;
    for command in [
        format!(r#"run(&["curl", "-fsSL", "{URL}"])"#),
        format!(r#"subprocess.run(["curl", "-fsSL", "--retry", "2", "{URL}"])"#),
        format!(r#"subprocess.run(['curl', '-fsSL', '{URL}'])"#),
        format!(r#"Command::new("curl").arg("{URL}")"#),
        format!(r#"Command::new("curl").arg("{URL}") // {long}"#),
        format!(r#"run(&["curl", "{URL}"]); run(&["curl", {long}, "{URL}"])"#),
    ] {
        assert_eq!(short_retries(&command, true), 1, "{command}");
    }
    for command in [
        format!(r#"run(&["curl", {long}, "{URL}"])"#),
        format!(r#"Command::new("curl").arg("{URL}").args([{long}])"#),
        r#"run(&["curl", "--version"])"#.to_owned(),
        r#"// Command::new("curl") needs a retry"#.to_owned(),
        r#"match tool { "curl" => return }"#.to_owned(),
    ] {
        assert_eq!(short_retries(&command, true), 0, "{command}");
    }
}

#[test]
fn every_curl_download_outlasts_a_one_minute_outage() {
    let mut sources = Vec::new();
    download_sources(Path::new(env!("CARGO_MANIFEST_DIR")), &mut sources);
    let mut checked = 0;
    for (path, source) in &sources {
        // The advisory audit asks live services and downloads no pinned file. This file plants
        // short retries.
        if path.ends_with("scripts/dependencies.rs") || path.ends_with(file!()) {
            continue;
        }
        let code = path.extension().is_some_and(|end| end == "rs" || end == "py");
        assert_eq!(short_retries(source, code), 0, "{}", path.display());
        // Weaken each download in turn.
        for (at, option) in source.match_indices("--retry-max-time") {
            checked += 1;
            let weak = format!("{}--max-time{}", &source[..at], &source[at + option.len()..]);
            assert_eq!(short_retries(&weak, code), 1, "{}", path.display());
        }
    }
    assert!(checked >= 27, "found only {checked} downloads");
}

/// The expressions that differ between any two pushes to main.
const OWN_GROUP: [&str; 3] = [
    "github.ref == 'refs/heads/main' && github.sha || github.ref",
    "github.event_name == 'pull_request' && github.ref || github.run_id",
    "github.event.pull_request.number || github.event_name == 'push' && github.sha || github.ref",
];

/// GitHub keeps one waiting run per group, so main pushes in one group cancel each other.
fn verify_main_runs_are_kept(workflow: &str) -> Result<(), String> {
    let workflow = parse_yaml(workflow)?;
    let Some(concurrency) = workflow.get("concurrency") else {
        return Ok(());
    };
    // `concurrency: NAME` is short for a group of that name.
    let group = concurrency.as_str().or_else(|| concurrency["group"].as_str()).ok_or("no concurrency group")?;
    let own_group = group
        .split("${{")
        .skip(1)
        .any(|tail| tail.split_once("}}").is_some_and(|(expression, _)| OWN_GROUP.contains(&expression.trim())));
    if workflow["on"].get("push").is_some() && !own_group {
        return Err(format!("main pushes share the group {group}"));
    }
    Ok(())
}

#[test]
fn every_main_commit_keeps_its_own_run() {
    let mut pushed = 0;
    for entry in std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows")).unwrap() {
        let path = entry.unwrap().path();
        // Only the newest site matters, so a newer publication may replace a waiting one.
        if path.ends_with("pages.yml") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        verify_main_runs_are_kept(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        pushed += usize::from(parse_yaml(&text).unwrap()["on"].get("push").is_some());
    }
    assert!(pushed > 3);
    // Planted mistakes: the group that main pushes used to share, a commit used only for pull
    // requests, and the short form.
    for shared in [
        "\n  group: ci-${{ github.ref }}",
        "\n  group: ci-${{ github.event_name == 'pull_request' && github.sha || github.ref }}",
        " ci-${{ github.ref }}",
    ] {
        let workflow = format!("on: {{push: {{branches: [main]}}}}\nconcurrency:{shared}\n");
        let error = verify_main_runs_are_kept(&workflow).unwrap_err();
        assert!(error.starts_with("main pushes share the group ci-"), "{error}");
    }
}
