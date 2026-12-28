//! Audit the Lean axiom reports for the score, alignment and channel models.

pub mod lean_audit;
mod scratch_dir;

use lean_audit::*;
use scratch_dir::ScratchDir;
use serde_json::{Value, json};
use std::env;
use std::path::Path;
use verifyzimtohrli::json::parse_unique_str;

const MODEL: &str = "VerifyZimtohrli.lean";
const CHANNELS: &str = "PaperChannels.lean";
const STRESS: &str = "Stress.lean";
const CHALLENGE: &str = "Challenge.lean";
const STEP_REFINEMENT: &str = "extraction/StepRefinement.lean";
const STEP_MUTANT: &str = "extraction/StepMutant.lean";
const STEP_RULES: &str = "extraction/StepRules.lean";
const STEP_CHALLENGE: &str = "extraction/StepChallenge.lean";
const WALK_BRIDGE: &str = "scripts/WalkBridge.lean";
const SOURCES: [&str; 11] = [
    MODEL,
    CHANNELS,
    STRESS,
    CHALLENGE,
    STEP_REFINEMENT,
    STEP_MUTANT,
    STEP_RULES,
    STEP_CHALLENGE,
    WALK_BRIDGE,
    "weekly/Discovery.lean",
    "weekly/Midpoint.lean",
];
const SKIP_DIRS: [&str; 5] = [".git", ".lake", "target", ".venv", "__pycache__"];
fn sources() -> impl Iterator<Item = &'static str> {
    SOURCES.into_iter()
}

const CONFIGS: [&str; 2] = ["comparator.json", "extraction/comparator.json"];

// Keep the inventories independent of both declarations and #print commands.
const REQUIRED: &[&str] = &[
    "VerifyZimtohrli.nsim_rounding_threshold",
    "VerifyZimtohrli.polarity_energy",
    "VerifyZimtohrli.mutual_zero_substitution",
    "VerifyZimtohrli.ranking_cycle_obstruction",
    "VerifyZimtohrli.backward_minimum",
    "VerifyZimtohrli.transpose_law",
    "VerifyZimtohrli.stability_gap",
    "VerifyZimtohrli.rolling_refinement",
    "VerifyZimtohrli.triangle_violation",
    "VerifyZimtohrli.resonator_bounds",
    "VerifyZimtohrli.causal_suffix",
    "VerifyZimtohrli.product_and_step",
    "VerifyZimtohrli.finite_candidates",
    "VerifyZimtohrli.diagonal_priority",
    "VerifyZimtohrli.forward_walk_incomplete_endpoint",
    "VerifyZimtohrli.forward_walk_strictly_suboptimal",
    "VerifyZimtohrli.forward_walk_incomplete_and_suboptimal",
    "VerifyZimtohrli.gammatone_decay_strict_bounds_and_monotone",
    "VerifyZimtohrli.glasberg_moore_erb_strict_order",
    "VerifyZimtohrli.level_norm_contraction_vs_reversal",
    "VerifyZimtohrli.dtw_lp_quasinorm_and_exponent_separation",
    "VerifyZimtohrli.dtw_diagonal_discount_unique_minimizer",
    "VerifyZimtohrli.monotone_path_full_diagonal_unique",
    "VerifyZimtohrli.nsim_structural_clamp_kink",
    "VerifyZimtohrli.unit_interval_f32_boundary_contract",
    "VerifyZimtohrli.jasa_and_unit_interval_claims",
    "VerifyZimtohrli.checked_int64_add_precondition",
    "VerifyZimtohrli.metric_state_consistency_preserved",
    "VerifyZimtohrli.metric_state_checked_addition_contract",
    "VerifyZimtohrli.metric_rank_prefix_bound",
    "VerifyZimtohrli.axial_priority",
    "VerifyZimtohrli.choose_spec",
    "VerifyZimtohrli.preferred_unique",
    "VerifyZimtohrli.interior_step",
    "VerifyZimtohrli.step_unique",
    "VerifyZimtohrli.step_bounds",
    "VerifyZimtohrli.walk_bounds",
    "VerifyZimtohrli.walk_exists",
    "VerifyZimtohrli.from_origin",
    "VerifyZimtohrli.route_unique",
    "VerifyZimtohrli.route_walk",
    "VerifyZimtohrli.runWalk_route",
    "VerifyZimtohrli.runWalk_spec",
    "VerifyZimtohrli.zero_fuel_rejected",
    "VerifyZimtohrli.fuel_required",
    "VerifyZimtohrli.tie_mutation",
    "VerifyZimtohrli.forced_tail_rejected",
];
const CHANNEL_CLAIMS: &[&str] = &[
    "PaperChannels.rms_mean_gap",
    "PaperChannels.duplicated_channel",
];

const STRESS_CLAIMS: &[&str] = &[
    "VerifyZimtohrli.Stress.halfDist_tri",
    "VerifyZimtohrli.Stress.half_substitution",
    "VerifyZimtohrli.Stress.cyclic_obstruction",
    "VerifyZimtohrli.Stress.runWalk_succ",
    "VerifyZimtohrli.Stress.step_local",
    "VerifyZimtohrli.Stress.walk_local",
    "VerifyZimtohrli.Stress.runWalk_local",
    "VerifyZimtohrli.Stress.single_row",
    "VerifyZimtohrli.Stress.single_column",
    "VerifyZimtohrli.Stress.walk_exists_any",
    "VerifyZimtohrli.Stress.walk_moves_tight",
    "VerifyZimtohrli.Stress.runWalk_length",
    "VerifyZimtohrli.Stress.runWalk_fuel_stable",
];

// Every required model theorem has a frozen statement, so the two cannot drift apart.
const CHALLENGE_CLAIMS: &[&str] = REQUIRED;

const EXTRACTION_CLAIMS: &[&str] = &[
    "VerifyZimtohrli.Extracted.step_interior",
    "VerifyZimtohrli.Extracted.step_boundary",
    "VerifyZimtohrli.Extracted.walk_path",
];

// The refinement also states the lemmas that its three claims use.
const REFINEMENT_THEOREMS: &[&str] = &[
    "VerifyZimtohrli.Extracted.step_choose",
    "VerifyZimtohrli.Extracted.step_interior",
    "VerifyZimtohrli.Extracted.step_boundary",
    "VerifyZimtohrli.Extracted.cell_eq",
    "VerifyZimtohrli.Extracted.runWalk_head",
    "VerifyZimtohrli.Extracted.walk_loop_path",
    "VerifyZimtohrli.Extracted.walk_path",
];

const EXTRACTION_MUTANT_CLAIMS: &[&str] = &["VerifyZimtohrli.Extracted.step_mutant"];
const NO_CLAIMS: &[&str] = &[];

// An imported library can add syntax and commands that run code. We assume,
// and have not proved, that Lean and the accepted libraries offer no such command
// beyond the words in `ESCAPES`. We read only some of their sources to choose the words.
const ALLOWED_IMPORTS: &[&str] = &[
    "Std",
    "WalkStep",
    "Plausible",
    "Init.Data.Float.Model.Float32",
    "FloatLib.Floats.Formats.BinaryInterchange.Configured",
];

// Many Lean attributes register code that later runs. Our sources use none.
const ALLOWED_ATTRIBUTES: &[&str] = &[];

const THEOREM_ERROR: &str = "theorem name repeated or outside the audited inventory";

// Comparator checks exactly the listed names, so each must be one we audit.
fn check_theorems(name: &str, config: &Value, audited: &[&str]) -> Audit<()> {
    let mut seen = std::collections::BTreeSet::new();
    if config["theorem_names"]
        .as_array()
        .is_some_and(|names| {
            names.iter().all(|v| {
                v.as_str()
                    .is_some_and(|s| audited.contains(&s) && seen.insert(s))
            })
        })
    {
        Ok(())
    } else {
        Err(format!("{name}: {THEOREM_ERROR}"))
    }
}

fn check_configs(staged: Option<&Path>) -> Audit<()> {
    // Comparator runs in a disposable directory. Always audit the checkout
    // as well, resolving only the staged path against the caller's directory.
    for (name, audited) in CONFIGS.into_iter().zip([CHALLENGE_CLAIMS, EXTRACTION_CLAIMS]) {
        let raw = read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(name))?;
        let config = check_config(name, &raw)?;
        check_theorems(name, &config, audited)?;
        if staged.is_none() {
            let first = &config["theorem_names"][0];
            for names in [json!([first, first]), json!([first, "VerifyZimtohrli.unaudited"])] {
                let mut altered = config.clone();
                altered["theorem_names"] = names;
                require_rejection(
                    check_theorems(name, &altered, audited),
                    &format!("{name}: {THEOREM_ERROR}"),
                )?;
            }
            config_controls(name, &raw, config)?;
        }
    }
    if let Some(path) = staged {
        check_config(&format!("staged {}", path.display()), &read(path)?)?;
    }
    Ok(())
}

fn expected_challenge_theorems(name: &str) -> Option<&'static [&'static str]> {
    if name == STEP_CHALLENGE {
        Some(EXTRACTION_CLAIMS)
    } else {
        None
    }
}

fn check_escapes_at(root: &Path) -> Audit<()> {
    for name in SOURCES {
        check_escapes(name, &read(&root.join(name))?, expected_challenge_theorems(name))?;
    }
    Ok(())
}

fn check_inventory_at(root: &Path) -> Audit<()> {
    for (path, required, prints, rename_target) in [
        (MODEL, REQUIRED, REQUIRED, Some("runWalk_spec")),
        (
            CHANNELS,
            CHANNEL_CLAIMS,
            CHANNEL_CLAIMS,
            Some("duplicated_channel"),
        ),
        (
            STRESS,
            STRESS_CLAIMS,
            STRESS_CLAIMS,
            Some("runWalk_fuel_stable"),
        ),
        (
            CHALLENGE,
            CHALLENGE_CLAIMS,
            NO_CLAIMS,
            Some("jasa_and_unit_interval_claims"),
        ),
        (
            STEP_REFINEMENT,
            REFINEMENT_THEOREMS,
            REFINEMENT_THEOREMS,
            Some("step_interior"),
        ),
        (
            STEP_MUTANT,
            EXTRACTION_MUTANT_CLAIMS,
            EXTRACTION_MUTANT_CLAIMS,
            Some("step_mutant"),
        ),
        (
            STEP_CHALLENGE,
            EXTRACTION_CLAIMS,
            NO_CLAIMS,
            Some("step_interior"),
        ),
        (STEP_RULES, NO_CLAIMS, NO_CLAIMS, None),
        (WALK_BRIDGE, NO_CLAIMS, NO_CLAIMS, None),
        ("weekly/Discovery.lean", NO_CLAIMS, NO_CLAIMS, None),
        ("weekly/Midpoint.lean", NO_CLAIMS, NO_CLAIMS, None),
    ] {
        let source = read(&root.join(path))?;
        check_source_inventory(path, &source, required, &[], prints, rename_target)?;
    }
    Ok(())
}

const PROBE: &str = "import VerifyZimtohrli
open VerifyZimtohrli
namespace Audit
axiom extra : True
theorem probe : True ∧ (∀ d r e, Preferred d r e (choose d r e)) :=
  ⟨extra, choose_spec⟩
end Audit
#print axioms Audit.probe
";

// With Lean's default options the stress guard must fail, and only the guard.
fn implicit_control() -> Audit<()> {
    let out = lean_output(Path::new(STRESS), true, &[])?;
    let failed = !out.status.success();
    let errors: Vec<_> = lean_messages(out)?
        .into_iter()
        .filter(|m| m["severity"] == "error")
        .collect();
    let guard = "Docstring on `#guard_msgs` does not match";
    let only_guard = errors
        .iter()
        .all(|m| m["data"].as_str().is_some_and(|s| s.contains(guard)));
    if !failed || errors.is_empty() || !only_guard {
        return Err(format!(
            "expected only the auto-bound guard to fail by default: {errors:?}"
        ));
    }
    println!("With Lean's default options, {STRESS} binds a mistyped name and its guard fails");
    Ok(())
}

/// Every check of our Lean text that needs no Lean run.
fn check_sources(root: &Path) -> Audit<()> {
    check_lean_files(root)?;
    check_inventory_at(root)?;
    check_escapes_at(root)?;
    println!(
        "Inventoried and scanned {} sources for {} escape and meta-command forms.",
        SOURCES.len(),
        ESCAPES.len() + 1,
    );
    Ok(())
}

fn audit() -> Audit<()> {
    check_configs(None)?;
    check_sources(Path::new(env!("CARGO_MANIFEST_DIR")))?;
    let model = Path::new(MODEL);
    let channels = Path::new(CHANNELS);
    let messages = lean(model, true)?;
    check(model, &messages, REQUIRED, &[])?;
    let channel_messages = lean(channels, true)?;
    check(channels, &channel_messages, CHANNEL_CLAIMS, &[])?;
    let stress = Path::new(STRESS);
    let stress_messages = lean(stress, true)?;
    check(stress, &stress_messages, STRESS_CLAIMS, &[])?;
    implicit_control()?;
    for m in messages.iter().chain(&channel_messages).chain(&stress_messages) {
        println!("{}", m["data"].as_str().unwrap());
    }
    let mut incomplete = messages.clone();
    incomplete.retain(|m| {
        !m["data"]
            .as_str()
            .unwrap()
            .starts_with("'VerifyZimtohrli.from_origin' ")
    });
    require_rejection(
        check(model, &incomplete, REQUIRED, &[]),
        "missing Lean reports: ['VerifyZimtohrli.from_origin']",
    )?;

    {
        let scratch = ScratchDir::new("check-axioms")?;
        proof_controls(&scratch.path().join("Control.lean"), PROBE)?;
    }

    check(model, &messages, REQUIRED, &[])?;
    check(channels, &channel_messages, CHANNEL_CLAIMS, &[])?;
    check(stress, &stress_messages, STRESS_CLAIMS, &[])?;
    let total = messages.len() + channel_messages.len() + stress_messages.len();
    println!(
        "Audited {total} Lean theorems. Rejected extra and shadowed axioms, missing and fake reports and auto-bound names."
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [] => audit(),
        [flag, path] if flag == "--check-config" => check_configs(Some(Path::new(path))),
        _ => Err("usage: check_axioms [--check-config STAGED_CONFIG]".into()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn our_modules_and_no_attribute_are_allowed() {
        escape_free("t", "import Std\nimport VerifyZimtohrli -- Lean\ndef important := 0").unwrap();
        assert!(escape_free("t", "@[simp] def _a := 0").unwrap_err().contains("attribute"));
    }

    #[test]
    fn audit_repository_policies_and_mutations() {
        check_configs(None).unwrap();
        check_configs(Some(Path::new("extraction/comparator.json"))).unwrap();
    }

    #[test]
    fn reject_linked_lean_sources_and_directories() {
        use std::os::unix::fs::symlink;

        let scratch = ScratchDir::new("check-axioms").unwrap();
        for rel in SOURCES {
            let path = scratch.path().join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "-- placeholder\n").unwrap();
        }
        fs::write(scratch.path().join("AGENTS.md"), "").unwrap();
        for alias in ["CLAUDE.md", ".cursorrules"] {
            symlink("AGENTS.md", scratch.path().join(alias)).unwrap();
        }
        check_lean_files(scratch.path()).unwrap();
        fs::remove_file(scratch.path().join("CLAUDE.md")).unwrap();
        for (link, target) in [
            ("CLAUDE.md", CHALLENGE),
            ("new-source-dir", "extraction"),
            ("target", "extraction"),
            (CHALLENGE, MODEL),
        ] {
            let path = scratch.path().join(link);
            if link == CHALLENGE {
                fs::remove_file(&path).unwrap();
            }
            symlink(target, &path).unwrap();
            require_rejection(
                check_lean_files(scratch.path()),
                &format!("unexpected symlink in Lean tree: {}", path.display()),
            )
            .unwrap();
            fs::remove_file(&path).unwrap();
            if link == CHALLENGE {
                fs::write(path, "-- placeholder\n").unwrap();
            }
            check_lean_files(scratch.path()).unwrap();
        }
    }

    #[test]
    fn reject_unlisted_lean_files_and_extraction_escapes_in_subdirs() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        check_sources(manifest).unwrap();
        let scratch = ScratchDir::new("check-axioms").unwrap();
        for rel in SOURCES {
            let dst = scratch.path().join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::copy(manifest.join(rel), &dst).unwrap();
        }
        // Generated Lake and Cargo trees must be skipped cleanly.
        for ignored in [".lake/packages/dep/Dep.lean", "target/debug/Gen.lean"] {
            let dst = scratch.path().join(ignored);
            fs::create_dir_all(dst.parent().unwrap()).unwrap();
            fs::write(&dst, "axiom ignored_generated : False\n").unwrap();
        }
        check_sources(scratch.path()).unwrap();

        // The audit itself must run all three checks, so each mistake fails only one of them.
        for (rel, addition, reason) in [
            ("Extra.lean", "", "review changed Lean file inventory"),
            (STEP_REFINEMENT, "theorem extra : True := trivial\n", CHANGED),
            (STEP_REFINEMENT, "axiom extra : False\n", "uses axiom"),
        ] {
            let path = scratch.path().join(rel);
            let before = fs::read_to_string(&path).ok();
            fs::write(&path, before.clone().unwrap_or_default() + "\n" + addition).unwrap();
            let error = check_sources(scratch.path()).unwrap_err();
            assert!(error.contains(reason), "{rel}: {error}");
            match before {
                Some(text) => fs::write(&path, text).unwrap(),
                None => fs::remove_file(&path).unwrap(),
            }
        }
        check_sources(scratch.path()).unwrap();

        // Unlisted Lean files in recursive subdirectories—including nested target/.venv
        // directories and uppercase .LEAN extensions—must fail the file inventory.
        for unlisted in [
            "extraction/nested/Sneaky.lean",
            "extraction/target/Rogue.lean",
            "scripts/.venv/Rogue.lean",
            "extraction/Upper.LEAN",
            "extra/deep/Hidden.lean",
        ] {
            let path = scratch.path().join(unlisted);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, "theorem sneaky : True := trivial\n").unwrap();
            let err = check_lean_files(scratch.path()).unwrap_err();
            assert!(
                err.contains(unlisted),
                "expected unlisted file {unlisted} in error: {err}"
            );
            fs::remove_file(&path).unwrap();
        }
        check_lean_files(scratch.path()).unwrap();

        // Removing a tracked extraction Lean file must fail the file inventory.
        let rules_path = scratch.path().join(STEP_RULES);
        let rules_orig = fs::read_to_string(&rules_path).unwrap();
        fs::remove_file(&rules_path).unwrap();
        assert!(check_lean_files(scratch.path()).is_err());
        fs::write(&rules_path, &rules_orig).unwrap();
        check_lean_files(scratch.path()).unwrap();

        // Planted escapes in extraction/*.lean must be caught by check_escapes_at.
        let refine_path = scratch.path().join(STEP_REFINEMENT);
        let refine_orig = fs::read_to_string(&refine_path).unwrap();
        for (snippet, expected_err) in [
            ("theorem bad : False := by sorry\n", "extraction/StepRefinement.lean: uses sorry"),
            ("axiom bad : False\n", "extraction/StepRefinement.lean: uses axiom"),
            ("partial def loop : Nat := loop\n", "extraction/StepRefinement.lean: uses partial"),
            ("#eval 1 + 1\n", "extraction/StepRefinement.lean: uses #eval"),
        ] {
            fs::write(&refine_path, format!("{refine_orig}\n{snippet}")).unwrap();
            require_rejection(check_escapes_at(scratch.path()), expected_err).unwrap();
        }
        fs::write(&refine_path, &refine_orig).unwrap();

        // StepChallenge allows only `:= by sorry` directly closing each named EXTRACTION_CLAIMS
        // theorem; swapping one for a real proof + `def cheat := by sorry`, nested sorry,
        // wrong count, wrong theorem name, non-stub sorry, or other escapes all fail with
        // distinct errors.
        let challenge_path = scratch.path().join(STEP_CHALLENGE);
        let challenge_orig = fs::read_to_string(&challenge_path).unwrap();
        let swapped_with_def = format!(
            "{}\ndef cheat : False := by sorry\n",
            challenge_orig.replacen(":= by sorry", ":= by trivial", 1)
        );
        let swapped_with_other_thm = format!(
            "{}\ntheorem other : False := by sorry\n",
            challenge_orig.replacen(":= by sorry", ":= by trivial", 1)
        );
        let nested_tactic_sorry = challenge_orig.replacen(
            ":= by sorry",
            ":= by\n  have h : False := by sorry\n  exact False.elim h",
            1,
        );
        let dropped_one_sorry = challenge_orig.replacen(":= by sorry", ":= by trivial", 1);
        for (mutated, expected_err) in [
            (
                swapped_with_def,
                "extraction/StepChallenge.lean: sorry outside expected challenge theorem",
            ),
            (
                swapped_with_other_thm,
                "extraction/StepChallenge.lean: sorry stubs do not match expected challenge theorems",
            ),
            (
                nested_tactic_sorry,
                "extraction/StepChallenge.lean: sorry outside challenge theorem stub",
            ),
            (
                dropped_one_sorry,
                "extraction/StepChallenge.lean: expected 3 challenge sorry stubs, found 2",
            ),
            (
                challenge_orig.replacen(":= by sorry", ":= sorry", 1),
                "extraction/StepChallenge.lean: sorry outside challenge theorem stub",
            ),
            (
                format!("{challenge_orig}\naxiom bad : False\n"),
                "extraction/StepChallenge.lean: uses axiom",
            ),
            (
                format!("{challenge_orig}\n#eval 0\n"),
                "extraction/StepChallenge.lean: uses #eval",
            ),
        ] {
            fs::write(&challenge_path, mutated).unwrap();
            require_rejection(check_escapes_at(scratch.path()), expected_err).unwrap();
        }
        fs::write(&challenge_path, &challenge_orig).unwrap();

        // Planted un-inventoried theorem in extraction/ must fail check_inventory_at.
        let mutant_path = scratch.path().join(STEP_MUTANT);
        let mutant_orig = fs::read_to_string(&mutant_path).unwrap();
        fs::write(
            &mutant_path,
            format!("{mutant_orig}\nprivate theorem sneaky : True := trivial\n"),
        )
        .unwrap();
        require_rejection(check_inventory_at(scratch.path()), CHANGED).unwrap();
        fs::write(&mutant_path, &mutant_orig).unwrap();

        // Removing a #print axioms command from extraction/StepRefinement.lean must fail check_inventory_at.
        fs::write(
            &refine_path,
            refine_orig.replace("#print axioms step_boundary", ""),
        )
        .unwrap();
        require_rejection(
            check_inventory_at(scratch.path()),
            "extraction/StepRefinement.lean: review changed #print axioms inventory",
        )
        .unwrap();
        fs::write(&refine_path, &refine_orig).unwrap();

        check_lean_files(scratch.path()).unwrap();
        check_inventory_at(scratch.path()).unwrap();
        check_escapes_at(scratch.path()).unwrap();
    }

    #[test]
    fn bind_reports_to_source_severity_command_and_claim() {
        let source = Path::new(CHANNELS);
        let text = read(source).unwrap();
        let messages: Vec<_> = CHANNEL_CLAIMS.iter().map(|name| {
            let command = format!("#print axioms {}", short(name));
            let line = text.lines().position(|s| s == command).unwrap() + 1;
            json!({"fileName":CHANNELS, "severity":"information", "pos":{"line":line,"column":0},
                "data":format!("'{name}' does not depend on any axioms\n")})
        }).collect();
        let verify = |messages: &[Value]| check(source, messages, CHANNEL_CLAIMS, &[]);
        verify(&messages).unwrap();
        assert!(verify(&messages[1..]).is_err());
        let mut duplicate = messages.clone();
        duplicate.push(messages[0].clone());
        assert!(verify(&duplicate).is_err());
        for (field, value) in [
            ("fileName", json!(MODEL)),
            ("severity", json!("warning")),
            ("pos", messages[1]["pos"].clone()),
            (
                "data",
                json!("'PaperChannels.rms_mean_gap' depends on axioms: [Audit.propext]"),
            ),
            (
                "data",
                json!("'PaperChannels.rms_mean_gap' depends on axioms: []"),
            ),
            ("data", json!("'Audit.other' does not depend on any axioms")),
        ] {
            let mut altered = messages.clone();
            altered[0][field] = value;
            assert!(verify(&altered).is_err(), "{field}");
        }
        verify(&messages).unwrap();
    }
}
