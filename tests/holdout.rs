//! Mechanical controls only. None of this generated audio belongs to the real corpus.
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::process::Command;
use support::Scratch;
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::holdout::{
    Counts, DevelopmentCounts, Multiplicity, Shortfall, check_bundle, check_stage, read_pinned,
    shortfall,
};

const ODAQ_ARCHIVE: &str = "ef9004e2bce5876c6c8b1f44e211d9d9f9400fb736b17ddc7a649b40a50cd025";

fn sha(data: &[u8]) -> String {
    to_hex(Sha256::digest(data))
}

fn stage(root: &Path, words: &[f32]) -> String {
    let data: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let hash = sha(&data);
    fs::write(root.join(format!("{hash}.f32le")), data).unwrap();
    hash
}

fn supplied(root: &Path, id: &str, staged: &str) -> Value {
    let raw = format!("test input {id}");
    let original = sha(raw.as_bytes());
    fs::write(root.join(format!("{original}.original")), raw).unwrap();
    json!({
        "original_sha256": original, "staged_sha256": staged, "member": id,
        "source_url": "https://example.invalid/archive", "archive_sha256": sha(b"archive"),
        "credit": "test control", "terms": "test-only", "scope": "private-verification"
    })
}

fn controls(root: &Path) -> (Value, Value) {
    controls_with_channels(root, |i| if matches!(i, 2 | 25) { 2 } else { 1 })
}

fn controls_with_channels(root: &Path, channels_for: impl Fn(usize) -> usize) -> (Value, Value) {
    let mut recordings = vec![];
    let mut grants = vec![];
    let mapping = sha(b"test mapping");
    fs::write(root.join(format!("{mapping}.mapping")), b"test mapping").unwrap();
    for i in 0usize..32 {
        let channels = channels_for(i);
        let mut pairs = vec![];
        let mut variants = vec![];
        // Uneven provider inventories, plus a control with identical PCM per source.
        let reference = stage(
            root,
            &[-0.5, (i + 1) as f32 / 64.0, 0.5, 0.0][..channels * 2],
        );
        let a = supplied(root, &format!("a-{i}"), &reference);
        let changes = if i % 2 == 0 { 5 } else { 7 };
        for j in 0..=changes {
            let x = (8 * i + j) as f32 / 256.0;
            let hash = if j == 0 {
                reference.clone()
            } else {
                stage(root, &[x, -x, -x, x][..channels * 2])
            };
            let id = format!("{i}-{j}");
            let condition = ["studio", "variant α", "reverb B"][j % 3];
            let b = supplied(root, &format!("b-{id}"), &hash);
            pairs.push(json!({
                "id": id, "estimate_sha256": hash, "condition": condition,
                "original_sha256": b["original_sha256"]
            }));
            variants.push(json!({
                "id": id, "condition": condition, "evidence": format!("row {id}"), "estimate": b
            }));
        }
        grants.push(json!({
            "source": format!("recording-{i}"), "group": format!("group-{i}"),
            "tuning_overlap": "clear", "provider_release": "test-only 1",
            "mapping_url": "https://example.invalid/mapping", "mapping_sha256": mapping,
            "preprocessing": "test-only", "channels": channels, "samples_per_channel": 2,
            "reference": a, "variants": variants
        }));
        recordings.push(json!({
            "original_sha256": a["original_sha256"], "reference_sha256": reference,
            "split": if i == 0 || i >= 25 { "holdout" } else { "development" },
            "material": match i { 0 => "speech", 1 | 25 => "music", 2 => "effects", _ => "mixed" },
            "density": if i == 0 { "quiet" } else { "dense" },
            "envelope": if i == 0 { "sustained" } else { "transient" },
            "pairs": pairs
        }));
    }
    (
        json!({"version": "real-v2", "sample_rate": 48000, "recordings": recordings}),
        json!(grants),
    )
}

fn check(root: &Path, plan: &Value, grants: &Value) -> Result<Counts, String> {
    check_stage(
        root,
        &serde_json::to_vec(plan).unwrap(),
        &serde_json::to_vec(grants).unwrap(),
    )
}

#[test]
fn check_counts_grants_and_leakage() {
    let dir = Scratch::new();
    let (mut plan, grants) = controls(&dir.0);
    assert_eq!(
        check(&dir.0, &plan, &grants).unwrap(),
        Counts {
            sources: 32,
            active_groups: 32,
            pairs: 192,
            clear_development_sources: 24,
            clear_development_pairs: 144,
            documented_archive: DevelopmentCounts::default(),
            known_tuning_overlap: DevelopmentCounts::default(),
            unknown_tuning_overlap: DevelopmentCounts::default(),
            held_groups: 8,
            held_sources: 8,
            held_pairs: 48,
            held_conditions: 3,
            held_materials: 3,
            identities: 32,
            conditions: 3,
            references: Multiplicity {
                rows: 32,
                originals: 32,
                decoded: 32
            },
            ordered_pairs: Multiplicity {
                rows: 224,
                originals: 224,
                decoded: 224
            },
            changed_estimates: Multiplicity {
                rows: 192,
                originals: 192,
                decoded: 192
            },
        }
    );
    let plan_bytes = serde_json::to_vec(&plan).unwrap();
    let grant_bytes = serde_json::to_vec(&grants).unwrap();
    let plan_file = dir.0.join("plan.json");
    let grant_file = dir.0.join("grants.json");
    fs::write(&plan_file, &plan_bytes).unwrap();
    fs::write(&grant_file, &grant_bytes).unwrap();
    let run = |pin: String| {
        Command::new(env!("CARGO_BIN_EXE_holdout"))
            .arg("stage")
            .arg(&dir.0)
            .arg(&plan_file)
            .arg(sha(&plan_bytes))
            .arg(&grant_file)
            .arg(pin)
            .output()
            .unwrap()
    };
    assert!(run(sha(&grant_bytes)).status.success());
    let stale = run(sha(b"stale"));
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("SHA-256 mismatch"));

    let rejects = |v: &Value, msg: &str| {
        let error = check(&dir.0, &plan, v).unwrap_err();
        assert!(error.contains(msg), "{error}");
    };
    rejects(&json!([]), "no reviewed grant");
    let mut bad = grants.clone();
    bad[0]["reference"]["scope"] = json!("unresolved");
    rejects(&bad, "invalid or duplicate grant");
    bad = grants.clone();
    bad[0]["variants"][1]["estimate"]["scope"] = json!("unresolved");
    rejects(&bad, "invalid or duplicate grant");
    bad = grants.clone();
    bad[0]["variants"][1]["evidence"] = json!("");
    rejects(&bad, "invalid or duplicate grant");
    bad = grants.clone();
    bad[0]["variants"][1]["estimate"]["original_sha256"] = json!(sha(b"other original"));
    rejects(&bad, "unreviewed provider pair");
    bad = grants.clone();
    bad[0]["tuning_overlap"] = json!("unknown");
    rejects(&bad, "uncleared tuning overlap");
    bad = grants.clone();
    bad[0]["reference"]["staged_sha256"] = json!(sha(b"unapproved bytes"));
    rejects(&bad, "unreviewed reference bytes");
    bad = grants.clone();
    bad[1]["group"] = json!("group-0");
    rejects(&bad, "split leakage");
    bad = grants.clone();
    bad[1]["source"] = json!("recording-0");
    rejects(&bad, "duplicate source");
    let mut gap = plan.clone();
    gap["recordings"][1]["material"] = json!("environment");
    gap["recordings"][25]["material"] = json!("environment");
    assert!(
        check(&dir.0, &gap, &grants)
            .unwrap_err()
            .contains("missing coverage: music")
    );
    gap = plan.clone();
    for rec in gap["recordings"].as_array_mut().unwrap() {
        rec["split"] = json!("development");
    }
    assert!(
        check(&dir.0, &gap, &grants)
            .unwrap_err()
            .contains("held_groups: 0")
    );
    plan["recordings"][0]["pairs"].as_array_mut().unwrap().pop();
    let error = check(&dir.0, &plan, &grants).unwrap_err();
    assert!(error.contains("insufficient inventory"), "{error}");
    assert!(
        error.contains(
            "missing Shortfall { sources: 0, changed_pairs: 1, held_groups: 0, held_sources: 0, held_pairs: 1, held_conditions: 0, held_materials: 0 }"
        ),
        "{error}"
    );
}

#[test]
fn confirmation_subset_rejects_trivial_1_1_5_and_insufficient_diversity() {
    let dir = Scratch::new();
    let (plan, grants) = controls(&dir.0);
    let baseline = check(&dir.0, &plan, &grants).unwrap();

    // Planted mistake 1: trivial 1/1/5 confirmation subset while overall 32/192 inventory passes.
    let mut trivial = plan.clone();
    for i in 25..32 {
        trivial["recordings"][i]["split"] = json!("development");
    }
    let error = check(&dir.0, &trivial, &grants).unwrap_err();
    assert!(error.contains("insufficient inventory"), "{error}");
    assert!(
        error.contains("held_groups: 1, held_sources: 1, held_pairs: 5"),
        "{error}"
    );
    assert!(
        error.contains(
            "missing Shortfall { sources: 0, changed_pairs: 0, held_groups: 1, held_sources: 7, held_pairs: 43, held_conditions: 0, held_materials: 1 }"
        ),
        "{error}"
    );

    // Planted mistake 2: 7 held sources even after inflating held_pairs to 48 on source 0.
    let mut few_sources_plan = plan.clone();
    let mut few_sources_grants = grants.clone();
    few_sources_plan["recordings"][31]["split"] = json!("development");
    for extra in 0..7 {
        let id = format!("0-extra-{extra}");
        let sample = (extra + 1) as f32 / 1024.0;
        let hash = stage(&dir.0, &[0.5, sample]);
        let asset = supplied(&dir.0, &format!("b-{id}"), &hash);
        let condition = ["studio", "variant α", "reverb B"][extra % 3];
        few_sources_plan["recordings"][0]["pairs"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id": id,
                "estimate_sha256": hash,
                "condition": condition,
                "original_sha256": asset["original_sha256"],
            }));
        few_sources_grants[0]["variants"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id": id,
                "condition": condition,
                "evidence": format!("row {id}"),
                "estimate": asset,
            }));
    }
    let error = check(&dir.0, &few_sources_plan, &few_sources_grants).unwrap_err();
    assert!(
        error.contains(
            "missing Shortfall { sources: 0, changed_pairs: 0, held_groups: 0, held_sources: 1, held_pairs: 0, held_conditions: 0, held_materials: 0 }"
        ),
        "{error}"
    );

    // Planted mistake 3: 47 held pairs with 8 held sources and 192 total changed pairs.
    let mut few_pairs_plan = plan.clone();
    let mut few_pairs_grants = grants.clone();
    few_pairs_plan["recordings"][0]["pairs"]
        .as_array_mut()
        .unwrap()
        .pop();
    let extra_id = "1-extra-0";
    let extra_hash = stage(&dir.0, &[0.5, 0.75]);
    let extra_asset = supplied(&dir.0, "b-1-extra-0", &extra_hash);
    few_pairs_plan["recordings"][1]["pairs"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": extra_id,
            "estimate_sha256": extra_hash,
            "condition": "studio",
            "original_sha256": extra_asset["original_sha256"],
        }));
    few_pairs_grants[1]["variants"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": extra_id,
            "condition": "studio",
            "evidence": "row 1-extra-0",
            "estimate": extra_asset,
        }));
    let error = check(&dir.0, &few_pairs_plan, &few_pairs_grants).unwrap_err();
    assert!(
        error.contains(
            "missing Shortfall { sources: 0, changed_pairs: 0, held_groups: 0, held_sources: 0, held_pairs: 1, held_conditions: 0, held_materials: 0 }"
        ),
        "{error}"
    );

    // Planted mistake 4: single impairment condition across all changed holdout pairs
    // (identity pairs carry a second decoy label that must not count toward diversity).
    let mut one_cond_plan = plan.clone();
    let mut one_cond_grants = grants.clone();
    for i in (0..1).chain(25..32) {
        for (j, pair) in one_cond_plan["recordings"][i]["pairs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            let cond = if j == 0 { "variant α" } else { "studio" };
            pair["condition"] = json!(cond);
            one_cond_grants[i]["variants"][j]["condition"] = json!(cond);
        }
    }
    let error = check(&dir.0, &one_cond_plan, &one_cond_grants).unwrap_err();
    assert!(
        error.contains(
            "missing Shortfall { sources: 0, changed_pairs: 0, held_groups: 0, held_sources: 0, held_pairs: 0, held_conditions: 1, held_materials: 0 }"
        ),
        "{error}"
    );

    // Planted mistake 5: single material category across all holdout sources.
    let mut one_material = plan.clone();
    for i in (0..1).chain(25..32) {
        one_material["recordings"][i]["material"] = json!("speech");
    }
    let error = check(&dir.0, &one_material, &grants).unwrap_err();
    assert!(
        error.contains(
            "missing Shortfall { sources: 0, changed_pairs: 0, held_groups: 0, held_sources: 0, held_pairs: 0, held_conditions: 0, held_materials: 1 }"
        ),
        "{error}"
    );

    // Planted mistake 6: missing density or envelope coverage in holdout while overall passes.
    let mut no_quiet_holdout = plan.clone();
    no_quiet_holdout["recordings"][0]["density"] = json!("dense");
    no_quiet_holdout["recordings"][4]["density"] = json!("quiet");
    assert_eq!(
        check(&dir.0, &no_quiet_holdout, &grants).unwrap_err(),
        "missing holdout coverage: quiet"
    );

    let mut no_sustained_holdout = plan.clone();
    no_sustained_holdout["recordings"][0]["envelope"] = json!("transient");
    no_sustained_holdout["recordings"][4]["envelope"] = json!("sustained");
    assert_eq!(
        check(&dir.0, &no_sustained_holdout, &grants).unwrap_err(),
        "missing holdout coverage: sustained"
    );

    // Restored baseline passes cleanly.
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);
}

#[test]
fn confirmation_needs_two_connected_groups_and_its_own_material_and_channel_coverage() {
    let dir = Scratch::new();
    let (plan, mut grants) = controls(&dir.0);
    // Keep all eight active sources and 48 changes, but link seven sources.
    for i in 25..32 {
        grants[i]["group"] = json!("shared");
    }
    let counts = check(&dir.0, &plan, &grants).unwrap();
    assert_eq!(
        (counts.held_groups, counts.held_sources, counts.held_pairs),
        (2, 8, 48)
    );
    // Link the last group through an unselected grant with a shared reference.
    let mut bridge = grants[0].clone();
    bridge["group"] = json!("shared");
    bridge["source"] = json!("unselected");
    bridge["reference"]["original_sha256"] = json!(sha(b"other container"));
    bridge["variants"] = json!([]);
    grants.as_array_mut().unwrap().push(bridge);
    let error = check(&dir.0, &plan, &grants).unwrap_err();
    assert!(
        error.contains("missing Shortfall { sources: 0, changed_pairs: 0, held_groups: 1, held_sources: 0, held_pairs: 0, held_conditions: 0, held_materials: 0 }"),
        "{error}"
    );
    grants.as_array_mut().unwrap().pop();
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), counts);

    // A broad material count can still omit either named category.
    for (i, material) in [(0usize, "speech"), (25, "music")] {
        let mut changed = plan.clone();
        changed["recordings"][i]["material"] = json!("environment");
        changed["recordings"][3]["material"] = json!(material);
        assert_eq!(
            check(&dir.0, &changed, &grants).unwrap_err(),
            format!("missing holdout coverage: {material}")
        );
    }

    // A dual-mono reference cannot supply asymmetry, even with asymmetric estimates.
    let mut dual = plan.clone();
    let mut dual_grants = grants.clone();
    let hash = stage(&dir.0, &[-0.5, 0.25, -0.5, 0.25]);
    dual["recordings"][25]["reference_sha256"] = json!(hash);
    dual["recordings"][25]["pairs"][0]["estimate_sha256"] = json!(hash);
    dual_grants[25]["reference"]["staged_sha256"] = json!(hash);
    dual_grants[25]["variants"][0]["estimate"]["staged_sha256"] = json!(hash);
    assert_eq!(
        check(&dir.0, &dual, &dual_grants).unwrap_err(),
        "missing holdout coverage: asymmetric stereo"
    );

    // The development split has both layouts. Each held set lacks just one.
    for (channels, missing) in [(1, "asymmetric stereo"), (2, "mono")] {
        let (plan, grants) = controls_with_channels(&dir.0, |i| match i {
            0 | 25..=31 => channels,
            2 => 2,
            _ => 1,
        });
        assert_eq!(
            check(&dir.0, &plan, &grants).unwrap_err(),
            format!("missing holdout coverage: {missing}")
        );
    }
}

#[test]
fn count_decoded_pairs_and_allow_a_shared_estimate_in_one_split() {
    let dir = Scratch::new();
    let (mut plan, mut grants) = controls(&dir.0);
    let baseline = check(&dir.0, &plan, &grants).unwrap();
    // Different original A files, with the second also bound to the first A's PCM.
    let mut aliases = grants.clone();
    let mut selection = plan.clone();
    let pcm16: Vec<u8> = [-16384i16, 1024]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let pcm32: Vec<u8> = [-1073741824i32, 67108864]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let decoded16: Vec<_> = pcm16
        .chunks_exact(2)
        .map(|w| i16::from_le_bytes(w.try_into().unwrap()) as f32 / 32768.0)
        .collect();
    let decoded32: Vec<_> = pcm32
        .chunks_exact(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()) as f32 / 2147483648.0)
        .collect();
    assert_ne!(sha(&pcm16), sha(&pcm32));
    assert_eq!(decoded16, decoded32);
    for (i, encoded, decoded) in [(1usize, pcm16, decoded16), (3, pcm32, decoded32)] {
        let original = sha(&encoded);
        let staged = stage(&dir.0, &decoded);
        fs::write(dir.0.join(format!("{original}.original")), encoded).unwrap();
        aliases[i]["reference"]["original_sha256"] = json!(original);
        aliases[i]["reference"]["staged_sha256"] = json!(staged);
        selection["recordings"][i]["original_sha256"] = json!(original);
        selection["recordings"][i]["reference_sha256"] = json!(staged);
    }
    let error = check(&dir.0, &selection, &aliases).unwrap_err();
    assert!(error.contains("duplicate source or reference"), "{error}");
    assert!(
        error.contains("rows: 32, originals: 32, decoded: 31"),
        "{error}"
    );

    // Two encodings of the same B paired with the same A duplicate one ordered pair.
    let mut aliases = grants.clone();
    let mut selection = plan.clone();
    let b = grants[1]["variants"][1]["estimate"].clone();
    aliases[1]["variants"][2]["estimate"]["staged_sha256"] = b["staged_sha256"].clone();
    selection["recordings"][1]["pairs"][2]["estimate_sha256"] = b["staged_sha256"].clone();
    let error = check(&dir.0, &selection, &aliases).unwrap_err();
    assert!(error.contains("duplicate pair"), "{error}");
    assert!(
        error.contains("rows: 224, originals: 224, decoded: 223"),
        "{error}"
    );

    // Relabelling the exact same files also fails, even with a distinct trial ID.
    aliases[1]["variants"][2]["estimate"] = b.clone();
    selection["recordings"][1]["pairs"][2]["original_sha256"] = b["original_sha256"].clone();
    let error = check(&dir.0, &selection, &aliases).unwrap_err();
    assert!(
        error.contains("rows: 224, originals: 223, decoded: 223"),
        "{error}"
    );
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);

    // Reusing B requires a reviewed provider mapping for the second A too.
    let row = &mut plan["recordings"][3]["pairs"][1];
    row["original_sha256"] = b["original_sha256"].clone();
    row["estimate_sha256"] = b["staged_sha256"].clone();
    let error = check(&dir.0, &plan, &grants).unwrap_err();
    assert!(error.contains("unreviewed provider pair"), "{error}");
    grants[3]["variants"][1]["estimate"] = b.clone();
    grants[3]["group"] = grants[1]["group"].clone();
    let shared = check(&dir.0, &plan, &grants).unwrap();
    assert_eq!(
        shared.changed_estimates,
        Multiplicity {
            rows: 192,
            originals: 191,
            decoded: 191
        }
    );
    assert_eq!(shared.ordered_pairs, baseline.ordered_pairs);
    assert_eq!(
        (shared.sources, shared.active_groups, shared.pairs),
        (32, 31, 192)
    );

    // Even with unrelated group IDs, sharing across the holdout boundary must fail.
    grants[3]["group"] = json!("group-3");
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), shared);
    plan["recordings"][3]["split"] = json!("holdout");
    let error = check(&dir.0, &plan, &grants).unwrap_err();
    assert!(error.contains("audio crosses splits"), "{error}");
    assert!(
        error.contains("rows: 192, originals: 191, decoded: 191"),
        "{error}"
    );
    plan["recordings"][3]["split"] = json!("development");
    grants[3]["group"] = grants[1]["group"].clone();
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), shared);
}

#[test]
fn a_reference_reused_as_an_estimate_cannot_cross_the_seal() {
    let dir = Scratch::new();
    let (mut plan, mut grants) = controls(&dir.0);
    let baseline = check(&dir.0, &plan, &grants).unwrap();
    // The original files and group IDs remain distinct. Only one PCM
    // payload crosses between the held recording (0) and development (1).
    for (reference, estimate) in [(0usize, 1usize), (1, 0)] {
        let shared = plan["recordings"][reference]["reference_sha256"].clone();
        let original = plan["recordings"][estimate]["pairs"][1]["estimate_sha256"].clone();
        plan["recordings"][estimate]["pairs"][1]["estimate_sha256"] = shared.clone();
        grants[estimate]["variants"][1]["estimate"]["staged_sha256"] = shared;
        let error = check(&dir.0, &plan, &grants).unwrap_err();
        assert!(error.contains("audio crosses splits"), "{error}");
        plan["recordings"][estimate]["pairs"][1]["estimate_sha256"] = original.clone();
        grants[estimate]["variants"][1]["estimate"]["staged_sha256"] = original;
        assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);
    }
}

#[test]
fn an_unselected_grant_can_link_exposure_and_splits() {
    let dir = Scratch::new();
    let (plan, mut grants) = controls(&dir.0);
    let baseline = check(&dir.0, &plan, &grants).unwrap();

    // An alternate release of source 1 carries the PCM of a variant of
    // source 3. Neither its group ID nor its original file occurs in the plan.
    let mut alias = grants[1].clone();
    alias["group"] = json!("another-release");
    alias["reference"]["original_sha256"] = json!(sha(b"alternate container"));
    alias["reference"]["staged_sha256"] =
        grants[3]["variants"][1]["estimate"]["staged_sha256"].clone();
    alias["variants"] = json!([]);
    grants.as_array_mut().unwrap().push(alias);
    let linked = check(&dir.0, &plan, &grants).unwrap();
    assert_eq!((linked.active_groups, linked.pairs), (31, 192));

    // Both development sources have seven changes plus an identity.
    let affected = DevelopmentCounts {
        groups: 1,
        sources: 2,
        pairs: 14,
    };
    for exposure in ["known", "unknown"] {
        grants[3]["tuning_overlap"] = json!(exposure);
        let counts = check(&dir.0, &plan, &grants).unwrap();
        assert_eq!(
            (counts.sources, counts.pairs, counts.identities),
            (32, 192, 32)
        );
        assert_eq!(
            (
                counts.clear_development_sources,
                counts.clear_development_pairs
            ),
            (22, 130)
        );
        assert_eq!((counts.held_sources, counts.held_pairs), (8, 48));
        let (present, absent) = if exposure == "known" {
            (counts.known_tuning_overlap, counts.unknown_tuning_overlap)
        } else {
            (counts.unknown_tuning_overlap, counts.known_tuning_overlap)
        };
        assert_eq!(present, affected);
        assert_eq!(absent, DevelopmentCounts::default());

        // Redirect the alias to the sealed source. Exposure reaches it
        // transitively even though the seal and the file pins did not change.
        grants[32]["source"] = grants[0]["source"].clone();
        let error = check(&dir.0, &plan, &grants).unwrap_err();
        assert!(
            error.contains("uncleared tuning overlap: recording-0"),
            "{error}"
        );
        grants[3]["tuning_overlap"] = json!("clear");
        let error = check(&dir.0, &plan, &grants).unwrap_err();
        assert!(error.contains("split leakage"), "{error}");
        grants[32]["source"] = grants[1]["source"].clone();
        assert_eq!(check(&dir.0, &plan, &grants).unwrap(), linked);
    }

    // The unselected alias supplies two reasons. Repeated declarations in
    // the same connected group must neither hide a reason nor add a source.
    let saved = grants.clone();
    grants[32]["reference"]["archive_sha256"] = json!(ODAQ_ARCHIVE);
    grants[32]["tuning_overlap"] = json!("unknown");
    grants[1]["tuning_overlap"] = json!("known");
    grants[3]["tuning_overlap"] = json!("known");
    let counts = check(&dir.0, &plan, &grants).unwrap();
    assert_eq!(counts.documented_archive, affected);
    assert_eq!(counts.known_tuning_overlap, affected);
    assert_eq!(counts.unknown_tuning_overlap, affected);
    assert_eq!((counts.pairs, counts.clear_development_pairs), (192, 130));
    grants.as_array_mut().unwrap().reverse();
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), counts);
    grants = saved;
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), linked);
    grants.as_array_mut().unwrap().pop();
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);
}

#[test]
fn published_study_totals_cannot_supply_independent_confirmation() {
    // ODAQ v1 plus BSU had 210 rated rows. Even treating all 194 distinct
    // ordered PCM pairs as changed leaves only 22 references and no seal.
    // https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7728879522
    assert_eq!(
        shortfall(&Counts {
            sources: 22,
            pairs: 194,
            ..Counts::default()
        }),
        Shortfall {
            sources: 10,
            changed_pairs: 0,
            held_groups: 2,
            held_sources: 8,
            held_pairs: 48,
            held_conditions: 2,
            held_materials: 2,
        }
    );
    // SASSEC had 14 identities among 182 distinct ordered pairs.
    // https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925
    assert_eq!(
        shortfall(&Counts {
            sources: 14,
            pairs: 182 - 14,
            ..Counts::default()
        }),
        Shortfall {
            sources: 18,
            changed_pairs: 24,
            held_groups: 2,
            held_sources: 8,
            held_pairs: 48,
            held_conditions: 2,
            held_materials: 2,
        }
    );
    // Trivial 1/1/5 confirmation subset must report explicit shortfalls.
    assert_eq!(
        shortfall(&Counts {
            sources: 32,
            pairs: 192,
            held_groups: 1,
            held_sources: 1,
            held_pairs: 5,
            held_conditions: 3,
            held_materials: 1,
            ..Counts::default()
        }),
        Shortfall {
            sources: 0,
            changed_pairs: 0,
            held_groups: 1,
            held_sources: 7,
            held_pairs: 43,
            held_conditions: 0,
            held_materials: 1,
        }
    );
    let minimum = Counts {
        sources: 32,
        pairs: 192,
        held_groups: 2,
        held_sources: 8,
        held_pairs: 48,
        held_conditions: 2,
        held_materials: 2,
        ..Counts::default()
    };
    assert_eq!(shortfall(&minimum), Shortfall::default());
}

#[test]
fn development_archive_pins_override_a_clear_label_on_either_side() {
    let dir = Scratch::new();
    let (plan, mut grants) = controls(&dir.0);
    let baseline = check(&dir.0, &plan, &grants).unwrap();
    // Change only a provenance field. No study files enter these controls.
    let sassec = "775de730c19f325043748a87db518d4385433238a5d5a9fd3b017efbc957d865";
    let pilot = "badf4f6fc7a18904efe305892fd8303efea4e2d7ce31a0e21cfe10b1cc8da186";
    for archive in [ODAQ_ARCHIVE, sassec, pilot] {
        for field in [
            "/0/reference/archive_sha256",
            "/0/variants/1/estimate/archive_sha256",
        ] {
            let original = grants.pointer(field).unwrap().clone();
            *grants.pointer_mut(field).unwrap() = json!(archive);
            let error = check(&dir.0, &plan, &grants).unwrap_err();
            assert!(
                error.contains("documented development archive: recording-0"),
                "{error}"
            );
            *grants.pointer_mut(field).unwrap() = original;
            assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);
        }
    }

    // The same archive remains eligible for development, outside the clear subset.
    grants[1]["reference"]["archive_sha256"] = json!(ODAQ_ARCHIVE);
    let counts = check(&dir.0, &plan, &grants).unwrap();
    assert_eq!((counts.sources, counts.pairs), (32, 192));
    assert_eq!(
        (
            counts.clear_development_sources,
            counts.clear_development_pairs
        ),
        (23, 137)
    );
    assert_eq!((counts.held_groups, counts.held_pairs), (8, 48));
    assert_eq!(
        counts.documented_archive,
        DevelopmentCounts {
            groups: 1,
            sources: 1,
            pairs: 7
        }
    );
    assert_eq!(counts.known_tuning_overlap, DevelopmentCounts::default());
    assert_eq!(counts.unknown_tuning_overlap, DevelopmentCounts::default());
}

#[test]
fn variant_ids_are_global_even_for_unselected_grants() {
    let dir = Scratch::new();
    let (plan, mut grants) = controls(&dir.0);
    let mut extra = grants[0].clone();
    extra["source"] = json!("unselected");
    extra["group"] = json!("unselected");
    extra["reference"]["original_sha256"] = json!(sha(b"other acquired file"));
    extra["variants"].as_array_mut().unwrap().truncate(1);
    extra["variants"][0]["id"] = json!("unselected-0");
    grants.as_array_mut().unwrap().push(extra);
    assert_eq!(check(&dir.0, &plan, &grants).unwrap().pairs, 192);
    grants[32]["variants"][0]["id"] = grants[1]["variants"][1]["id"].clone();
    let error = check(&dir.0, &plan, &grants).unwrap_err();
    assert!(error.contains("duplicate grant variant ID: 1-1"), "{error}");
}

#[test]
fn synthetic_overlap_requires_both_waveforms_in_either_order() {
    let dir = Scratch::new();
    let (mut plan, mut grants) = controls(&dir.0);
    let baseline = check(&dir.0, &plan, &grants).unwrap();
    // Independent binary32 encoding of the two nonzero words in dc-1.
    let x = stage(&dir.0, &[1.0 / 262144.0]);
    let y = stage(&dir.0, &[1.0 / 1048576.0]);
    // This active word occurs on neither side of the frozen inventory.
    let other = stage(&dir.0, &[0.125]);
    for (a, b, complete) in [
        (&x, &y, true),
        (&y, &x, true),
        (&x, &other, false),
        (&other, &y, false),
        (&y, &other, false),
        (&other, &x, false),
    ] {
        let mut grant = grants[1].clone();
        grant["source"] = json!("additional");
        grant["samples_per_channel"] = json!(1);
        grant["reference"] = supplied(&dir.0, "extra-a", a);
        grant["variants"].as_array_mut().unwrap().truncate(1);
        grant["variants"][0]["id"] = json!("relabeled");
        grant["variants"][0]["estimate"] = supplied(&dir.0, "extra-b", b);
        let mut row = plan["recordings"][1].clone();
        row["original_sha256"] = grant["reference"]["original_sha256"].clone();
        row["reference_sha256"] = json!(a);
        row["pairs"].as_array_mut().unwrap().truncate(1);
        row["pairs"][0]["id"] = json!("relabeled");
        row["pairs"][0]["original_sha256"] =
            grant["variants"][0]["estimate"]["original_sha256"].clone();
        row["pairs"][0]["estimate_sha256"] = json!(b);
        grants.as_array_mut().unwrap().push(grant);
        plan["recordings"].as_array_mut().unwrap().push(row);
        let result = check(&dir.0, &plan, &grants);
        if complete {
            assert_eq!(
                result.unwrap_err(),
                "synthetic-v1 pair in real inventory: relabeled"
            );
        } else {
            let accepted = result.unwrap();
            assert_eq!((accepted.sources, accepted.pairs), (33, 193));
            assert_eq!(accepted.clear_development_pairs, 145);
            assert_eq!(accepted.held_pairs, baseline.held_pairs);
        }
        grants.as_array_mut().unwrap().pop();
        plan["recordings"].as_array_mut().unwrap().pop();
        assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);
    }
}

#[test]
fn detect_byte_reuse_and_substitution() {
    let dir = Scratch::new();
    let (plan, grants) = controls(&dir.0);
    let mut bad = plan.clone();
    let reference = plan["recordings"][0]["reference_sha256"].clone();
    let estimate = plan["recordings"][0]["pairs"][1]["estimate_sha256"].clone();
    bad["recordings"][1]["reference_sha256"] = reference.clone();
    let rejects = |v: &Value, msg: &str| {
        let error = check(&dir.0, v, &grants).unwrap_err();
        assert!(error.contains(msg), "{error}");
    };
    rejects(&bad, "duplicate source or reference");
    bad = plan.clone();
    bad["recordings"][1]["pairs"][2]["estimate_sha256"] = estimate.clone();
    rejects(&bad, "unreviewed provider pair");
    let mut cross = grants.clone();
    cross[1]["variants"][2]["estimate"]["staged_sha256"] = estimate.clone();
    assert!(
        check(&dir.0, &bad, &cross)
            .unwrap_err()
            .contains("audio crosses splits")
    );
    bad = plan.clone();
    bad["recordings"][0]["pairs"][2]["estimate_sha256"] = estimate;
    rejects(&bad, "duplicate pair");
    for (words, msg) in [
        ([0.0, -0.0], "silent"),
        ([1.1, 0.0], "invalid sample"),
        ([f32::NAN, 0.0], "invalid sample"),
    ] {
        let hash = stage(&dir.0, &words);
        let mut altered = grants.clone();
        altered[0]["variants"][2]["estimate"]["staged_sha256"] = json!(hash);
        bad["recordings"][0]["pairs"][2]["estimate_sha256"] = json!(hash);
        let error = check(&dir.0, &bad, &altered).unwrap_err();
        assert!(error.contains(msg), "{error}");
    }
    let path = dir.0.join(format!("{}.f32le", reference.as_str().unwrap()));
    fs::write(&path, [0; 8]).unwrap();
    rejects(&plan, "SHA-256 mismatch");
    fs::remove_file(&path).unwrap();
    rejects(&plan, reference.as_str().unwrap());
}

#[test]
fn require_provider_evidence_and_both_originals() {
    let dir = Scratch::new();
    let (plan, grants) = controls(&dir.0);
    for (pin, suffix) in [
        (&grants[0]["mapping_sha256"], "mapping"),
        (&grants[0]["reference"]["original_sha256"], "original"),
        (
            &grants[0]["variants"][1]["estimate"]["original_sha256"],
            "original",
        ),
    ] {
        let file = dir.0.join(format!("{}.{suffix}", pin.as_str().unwrap()));
        let bytes = fs::read(&file).unwrap();
        fs::write(&file, b"substitution").unwrap();
        assert!(
            check(&dir.0, &plan, &grants)
                .unwrap_err()
                .contains("SHA-256 mismatch")
        );
        fs::write(file, bytes).unwrap();
    }
    // `str::trim` keeps a byte order mark, which nobody can see.
    let mut unnamed = grants.clone();
    unnamed[0]["reference"]["credit"] = json!("\u{feff}");
    let error = check(&dir.0, &plan, &unnamed).unwrap_err();
    assert!(error.contains("invalid or duplicate grant"), "{error}");
    let mut bad = plan.clone();
    bad["version"] = json!("real-v1");
    assert!(
        check(&dir.0, &bad, &grants)
            .unwrap_err()
            .contains("expected real-v2")
    );
    bad = plan.clone();
    bad["recordings"][0]["pairs"][1]["condition"] = json!("invented");
    assert!(
        check(&dir.0, &bad, &grants)
            .unwrap_err()
            .contains("unreviewed provider pair")
    );
    bad["recordings"][0]["pairs"][1]["id"] = json!("made-up");
    assert!(
        check(&dir.0, &bad, &grants)
            .unwrap_err()
            .contains("no supplied pair mapping")
    );
    bad["recordings"][0]["pairs"][1]["recipe"] = json!("manufacture B");
    assert!(
        check(&dir.0, &bad, &grants)
            .unwrap_err()
            .contains("unknown field")
    );
    assert_eq!(check(&dir.0, &plan, &grants).unwrap().pairs, 192);
}

#[test]
fn require_https_for_mapping_and_both_assets_without_network_access() {
    let dir = Scratch::new();
    let (plan, mut grants) = controls(&dir.0);
    grants[0]["mapping_url"] = json!("https://example.invalid:8443/pairs?release=2#row");
    grants[0]["reference"]["source_url"] = json!("https://[2001:db8::1]/a");
    let baseline = check(&dir.0, &plan, &grants).unwrap();
    for field in [
        "/0/mapping_url",
        "/0/reference/source_url",
        "/0/variants/1/estimate/source_url",
    ] {
        let original = grants.pointer(field).unwrap().clone();
        for invalid in [
            "http://example.invalid/file",
            "file:///local/file",
            "https:///path",
            "https://?no-host",
            "https://user@example.invalid/",
            "https://[fe80::1%2]:443/audio",
            "https://[fe80::1%252]/audio",
            "https://example.invalid:65536/",
            "https://example.invalid/with space",
        ] {
            *grants.pointer_mut(field).unwrap() = json!(invalid);
            let error = check(&dir.0, &plan, &grants).unwrap_err();
            assert!(
                error.contains("invalid or duplicate grant"),
                "{field}: {error}"
            );
        }
        *grants.pointer_mut(field).unwrap() = original;
        assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);
    }
}

#[test]
fn stream_supplied_bytes_through_the_partial_final_block() {
    let dir = Scratch::new();
    let (mut plan, mut grants) = controls(&dir.0);
    let mut bytes = vec![0x5a; 2 * 65536 + 17];
    let pin = sha(&bytes);
    let path = dir.0.join(format!("{pin}.original"));
    plan["recordings"][0]["pairs"][1]["original_sha256"] = json!(pin);
    grants[0]["variants"][1]["estimate"]["original_sha256"] = json!(pin);
    fs::write(&path, &bytes).unwrap();
    let baseline = check(&dir.0, &plan, &grants).unwrap();
    for offset in [0, 65536, bytes.len() - 1] {
        bytes[offset] ^= 1;
        fs::write(&path, &bytes).unwrap();
        let error = check(&dir.0, &plan, &grants).unwrap_err();
        assert!(error.contains("SHA-256 mismatch"), "{offset}: {error}");
        bytes[offset] ^= 1;
    }
    fs::write(&path, bytes).unwrap();
    assert_eq!(check(&dir.0, &plan, &grants).unwrap(), baseline);
}

#[test]
fn check_reviewed_notice_inventory_and_reject_unlisted_material() {
    let dir = Scratch::new();
    let list = include_bytes!("../rights/notices.json");
    for name in ["LICENSE", "THIRD_PARTY_NOTICES.md"] {
        fs::copy(name, dir.0.join(name)).unwrap();
    }
    assert_eq!(check_bundle(&dir.0, "suite", list), Ok(2));
    assert!(check_bundle(&dir.0, "wheel", list).is_err());
    assert!(check_bundle(&dir.0, "pages", list).is_err());
    let mut altered: Value = serde_json::from_slice(list).unwrap();
    altered["files"][1]["kind"] = json!("restricted");
    let bad = serde_json::to_vec(&altered).unwrap();
    assert!(
        check_bundle(&dir.0, "suite", &bad)
            .unwrap_err()
            .contains("restricted entry")
    );
    let nested = dir.0.join("extra");
    fs::create_dir(&nested).unwrap();
    let audio = nested.join("restricted.wav");
    fs::write(&audio, b"RIFF").unwrap();
    let err = check_bundle(&dir.0, "suite", list).unwrap_err();
    assert!(err.contains("unlisted file: extra/restricted.wav"), "{err}");
    fs::remove_file(audio).unwrap();
    let err = check_bundle(&dir.0, "suite", list).unwrap_err();
    assert!(err.contains("unlisted directory: extra"), "{err}");
    fs::remove_dir(nested).unwrap();
    assert_eq!(check_bundle(&dir.0, "suite", list), Ok(2));
    #[cfg(unix)]
    {
        let links = Scratch::new();
        let linked = links.0.join("bundle");
        std::os::unix::fs::symlink(&dir.0, &linked).unwrap();
        for bad_root in [linked.clone(), linked.join(""), linked.join(".")] {
            let err = check_bundle(&bad_root, "suite", list).unwrap_err();
            assert!(err.contains("expected a regular bundle directory"), "{err}");
        }
    }
    fs::write(dir.0.join("LICENSE"), b"modified").unwrap();
    assert!(
        check_bundle(&dir.0, "suite", list)
            .unwrap_err()
            .contains("SHA-256 mismatch")
    );
    assert!(read_pinned(Path::new("rights/notices.json"), &sha(b"other inventory")).is_err());
}
