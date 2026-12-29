mod support;

use verifyzimtohrli::gradient::{
    Branch, DirectionalScore, Error, Observation, PROTOCOL_ID, Probe, RecordedScore, RecordedSweep,
    STEPS,
    Scale, UpdateStage, Verdict, conditioning, descent, owned_vjp, probe, replay_descent,
    replay_probe, residual, seeded_direction,
};

// On this branch m = x[2]. With carry s = x[0] + 2*x[1] + x[2],
// D = m*s^2, so dD/dx = 2*m*s*[1,2,1] + s^2*[0,0,1].
const X: [f32; 3] = [0.25, 0.125, 0.5];
const G: [f32; 3] = [1.0, 2.0, 2.0];
const EARLY: [f32; 3] = [1.0, 0.0, 0.0];

fn analytic(x: &[f32]) -> Result<Observation, Error> {
    let s = x[0] + 2.0 * x[1] + x[2];
    let m = x[0].max(x[1]).max(x[2]);
    Ok(Observation {
        distance: m * s * s,
        branch: Branch {
            frames: [3, 3],
            bands: 1,
            maxima: [0, x.iter().position(|&v| v == m).unwrap()],
            scale: Scale::EstimateLarger,
            path: vec![(0, 0), (1, 1), (2, 2)],
            nonlinear: vec![1],
        },
        margin: f64::from(m - x[0].max(x[1])),
    })
}

#[test]
fn detects_state_and_scale_detach_then_accepts_restored_gradient() {
    for (direction, broken) in [(EARLY, [0.0, 2.0, 2.0]), ([0.0, 0.0, 1.0], [1.0, 2.0, 1.0])] {
        for (gradient, expected) in [
            (G, Verdict::Agreement),
            (broken, Verdict::Mismatch),
            (G, Verdict::Agreement),
        ] {
            let result = probe(&X, &direction, &gradient, true, analytic).unwrap();
            assert_eq!(result.original.distance, 0.5);
            assert_eq!(result.verdict, expected);
            assert_eq!(result.differences.len(), STEPS.len());
        }
    }
    let d = seeded_direction(3, 0);
    assert_eq!(d, [1.0, -1.0, -1.0]);
    assert_eq!(
        probe(&X, &d, &G, true, analytic).unwrap().verdict,
        Verdict::Agreement
    );
}

#[test]
fn projection_uses_each_rounded_displacement() {
    // At 1/2 the positive half-ulp rounds back to 1/2. The negative step is exact.
    let d = [1.0, 0.0, 2.0_f32.powi(-14)];
    let result = probe(&X, &d, &G, true, analytic).unwrap();
    let h = 2.0_f64.powi(-11);
    assert_eq!(
        result.differences[3].projected_changes,
        [-h - 2.0_f64.powi(-24), h]
    );
}

#[test]
fn checks_both_sides_even_if_the_forward_values_match_the_control() {
    for sign in [-1.0, 1.0] {
        for fault in 0..6 {
            let result = probe(&X, &EARLY, &G, true, |x| {
                let mut y = analytic(x)?;
                if (x[0] - X[0]) * sign == STEPS[0] {
                    match fault {
                        0 => y.branch.maxima[1] = 0,
                        1 => y.branch.scale = Scale::Unscaled,
                        2 => y.branch.path[2] = (2, 1),
                        3 => y.branch.nonlinear[0] = 0,
                        4 => y.branch.frames[1] += 1,
                        _ => y.margin = 0.0,
                    }
                }
                Ok(y)
            })
            .unwrap();
            assert_eq!(result.verdict, Verdict::BranchUnstable);
        }
    }
}

#[test]
fn consistently_malformed_branches_cannot_establish_agreement() {
    let baseline = probe(&X, &EARLY, &G, true, analytic).unwrap();
    assert_eq!(baseline.verdict, Verdict::Agreement);
    for fault in 0..5 {
        let bad = |x: &[f32]| {
            let mut y = analytic(x)?;
            match fault {
                0 => y.branch.path.truncate(2),       // Ends in the interior.
                1 => y.branch.path[1] = (0, 0),       // Repeats a pair.
                2 => y.branch.path.insert(2, (2, 1)), // Continues past an edge.
                3 => y.branch.maxima[1] = 3,          // Out-of-bounds maximum.
                _ => y.branch.bands = usize::MAX,     // Overflows the flattened size.
            }
            Ok(y)
        };
        assert_eq!(
            probe(&X, &EARLY, &G, true, bad).unwrap_err(),
            Error::InvalidTrace
        );
        assert_eq!(descent(&X, &G, bad).unwrap_err(), Error::InvalidTrace);
    }
    let restored = probe(&X, &EARLY, &G, true, analytic).unwrap();
    assert_eq!(restored.verdict, Verdict::Agreement);
}

#[test]
fn rejects_missing_leaking_and_nonfinite_gradients() {
    assert_eq!(owned_vjp(None, 3, 0..3), Err(Error::MissingGradient));
    let mut g = [0.0, 0.0, 0.0, 1.0, 2.0, 2.0];
    assert_eq!(owned_vjp(Some(&g), 6, 3..6).unwrap(), &G);
    for outside in [3..7, 3..3] {
        assert_eq!(owned_vjp(Some(&g), 6, outside), Err(Error::Shape));
    }
    g[1] = f32::MIN_POSITIVE;
    assert_eq!(owned_vjp(Some(&g), 6, 3..6), Err(Error::Leakage(1)));
    g[1] = f32::NAN;
    assert_eq!(
        owned_vjp(Some(&g), 6, 3..6),
        Err(Error::NonfiniteGradient(1))
    );
    // A vector for a different clip length must not be silently truncated.
    let long = [1.0, 2.0, 2.0, 0.0];
    for (direction, gradient, expected) in [
        (&EARLY[..1], &G[..], Error::InvalidDirection),
        (&EARLY[..], &long[..], Error::Shape),
        (&EARLY[..], &G[..2], Error::Shape),
    ] {
        assert_eq!(
            probe(&X, direction, gradient, true, analytic).unwrap_err(),
            expected
        );
    }
    let report = conditioning(&g).unwrap();
    assert_eq!((report.samples, report.zeros, report.nonfinite), (6, 2, 1));
    assert!(report.norms.is_none());
}

#[test]
fn keeps_unresolved_cases_separate_from_agreement() {
    let flat = |_: &[f32]| analytic(&X);
    let result = probe(&X, &EARLY, &[0.0; 3], true, flat).unwrap();
    assert_eq!(result.verdict, Verdict::Unresolved);
    let jumped = probe(&X, &EARLY, &G, true, |x| {
        let mut y = analytic(x)?;
        if x[0] - X[0] == STEPS[3] {
            y.distance += 0.01;
        }
        Ok(y)
    })
    .unwrap();
    assert_eq!(jumped.verdict, Verdict::Unresolved);
    assert_eq!(
        probe(&[1.0, 0.0, 0.0], &EARLY, &G, true, flat).unwrap_err(),
        Error::InvalidInput(0)
    );
}

#[test]
fn centered_agreement_can_hide_a_kink_or_a_stale_original_score() {
    for (kink, offset, verdict) in [
        (0.0, 0.0, Verdict::Agreement),
        (0.125, 0.0, Verdict::Unresolved),
        (0.0, 1.0 / 1024.0, Verdict::Unresolved),
        (0.0, 0.0, Verdict::Agreement),
    ] {
        let result = probe(&X, &EARLY, &G, true, |x| {
            let mut y = analytic(x)?;
            let t = x[0] - X[0];
            y.distance = 0.5 + t + 64.0 * t * t + kink * t.abs();
            if t == 0.0 {
                y.distance += offset;
            }
            Ok(y)
        })
        .unwrap();
        for d in &result.differences {
            assert_eq!(d.slope, 1.0);
            assert_eq!(d.projection, 1.0);
        }
        assert_eq!(result.verdict, verdict);
    }
}

#[test]
fn a_slope_may_change_between_steps_within_the_two_budgets() {
    // The cubic changes the two finest slopes by about 0.003, and each budget is above 0.005.
    let cubic = |v: &[f32]| {
        let t = v[0] - 0.25;
        Ok(linear_observation(0.5 + t + 4096.0 * t * t * t))
    };
    let result = probe(&[0.25], &[1.0], &[1.0], true, cubic).unwrap();
    let [coarse, fine] = [&result.differences[2], &result.differences[3]];
    assert!((coarse.slope - fine.slope).abs() > 0.002);
    assert_eq!(result.verdict, Verdict::Agreement);
}

#[test]
fn conditioning_and_bounded_descent_have_separate_controls() {
    assert_eq!(conditioning(&G).unwrap().norms, Some((3.0, 2.0)));
    let mut update = descent(&X, &G, analytic).unwrap();
    assert!(update.decreased());
    assert_eq!(update.peak_step, 1.0 / 512.0);
    // A blind binary32 maximum would hide the middle entry.
    let bad = [0.0, f32::NAN, 1.0];
    assert_eq!(bad.into_iter().fold(0.0, f32::max), 1.0);
    assert_eq!(descent(&bad, &G, analytic).unwrap_err(), Error::InvalidInput(1));
    assert_eq!(descent(&X, &bad, analytic).unwrap_err(), Error::NonfiniteGradient(1));
    let mut corrupted = descent(&X, &G, analytic).unwrap();
    corrupted.estimate[1] = f32::NAN;
    assert!(!corrupted.decreased());
    let a = (&update.original, G.as_slice());
    let delta = residual(a, (&update.updated, &[1.0, 1.0, 1.0]))
        .unwrap()
        .unwrap();
    assert_eq!((delta.peak, delta.first_worst), (1.0, 1));
    update.control.distance += f32::EPSILON;
    assert!(!update.decreased());
    update.updated.branch.scale = Scale::Unscaled;
    assert!(residual(a, (&update.updated, &G)).unwrap().is_none());
    let ascent = descent(&X, &G.map(|v| -v), analytic).unwrap();
    assert!(!ascent.decreased());
    assert_eq!(
        descent(&X, &[0.0; 3], analytic).unwrap_err(),
        Error::Stationary
    );
}

#[test]
fn replay_binds_the_protocol_and_both_controls_to_the_prescribed_bytes() {
    use UpdateStage::{NoUpdate, Original, Updated};
    let doc = include_str!("../docs/gradient.md");
    assert!(doc.contains(&format!("`{PROTOCOL_ID}`")));
    assert_eq!(
        probe(&X, &EARLY, &G, true, analytic).unwrap().protocol,
        PROTOCOL_ID
    );

    // Independent SHA-256 over the three little-endian binary32 words.
    let start = "dc924bb9b9ec98f13ffe6c968b37b564b090ae2355295ab8f4cbef4d5dd90af4";
    let end = "78c7668351866937238746a87fffa9bcce42261e24ac3ab5b113f7a6b29b3017";
    let after = [0.2490234375, 0.123046875, 0.498046875];
    let record = |stage, input: &[f32], hash: &str| RecordedScore {
        stage,
        estimate_sha256: hash.to_owned(),
        observation: analytic(input).unwrap(),
    };
    let rows = [
        record(Original, &X, start),
        record(NoUpdate, &X, start),
        record(Updated, &after, end),
    ];
    let replay = |rows: &[RecordedScore]| replay_descent(PROTOCOL_ID, &X, &G, rows);
    let baseline = replay(&rows).unwrap();
    assert_eq!(baseline.protocol, PROTOCOL_ID);
    assert_eq!((baseline.start_peak, baseline.end_peak), (0.5, after[2]));
    assert!(baseline.decreased());
    assert_eq!(
        replay_descent("directional-f32-v2", &X, &G, &rows).unwrap_err(),
        Error::Protocol
    );
    for i in 0..rows.len() {
        let mut incomplete = rows.to_vec();
        incomplete.remove(i);
        assert_eq!(replay(&incomplete).unwrap_err(), Error::UpdateInventory);
        let mut stale = rows.clone();
        stale[i].estimate_sha256 = if i == 2 { start } else { end }.to_owned();
        assert_eq!(
            replay(&stale).unwrap_err(),
            Error::EstimateDigest(rows[i].stage)
        );
    }
    let mut misordered = rows.clone();
    misordered.swap(0, 1);
    assert_eq!(replay(&misordered).unwrap_err(), Error::UpdateInventory);
    let mut changed = rows.clone();
    changed[1].observation.distance += f32::EPSILON;
    assert!(!replay(&changed).unwrap().decreased());
    let mut stagnant = rows.clone();
    stagnant[2].observation.distance = 0.5 - 8.0 * f32::EPSILON;
    assert!(!replay(&stagnant).unwrap().decreased());
    let mut switched = rows.clone();
    switched[2].observation.branch.scale = Scale::Unscaled;
    assert!(!replay(&switched).unwrap().decreased());
    assert!(replay(&rows).unwrap().decreased());
}

#[test]
fn rejects_missing_or_invalid_observations() {
    for fault in 0..4 {
        let failure = probe(&X, &EARLY, &G, true, |x| {
            let mut y = analytic(x)?;
            match fault {
                0 => y.branch.nonlinear.clear(),
                1 => y.branch.path.clear(),
                2 => y.margin = f64::NAN,
                _ => y.distance = f32::NAN,
            }
            Ok(y)
        })
        .unwrap_err();
        let expected = if fault == 3 {
            Error::InvalidDistance
        } else {
            Error::InvalidTrace
        };
        assert_eq!(failure, expected);
    }
}

const REFERENCE: [f32; 3] = [0.125, -0.0625, 0.0];

fn analytic_sweep() -> RecordedSweep {
    // Exact dyadic offsets in units of 2^-11. The independent byte recipe
    // in docs/gradient.md needs neither the verifier nor an audio library.
    let hashes = [
        "dc924bb9b9ec98f13ffe6c968b37b564b090ae2355295ab8f4cbef4d5dd90af4",
        "8724de0a6aaf2d627603bbeec74a9d73b736010190774893292ab9fd8f37b7b5",
        "f192e03be65ac2e9ed8e1b099b38262ad429613b6330757f4063049376f640b7",
        "a53417a3863235d63d85b7186c524ac9b9b969154ebed9d1c8edc949d7b4cbb4",
        "0c4b8db161ab15c1fdd0d271449325f32fa9c53895948d39343a074067425fa5",
        "d2bac7d479f497c21baf2b81c7f87954769ad35da1312f69dfcb92ff0e69a314",
        "325116facb1a3771f882ab1f1aab67c5d4bdba8418b3caf3ef152447a1a0d979",
        "0c60ef92e2c047cad0bb1f5a480e39180f6c4db14a335794cd46b51f8ba93243",
        "6c6558b1d9a2db58e2ebbb1a7092c0a646adf6473913b163601fcfa8b2f32380",
    ];
    RecordedSweep {
        protocol: PROTOCOL_ID.into(),
        reference_sha256: "ea94618053e3bdb72fe09428fdefe94a919ac080249b4f5cbcf8d4f10b3c0898".into(),
        direction_sha256: "480376c6bf738a0227f2bbf2b3506b7cde209152c0ba9a9077e5527169eb292e".into(),
        gradient_sha256: "d411227db6bb898d0654745be728a332019529892c5f936c7acb8f6187e4a9b3".into(),
        rows: [0, -8, 8, -4, 4, -2, 2, -1, 1]
            .into_iter()
            .zip(hashes)
            .map(|(n, digest)| {
                let offset = n as f32 / 2048.0;
                DirectionalScore {
                    offset,
                    estimate_sha256: digest.into(),
                    observation: analytic(&[X[0] + offset, X[1], X[2]]).unwrap(),
                }
            })
            .collect(),
    }
}

#[test]
fn replay_binds_both_perturbations_and_recomputes_the_directional_verdict() {
    let sweep = analytic_sweep();
    let replay = |s: &RecordedSweep| replay_probe(&REFERENCE, &X, &EARLY, &G, true, s);
    assert_eq!(replay(&sweep).unwrap().verdict, Verdict::Agreement);
    for i in 0..sweep.rows.len() {
        let mut bad = sweep.clone();
        bad.rows[i].estimate_sha256 = sweep.rows[(i + 1) % sweep.rows.len()]
            .estimate_sha256
            .clone();
        assert_eq!(replay(&bad).unwrap_err(), Error::SweepInputDigest(i));
        bad.rows.remove(i);
        assert_eq!(replay(&bad).unwrap_err(), Error::SweepInventory);
    }
    let mut bad = sweep.clone();
    bad.rows.swap(1, 2);
    assert_eq!(replay(&bad).unwrap_err(), Error::SweepInventory);
    bad.rows.swap(1, 2);
    bad.rows[0].offset = -0.0;
    assert_eq!(replay(&bad).unwrap_err(), Error::SweepInventory);
    let mut changed = sweep.clone();
    changed.rows[8].observation.branch.scale = Scale::Unscaled;
    assert_eq!(replay(&changed).unwrap().verdict, Verdict::BranchUnstable);
    let mut stale = sweep.clone();
    stale.protocol.clear();
    assert_eq!(replay(&stale).unwrap_err(), Error::Protocol);
    let mut stale = sweep.clone();
    stale.reference_sha256.clear();
    assert_eq!(replay(&stale).unwrap_err(), Error::ReferenceDigest);
    let mut stale = sweep.clone();
    stale.direction_sha256.clear();
    assert_eq!(replay(&stale).unwrap_err(), Error::DirectionDigest);

    // A stale gradient fails binding. A correctly hashed but detached
    // gradient reaches the numerical check and fails there instead.
    let detached = [0.0, 2.0, 2.0];
    let check_detached =
        |s: &RecordedSweep| replay_probe(&REFERENCE, &X, &EARLY, &detached, true, s);
    assert_eq!(check_detached(&sweep).unwrap_err(), Error::GradientDigest);
    let mut broken = sweep.clone();
    broken.gradient_sha256 =
        "fc039cdf723882b4c8aa5316411bd1e855338615ece66968a85da69740ba272b".into();
    assert_eq!(check_detached(&broken).unwrap().verdict, Verdict::Mismatch);
    assert_eq!(replay(&sweep).unwrap().verdict, Verdict::Agreement);
}

#[test]
fn file_replay_checks_bytes_and_recomputes_the_verdict() {
    use serde_json::{Value, json};
    use std::{fs, process};

    let scratch = support::Scratch::new();
    let dir = &scratch.0;
    let encode = |samples: [f32; 3]| {
        samples
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    for (file, x) in [("r", REFERENCE), ("x", X), ("d", EARLY), ("file_canary", G)] {
        fs::write(dir.join(file), encode(x)).unwrap();
    }
    let check = |record: &Value, code: i32, verdict: &str| {
        fs::write(dir.join("sweep"), serde_json::to_vec(record).unwrap()).unwrap();
        let result = process::Command::new(env!("CARGO_BIN_EXE_gradient"))
            .current_dir(dir)
            .args(["r", "x", "d", "file_canary", "sweep"])
            .output()
            .unwrap();
        assert!(result.stderr.is_empty());
        assert!(!String::from_utf8_lossy(&result.stdout).contains("file_canary"));
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(result.status.code(), Some(code), "{report}");
        assert_eq!(report["verdict"], verdict, "{report}");
        report
    };
    let good = json!(analytic_sweep());
    assert_eq!(
        good["rows"][0]["observation"]["distance_bits"],
        0x3f000000_u32
    );
    assert_eq!(good["rows"][1]["offset_bits"], 0xbb800000_u32);
    let report = check(&good, 0, "AGREEMENT");
    assert_eq!(report["steps"][3]["projection"], 1.0);

    // A decoder must not accept a supplied verdict anywhere in the final perturbation.
    for pointer in [
        "",
        "/rows/8",
        "/rows/8/observation",
        "/rows/8/observation/branch",
    ] {
        let mut bad = good.clone();
        bad.pointer_mut(pointer).unwrap()["private_field_canary"] = json!("AGREEMENT");
        let blocked = check(&bad, 2, "BLOCKED");
        assert!(
            blocked["detail"]
                .as_str()
                .unwrap()
                .starts_with("invalid sweep at line ")
        );
        assert!(blocked.get("steps").is_none());
        assert!(!blocked.to_string().contains("private_field_canary"));
        assert!(!blocked.to_string().contains("AGREEMENT"));
    }
    assert_eq!(check(&good, 0, "AGREEMENT"), report);
    let mut bad = good.clone();
    let branch = &mut bad["rows"][8]["observation"]["branch"];
    *branch = ["frames", "bands", "maxima", "scale", "path", "nonlinear"]
        .iter()
        .map(|name| branch[*name].clone())
        .collect();
    assert_eq!(
        check(&bad, 2, "BLOCKED")["detail"],
        "invalid sweep: expected an object with named fields"
    );
    let mut bad = good.clone();
    bad["rows"][0]["offset_bits"] = json!(0x80000000_u32);
    assert_eq!(check(&bad, 2, "BLOCKED")["detail"], "SweepInventory");
    let mut bad = good.clone();
    bad["rows"][8]["observation"]["margin"] = json!(0.0);
    let unstable = check(&bad, 2, "BRANCH_UNSTABLE");
    assert_eq!(unstable["steps"][3]["strict_margins"][1], false);
    assert_eq!(unstable["steps"][3]["plus"]["changed_entries"], 0);
    assert_eq!(unstable["steps"][3]["plus"]["first_change"], Value::Null);

    // Keep every distance fixed. Count steps as pairs, including an unmatched tail.
    let mut turns = good.clone();
    let minus = &mut turns["rows"][1]["observation"]["branch"];
    minus["path"] = json!([[0, 0], [1, 0], [1, 1], [2, 2]]);
    minus["nonlinear"] = json!([1, 0, 1]);
    let plus = &mut turns["rows"][2]["observation"]["branch"];
    plus["maxima"][1] = json!(1);
    plus["scale"] = json!("unscaled");
    turns["rows"][3]["observation"]["branch"]["nonlinear"] = json!([1, 0]);
    turns["rows"][5]["observation"]["branch"]["frames"][0] = json!(4);
    turns["rows"][6]["observation"]["branch"]["bands"] = json!(2);
    turns["rows"][7]["observation"]["branch"]["scale"] = json!("unscaled");
    let changed = check(&turns, 2, "BRANCH_UNSTABLE");
    let step = &changed["steps"][0];
    assert_eq!(step["minus"]["changed_entries"], 5);
    assert_eq!(
        step["minus"]["first_change"],
        json!({
            "field":"path", "index":1, "original":[1, 1], "perturbed":[1, 0]
        })
    );
    assert_eq!(step["plus"]["changed_entries"], 2);
    assert_eq!(
        step["plus"]["first_change"],
        json!({
            "field":"maxima", "index":1, "original":2, "perturbed":1
        })
    );
    assert_eq!(
        changed["steps"][1]["minus"]["first_change"],
        json!({
            "field":"nonlinear", "index":1, "original":null, "perturbed":0
        })
    );
    assert_eq!(changed["steps"][1]["plus"], report["steps"][1]["plus"]);
    for (i, sign, field, from, to) in [
        (2_usize, "minus", "frames", json!(3), json!(4)),
        (2, "plus", "bands", json!(1), json!(2)),
        (
            3,
            "minus",
            "scale",
            json!("estimate_larger"),
            json!("unscaled"),
        ),
    ] {
        let side = &changed["steps"][i][sign];
        assert_eq!(side["changed_entries"], 1);
        assert_eq!(
            side["first_change"],
            json!({
                "field":field, "index":0, "original":from, "perturbed":to
            })
        );
    }
    // D(x ± h) - D(x) = ±h + h²/2, with h = 1/256.
    for (side, sign) in [("minus", -1.0_f64), ("plus", 1.0)] {
        let delta = sign / 256.0 + 1.0 / 131072.0;
        assert_eq!(step[side]["distance_delta"], delta);
        assert_eq!(step[side]["absolute_delta"], delta.abs());
        assert_eq!(step[side]["projected_delta"], sign / 256.0);
        assert_eq!(step[side]["residual"], 1.0 / 131072.0);
    }
    assert_eq!(check(&good, 0, "AGREEMENT"), report);
    let mut flat = good.clone();
    for row in flat["rows"].as_array_mut().unwrap() {
        row["observation"]["distance_bits"] = json!(0x3f000000_u32);
    }
    check(&flat, 2, "UNRESOLVED");

    // Reversing the scores preserves the curvature check but flips the slope.
    let mut wrong = good.clone();
    let rows = wrong["rows"].as_array_mut().unwrap();
    for [minus, plus] in rows[1..].as_chunks_mut::<2>().0 {
        std::mem::swap(
            &mut minus["observation"]["distance_bits"],
            &mut plus["observation"]["distance_bits"],
        );
    }
    check(&wrong, 1, "MISMATCH");
    fs::write(dir.join("file_canary"), encode([0.0, 2.0, 2.0])).unwrap();
    assert_eq!(check(&good, 2, "BLOCKED")["detail"], "GradientDigest");
    fs::write(dir.join("file_canary"), &encode(G)[..11]).unwrap();
    check(&good, 2, "BLOCKED");
    fs::write(dir.join("file_canary"), encode(G)).unwrap();
    assert_eq!(check(&good, 0, "AGREEMENT"), report);
}

// Every operand reaches the decisions as binary32 or binary64. A NaN makes each
// `>` comparison false, so a guard must reject it before any verdict.
#[test]
fn nonfinite_operands_never_reach_a_directional_verdict() {
    use sha2::{Digest, Sha256};
    use verifyzimtohrli::hex::to_hex;
    let digest = |x: &[f32]| {
        let mut hash = Sha256::new();
        for v in x {
            hash.update(v.to_le_bytes());
        }
        to_hex(hash.finalize())
    };
    fn run(r: &[f32], x: &[f32], d: &[f32], g: &[f32], s: &RecordedSweep) -> Result<Verdict, Error> {
        replay_probe(r, x, d, g, true, s).map(|probe| probe.verdict)
    }
    let sweep = analytic_sweep();
    assert_eq!(run(&REFERENCE, &X, &EARLY, &G, &sweep), Ok(Verdict::Agreement));
    for v in [f32::NAN, -f32::NAN, f32::from_bits(0x7f80_0001), f32::INFINITY, f32::NEG_INFINITY] {
        for row in 0..sweep.rows.len() {
            let mut bad = sweep.clone();
            bad.rows[row].observation.distance = v;
            assert_eq!(run(&REFERENCE, &X, &EARLY, &G, &bad), Err(Error::InvalidDistance));
            let mut bad = sweep.clone();
            bad.rows[row].observation.margin = f64::from(v);
            assert_eq!(run(&REFERENCE, &X, &EARLY, &G, &bad), Err(Error::InvalidTrace));
        }
        // Rebind each digest so only the numerical guard can reject the operand.
        for k in 0..3 {
            let (mut r, mut x, mut d, mut g) = (REFERENCE, X, EARLY, G);
            r[k] = v;
            x[k] = v;
            d[k] = v;
            g[k] = v;
            let mut s = sweep.clone();
            s.reference_sha256 = digest(&r);
            assert_eq!(run(&r, &X, &EARLY, &G, &s), Err(Error::InvalidInput(k)));
            assert_eq!(run(&REFERENCE, &x, &EARLY, &G, &sweep), Err(Error::InvalidInput(k)));
            let mut s = sweep.clone();
            s.direction_sha256 = digest(&d);
            assert_eq!(run(&REFERENCE, &X, &d, &G, &s), Err(Error::InvalidDirection));
            let mut s = sweep.clone();
            s.gradient_sha256 = digest(&g);
            assert_eq!(run(&REFERENCE, &X, &EARLY, &g, &s), Err(Error::NonfiniteGradient(k)));
        }
    }
    // Finite specials are valid distance words. Only the original and the two
    // finest steps enter the numerical decisions, as docs/gradient.md states.
    // A positive zero margin is a tie and marks the sweep unstable; negative
    // zero is rejected as an invalid trace.
    for v in [-0.0, f32::from_bits(1)] {
        for row in 0..sweep.rows.len() {
            let mut bad = sweep.clone();
            bad.rows[row].observation.distance = v;
            let verdict = run(&REFERENCE, &X, &EARLY, &G, &bad).unwrap();
            let decisive = row == 0 || row >= 5;
            assert_eq!(verdict == Verdict::Agreement, !decisive, "row {row}: {verdict:?}");
        }
    }
    for row in 0..sweep.rows.len() {
        let mut tie = sweep.clone();
        tie.rows[row].observation.margin = 0.0;
        assert_eq!(run(&REFERENCE, &X, &EARLY, &G, &tie), Ok(Verdict::BranchUnstable));

        let mut neg_zero = sweep.clone();
        neg_zero.rows[row].observation.margin = f64::from_bits(0x8000_0000_0000_0000);
        assert_eq!(run(&REFERENCE, &X, &EARLY, &G, &neg_zero), Err(Error::InvalidTrace));
    }

    // Bit-exact #313 witness via gradient::residual: distance = +0.0, margin = -0.0.
    let mut obs = analytic(&X).unwrap();
    obs.distance = f32::from_bits(0x0000_0000);
    obs.margin = f64::from_bits(0x8000_0000_0000_0000);
    assert_eq!(residual((&obs, &G), (&obs, &G)).unwrap_err(), Error::InvalidTrace);
    obs.margin = -1e-300;
    assert_eq!(residual((&obs, &G), (&obs, &G)).unwrap_err(), Error::InvalidTrace);
    obs.margin = f64::from_bits(0x0000_0000_0000_0000);
    assert!(residual((&obs, &G), (&obs, &G)).unwrap().is_none());
}

fn linear_observation(distance: f32) -> Observation {
    Observation {
        distance,
        branch: Branch {
            frames: [2, 2],
            bands: 1,
            maxima: [0, 0],
            scale: Scale::Unscaled,
            path: vec![(0, 0), (1, 1)],
            nonlinear: vec![1],
        },
        margin: 0.25,
    }
}

#[test]
fn cancellation_witness_rejects_wrong_gradient_and_accepts_true_gradient() {
    let x = [0.25_f32; 4];
    let d = [1.0_f32; 4];
    let wrong_g = [2.0_f32.powi(60), -1.0, -2.0_f32.powi(60), 1.0];
    let true_g = [0.0_f32, 0.0, 0.0, 1.0];
    let linear = |v: &[f32]| Ok(linear_observation(0.25 + v[3]));

    // Planted-mistake control: left-to-right binary64 summation absorbs -1 into 2^60,
    // yielding projection == 1.0 (matching slope == 1.0) and projected_changes == [-h, +h].
    for h in STEPS {
        let a = x.map(|v| v - h);
        let b = x.map(|v| v + h);
        let span = 2.0 * f64::from(h);
        let naive_projection = wrong_g
            .iter()
            .zip(a.iter().zip(&b))
            .map(|(&g, (&l, &r))| f64::from(g) * (f64::from(r) - f64::from(l)))
            .sum::<f64>()
            / span;
        assert_eq!(naive_projection, 1.0);
        let naive_changes = [&a, &b].map(|shifted| {
            wrong_g
                .iter()
                .zip(x.iter().zip(shifted))
                .map(|(&g, (&base, &y))| f64::from(g) * (f64::from(y) - f64::from(base)))
                .sum::<f64>()
        });
        assert_eq!(naive_changes, [-f64::from(h), f64::from(h)]);
    }

    // Negative control: exact dyadic accumulation computes g . d == 0 and rejects wrong_g.
    let wrong = probe(&x, &d, &wrong_g, true, linear).unwrap();
    assert_eq!(wrong.verdict, Verdict::Mismatch);
    for diff in &wrong.differences {
        assert_eq!(diff.slope, 1.0);
        assert_eq!(diff.projection, 0.0);
        assert_eq!(diff.projected_changes, [0.0, 0.0]);
    }

    // Extreme binary32 cancellation near f32::MAX still preserves the exact residual.
    let max_g = [f32::MAX, -1.0, -f32::MAX, 1.0];
    let extreme = probe(&x, &d, &max_g, true, linear).unwrap();
    assert_eq!(extreme.verdict, Verdict::Mismatch);
    for diff in &extreme.differences {
        assert_eq!(diff.projection, 0.0);
        assert_eq!(diff.projected_changes, [0.0, 0.0]);
    }

    // Positive control: the true gradient agrees with exact slope and projected changes.
    let good = probe(&x, &d, &true_g, true, linear).unwrap();
    assert_eq!(good.verdict, Verdict::Agreement);
    for diff in &good.differences {
        assert_eq!(diff.slope, 1.0);
        assert_eq!(diff.projection, 1.0);
        assert_eq!(
            diff.projected_changes,
            [-f64::from(diff.h), f64::from(diff.h)]
        );
    }
}

// The other agreement cases here have slopes of size 1 or more, where 0.005 / slope
// is no looser than 0.005 * slope. At slope 1/4 it would accept a gradient 4% too large.
#[test]
fn tolerance_shrinks_with_a_gentle_slope() {
    let gentle = |v: &[f32]| Ok(linear_observation(0.25 + v[0] / 4.0));
    for (gradient, expected) in [(0.25, Verdict::Agreement), (0.26, Verdict::Mismatch)] {
        let result = probe(&[0.25], &[1.0], &[gradient], true, gentle).unwrap();
        assert_eq!(result.verdict, expected);
        for d in &result.differences {
            assert_eq!(d.slope, 0.25);
            assert_eq!(d.budget, 2.0_f64.powi(-22) / f64::from(d.h) + 0.00125);
        }
    }
}

#[test]
fn exponent_separated_displacement_preserves_exact_projected_changes() {
    let x = [2.0_f32.powi(-100), 0.0, 0.25];
    let d = [1.0_f32; 3];
    let g = [2.0_f32.powi(100), -2.0_f32.powi(100), 1.0];
    let linear = |v: &[f32]| Ok(linear_observation(0.25 + v[2]));

    // Planted-mistake control: subtracting f64::from(y) - f64::from(base) before
    // multiplying by g rounds away 2^-100 and misses the exact -1.0 offset on both sides.
    for h in STEPS {
        let a = x.map(|v| v - h);
        let b = x.map(|v| v + h);
        assert_eq!(f64::from(a[0]) - f64::from(x[0]), -f64::from(h));
        assert_eq!(f64::from(b[0]) - f64::from(x[0]), f64::from(h));
        let unsplit_changes = [&a, &b].map(|shifted| {
            g.iter()
                .zip(x.iter().zip(shifted))
                .map(|(&gv, (&base, &y))| f64::from(gv) * (f64::from(y) - f64::from(base)))
                .sum::<f64>()
        });
        assert_eq!(unsplit_changes, [-f64::from(h), f64::from(h)]);
    }

    // Splitting into exact products g_i * y_i - g_i * base_i retains the exact -1.0 offset.
    // The step on 2^-100 is rounded, so the sweep cannot certify agreement.
    let agreed = probe(&x, &d, &g, true, linear).unwrap();
    assert_eq!(agreed.verdict, Verdict::InexactDisplacement);
    for diff in &agreed.differences {
        assert_eq!(diff.projection, 1.0);
        assert_eq!(
            diff.projected_changes,
            [-1.0 - f64::from(diff.h), -1.0 + f64::from(diff.h)]
        );
    }

    let wrong = probe(&x, &d, &[2.0_f32.powi(100), -2.0_f32.powi(100), 0.0], true, linear)
        .unwrap();
    assert_eq!(wrong.verdict, Verdict::InexactDisplacement);
    for diff in &wrong.differences {
        assert_eq!(diff.projection, 0.0);
        assert_eq!(diff.projected_changes, [-1.0, -1.0]);
    }
}

#[test]
fn nonpeak_nan_is_rejected_even_when_the_updated_digest_matches() {
    use sha2::{Digest, Sha256};
    use verifyzimtohrli::hex::to_hex;

    let mut update = descent(&X, &G, analytic).unwrap();
    assert!(update.decreased());
    let original = update.estimate[0];
    let digest = update.updated_sha256.clone();
    update.estimate[0] = f32::NAN;
    assert_eq!(
        update.estimate.iter().map(|x| x.abs()).fold(0.0, f32::max),
        update.end_peak
    );
    let bytes: Vec<_> = update.estimate.iter().flat_map(|x| x.to_le_bytes()).collect();
    update.updated_sha256 = to_hex(Sha256::digest(bytes));
    assert_ne!(update.updated_sha256, digest);
    assert!(!update.decreased());
    update.estimate[0] = original;
    update.updated_sha256 = digest;
    assert!(update.decreased());
}

#[test]
fn update_decreased_revalidates_recorded_invariants_after_mutation() {
    let make = || descent(&X, &G, analytic).unwrap();
    assert!(make().decreased());

    let cases: &[(&str, fn(&mut verifyzimtohrli::gradient::Update))] = &[
        ("stale protocol", |u| u.protocol = "directional-f32-v2"),
        ("updated distance -inf", |u| u.updated.distance = f32::NEG_INFINITY),
        ("updated distance NaN", |u| u.updated.distance = f32::NAN),
        ("updated distance negative", |u| u.updated.distance = -0.1),
        ("updated distance > 1", |u| u.updated.distance = 1.5),
        ("original and control distance +inf", |u| {
            u.original.distance = f32::INFINITY;
            u.control.distance = f32::INFINITY;
        }),
        ("original and control distance > 1", |u| {
            u.original.distance = 1.5;
            u.control.distance = 1.5;
        }),
        ("original and control distance NaN", |u| {
            u.original.distance = f32::NAN;
            u.control.distance = f32::NAN;
        }),
        ("peak_step +inf", |u| u.peak_step = f32::INFINITY),
        ("peak_step NaN", |u| u.peak_step = f32::NAN),
        ("peak_step zero", |u| u.peak_step = 0.0),
        ("peak_step negative", |u| u.peak_step = -1.0 / 512.0),
        ("peak_step exceeds step bound", |u| u.peak_step = 1.0),
        ("original margin +inf", |u| u.original.margin = f64::INFINITY),
        ("control margin +inf", |u| u.control.margin = f64::INFINITY),
        ("updated margin +inf", |u| u.updated.margin = f64::INFINITY),
        ("original margin NaN", |u| u.original.margin = f64::NAN),
        ("updated margin zero", |u| u.updated.margin = 0.0),
        ("updated margin negative", |u| u.updated.margin = -0.1),
        ("consistently malformed path", |u| {
            u.original.branch.path.clear();
            u.control.branch.path.clear();
            u.updated.branch.path.clear();
        }),
        ("consistently empty nonlinear flags", |u| {
            u.original.branch.nonlinear.clear();
            u.control.branch.nonlinear.clear();
            u.updated.branch.nonlinear.clear();
        }),
        ("consistently out-of-bounds maxima", |u| {
            u.original.branch.maxima[1] = 99;
            u.control.branch.maxima[1] = 99;
            u.updated.branch.maxima[1] = 99;
        }),
        ("start_peak out of range", |u| u.start_peak = 1.5),
        ("start_peak NaN", |u| u.start_peak = f32::NAN),
        ("start_peak negative zero", |u| u.start_peak = -0.0),
        ("end_peak mismatch", |u| u.end_peak = 0.0),
        ("estimate sample out of range", |u| u.estimate[0] = 2.0),
        ("empty estimate", |u| u.estimate.clear()),
        ("start_sha256 equals updated_sha256", |u| {
            u.start_sha256 = u.updated_sha256.clone();
        }),
        ("start_sha256 cleared", |u| u.start_sha256.clear()),
        ("updated_sha256 cleared", |u| u.updated_sha256.clear()),
    ];

    for &(label, mutate) in cases {
        let mut update = make();
        mutate(&mut update);
        assert!(
            !update.decreased(),
            "expected decreased() == false for {label}"
        );
    }

    assert!(make().decreased());
}

/// D = 1/2 + slopes . (v - x) + `kink` * |v0 - x0|, probed with the gradient `g`.
fn rounding_witness(x: &[f32], d: &[f32], slopes: &[f64], g: &[f32], kink: f64) -> Probe {
    let score = |v: &[f32]| {
        let sum: f64 = v
            .iter()
            .zip(x)
            .zip(slopes)
            .map(|((&a, &b), &s)| s * (f64::from(a) - f64::from(b)))
            .sum();
        let corner = kink * (f64::from(v[0]) - f64::from(x[0])).abs();
        Ok(linear_observation((0.5 + sum + corner) as f32))
    };
    probe(x, d, g, true, score).unwrap()
}

// https://github.com/turian/verifyzimtohrli/issues/259
#[test]
fn an_exact_linear_gradient_agrees_once_the_direction_has_exact_steps() {
    // Above 1/2 the small steps round away at h = 2^-11. Below 1/2 they are exact,
    // so the one-sided gap picks up a linear term that is not curvature.
    let x = [0.5; 4096];
    let ones = [1.0; 4096];
    let mut d = vec![2.0_f32.powi(-14); 4096];
    d[0] = 1.0;
    let rounded = rounding_witness(&x, &d, &[1.0; 4096], &ones, 0.0);
    assert_eq!(rounded.verdict, Verdict::InexactDisplacement);
    d[1..].fill(0.0);
    let exact = rounding_witness(&x, &d, &[1.0; 4096], &ones, 0.0);
    assert_eq!(exact.verdict, Verdict::Agreement);
}

#[test]
fn rounded_steps_cannot_cancel_a_kink() {
    // The score's own large slopes meet the rounding and cancel its 1/8 kink in the
    // one-sided gap. Every v3 gate passes with the matching gradient.
    let x = [0.25, 0.5, 0.5];
    let d = [1.0, 2.0_f32.powi(-14), 2.0_f32.powi(-15)];
    let slopes = [1.0, 4096.0 / 3.0, -8192.0 / 3.0];
    let g = slopes.map(|v| v as f32);
    let hidden = rounding_witness(&x, &d, &slopes, &g, 0.125);
    let [coarse, fine] = [&hidden.differences[2], &hidden.differences[3]];
    let gap = 2.0 * fine.one_sided_gap - coarse.one_sided_gap;
    assert!(gap.abs() <= 2.0 * (2.0 * fine.budget + coarse.budget));
    assert!((fine.slope - coarse.slope).abs() <= fine.budget + coarse.budget);
    for step in [coarse, fine] {
        assert!((step.slope - step.projection).abs() <= step.budget);
    }
    assert_eq!(hidden.verdict, Verdict::InexactDisplacement);
    // A one-sided derivative of the kinked score would read as a mismatch.
    for first in [0.875, 1.125] {
        let one_sided = [first, g[1], g[2]];
        let probe = rounding_witness(&x, &d, &slopes, &one_sided, 0.125);
        assert_eq!(probe.verdict, Verdict::InexactDisplacement);
    }
    // A changed branch is still reported as such on rounded steps.
    let unstable = probe(&x, &d, &g, true, |_| {
        Ok(Observation {
            margin: 0.0,
            ..linear_observation(0.5)
        })
    });
    assert_eq!(unstable.unwrap().verdict, Verdict::BranchUnstable);
    // With exact steps the same kink shows in the gap, whatever the gradient says.
    let exact_d = [1.0, 0.0, 0.0];
    // A kink of 1/128 gives a gap of 1/64, inside the allowance of about 1/31.
    for (kink, expected) in [
        (0.125, Verdict::Unresolved),
        (1.0 / 128.0, Verdict::Agreement),
        (0.0, Verdict::Agreement),
    ] {
        let probe = rounding_witness(&x, &exact_d, &slopes, &g, kink);
        assert_eq!(probe.verdict, expected);
    }
    let wrong = rounding_witness(&x, &exact_d, &slopes, &[2.0, g[1], g[2]], 0.0);
    assert_eq!(wrong.verdict, Verdict::Mismatch);
}
