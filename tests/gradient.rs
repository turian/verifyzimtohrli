mod support;

use verifyzimtohrli::gradient::{
    Branch, DirectionalScore, Error, Observation, PROTOCOL_ID, RecordedScore, RecordedSweep, STEPS,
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
fn linear_function_with_asymmetric_binary32_rounding_agrees() {
    let n = 4096;
    let x = vec![0.5_f32; n];
    let g = vec![1.0_f32; n];
    let mut d = vec![2.0_f32.powi(-14); n];
    d[0] = 1.0;

    let linear = |v: &[f32], kink: f64, offset: f64| -> Result<Observation, Error> {
        let delta: f64 = v
            .iter()
            .zip(&x)
            .zip(&g)
            .map(|((&vi, &xi), &gi)| f64::from(gi) * (f64::from(vi) - f64::from(xi)))
            .sum();
        let t = f64::from(v[0]) - f64::from(x[0]);
        let bump = if t == 0.0 { offset } else { 0.0 };
        Ok(Observation {
            distance: (0.5 + delta + kink * t.abs() + bump) as f32,
            branch: Branch {
                frames: [1, 1],
                bands: 1,
                maxima: [0, 0],
                scale: Scale::Unscaled,
                path: vec![(0, 0)],
                nonlinear: vec![1],
            },
            margin: 1.0,
        })
    };

    // At h = 2^-11, x + h*d rounds back to 0.5 on coordinates 1..n while x - h*d is exact.
    let result = probe(&x, &d, &g, true, |v| linear(v, 0.0, 0.0)).unwrap();
    let fine = &result.differences[STEPS.len() - 2..];
    assert_eq!(
        fine[1].projected_changes[0] + fine[1].projected_changes[1],
        -(n as f64 - 1.0) * 2.0_f64.powi(-25)
    );
    for diff in &result.differences {
        assert_eq!(diff.one_sided_gap, 0.0);
        assert_eq!(diff.slope, diff.projection);
    }
    assert_eq!(result.verdict, Verdict::Agreement);

    // Balanced opposite signs keep the fine chord slopes close while still triggering
    // one-sided binary32 rounding asymmetry on 4094 coordinates.
    let mut alternating = vec![0.0_f32; n];
    alternating[0] = 1.0;
    alternating[1..2049].fill(2.0_f32.powi(-14));
    alternating[2049..4095].fill(-2.0_f32.powi(-14));
    let alt = probe(&x, &alternating, &g, true, |v| linear(v, 0.0, 0.0)).unwrap();
    assert_eq!(alt.verdict, Verdict::Agreement);
    for diff in &alt.differences {
        assert_eq!(diff.one_sided_gap, 0.0);
    }

    // Wrong gradient, kinks and stale center scores still fail under asymmetric rounding.
    let mut wrong = g.clone();
    wrong[0] = 0.0;
    assert_eq!(
        probe(&x, &d, &wrong, true, |v| linear(v, 0.0, 0.0))
            .unwrap()
            .verdict,
        Verdict::Mismatch
    );
    assert_eq!(
        probe(&x, &d, &g, true, |v| linear(v, 0.125, 0.0))
            .unwrap()
            .verdict,
        Verdict::Unresolved
    );
    assert_eq!(
        probe(&x, &d, &g, true, |v| linear(v, 0.0, 1.0 / 1024.0))
            .unwrap()
            .verdict,
        Verdict::Unresolved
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
    g[1] = f32::MIN_POSITIVE;
    assert_eq!(owned_vjp(Some(&g), 6, 3..6), Err(Error::Leakage(1)));
    g[1] = f32::NAN;
    assert_eq!(
        owned_vjp(Some(&g), 6, 3..6),
        Err(Error::NonfiniteGradient(1))
    );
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
fn conditioning_and_bounded_descent_have_separate_controls() {
    assert_eq!(conditioning(&G).unwrap().norms, Some((3.0, 2.0)));
    let mut update = descent(&X, &G, analytic).unwrap();
    assert!(update.decreased());
    assert_eq!(update.peak_step, 1.0 / 512.0);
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
    let digest = |x: &[f32]| {
        let mut hash = Sha256::new();
        for v in x {
            hash.update(v.to_le_bytes());
        }
        format!("{:x}", hash.finalize())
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
    // Finite specials are valid words. Only the original and the two finest steps
    // enter the numerical decisions, as docs/gradient.md states. A signed zero
    // margin is a tie and marks the sweep unstable.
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
        let mut bad = sweep.clone();
        bad.rows[row].observation.margin = -0.0;
        assert_eq!(run(&REFERENCE, &X, &EARLY, &G, &bad), Ok(Verdict::BranchUnstable));
    }
}
