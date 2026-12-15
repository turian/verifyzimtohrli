use verifyzimtohrli::gradient::{
    Branch, Error, Observation, PROTOCOL_ID, RecordedScore, STEPS, Scale, UpdateStage, Verdict,
    conditioning, descent, owned_vjp, probe, replay_descent, residual, seeded_direction,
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
