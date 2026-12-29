mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;
use verifyzimtohrli::hex::to_hex;

const CHALLENGE: &str = "zimtohrli_challenge_era";
const GOOGLE: &str = "zimtohrli_google_latest";
// Published v0.9.1 (e999da87), v0.9.2 (85ff927f), and v0.9.3 (3bfe4d3f) adapter labels:
// turian/torchzimtohrli integrations/audio_factors/score_pairs.py.
const TORCH: &str = "torchzimtohrli_0_9_1_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const TORCH_092: &str = "torchzimtohrli_0_9_2_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const TORCH_093: &str = "torchzimtohrli_0_9_3_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
// Unaccepted releases and an alternate Google pin (v0.2.1 tag).
const OLD_RELEASE: &str = "torchzimtohrli_0_9_0_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const UNPINNED_094: &str = "torchzimtohrli_0_9_4_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const UNPINNED_095: &str = "torchzimtohrli_0_9_5_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const UNPINNED_096: &str = "torchzimtohrli_0_9_6_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const UNPINNED_097: &str = "torchzimtohrli_0_9_7_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const SKIPPED_098: &str = "torchzimtohrli_0_9_8_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const UNPINNED_099: &str = "torchzimtohrli_0_9_9_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const UNPINNED_0910: &str = "torchzimtohrli_0_9_10_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const RC_RELEASE: &str = "torchzimtohrli_0_9_3rc1_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";
const OTHER_PIN: &str = "torchzimtohrli_0_9_3_5c23d9e76958edcec0d596ba2073916ee33dbfa7";

// scipy.io.wavfile.write(buf, 48000, np.array([[1, 0]], dtype=np.float32)), SciPy 1.15.3.
const STEREO: &[u8] = b"RIFF:\0\0\0WAVEfmt \x12\0\0\0\x03\0\x02\0\x80\xbb\0\0\0\xdc\x05\0\
    \x08\0 \0\0\0fact\x04\0\0\0\x01\0\0\0data\x08\0\0\0\0\0\x80?\0\0\0\0";

fn wave(left: f32) -> Vec<u8> {
    let mut bytes = STEREO.to_vec();
    bytes[58..62].copy_from_slice(&left.to_le_bytes());
    bytes
}

// The same one-frame stereo file with both channels replaced.
fn stereo(left: f32, right: f32) -> Vec<u8> {
    let mut bytes = wave(left);
    bytes[62..66].copy_from_slice(&right.to_le_bytes());
    bytes
}

fn jsonl(rows: &[Value]) -> String {
    // Leading whitespace distinguishes the input bytes from reserialized rows.
    rows.iter().map(|row| format!(" {row}\n")).collect()
}

#[test]
fn recount_worker_blocks_in_manifest_order_and_preserve_unequal_channels() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let digest = |bytes: &[u8]| to_hex(Sha256::digest(bytes));
    // Two samples outside, with the peak in the last one.
    let outside = stereo(-1.25, 1.5);
    fs::write(root.join("a.wav"), STEREO).unwrap();
    fs::write(root.join("b.wav"), &outside).unwrap();
    fs::write(root.join("c.wav"), stereo(0.5, -0.25)).unwrap();
    let pair = |key: &str, reference: &str, estimate: &str| {
        let hash = |path: &str| digest(&fs::read(root.join(path)).unwrap());
        json!({
            "pair_key":key, "item_key":null, "role":null,
            "reference_path":reference, "reference_sha256":hash(reference),
            "output_path":estimate, "output_sha256":hash(estimate),
        })
    };
    let pairs = [
        pair("private/key", "a.wav", "a.wav"),
        pair("both", "b.wav", "b.wav"),
        pair("estimate", "c.wav", "b.wav"),
    ];
    let manifest = jsonl(&pairs);
    let stage = |text: &str| {
        for name in ["native-pairs", "torch-pairs"] {
            fs::write(root.join(name), text).unwrap();
        }
    };
    stage(&manifest);
    // Each pair's raw (peak, count above 1) for its reference and estimate, by
    // hand: a.wav holds 1.0 and 0.0, b.wav -1.25 and 1.5, c.wav 0.5 and -0.25.
    // A magnitude of exactly 1 is inside the range. Python's worker writes the count as a float.
    let sides = [
        [(1.0, 0.0), (1.0, 0.0)],
        [(1.5, 2.0), (1.5, 2.0)],
        [(0.5, 0.0), (1.5, 2.0)],
    ];
    let scored = |x: f64| json!({"status":"scored", "value":x, "reason":null});
    // Since audio-factors #7795 every pair is scored, out-of-range sides clipped.
    // The native worker adds each side's level. The 0.9.1 adapter adds none.
    let block = |metric: &str, values: [f64; 2], with_levels: bool| {
        let mut rows = Vec::new();
        for (pair, [(rp, ro), (ep, eo)]) in pairs.iter().zip(sides) {
            let mut outputs = json!({"channel_distances":values.map(scored)});
            if with_levels {
                outputs["reference_peak_absolute"] = scored(rp);
                outputs["reference_samples_outside_unit_range"] = scored(ro);
                outputs["estimate_peak_absolute"] = scored(ep);
                outputs["estimate_samples_outside_unit_range"] = scored(eo);
            }
            rows.push(json!({"pair_key":pair["pair_key"], "metric_name":metric,
                             "outputs":outputs}));
        }
        rows
    };
    let mut native = block(CHALLENGE, [0.0, 0.0], true);
    native.extend(block(GOOGLE, [0.0, 1.0], true));
    let torch = block(TORCH, [0.0, 1.0], false);
    fs::write(root.join("native"), jsonl(&native)).unwrap();
    let command = |frozen: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_application"));
        cmd.current_dir(root)
            .arg(digest(frozen.as_bytes()))
            .args(["native-pairs", "native", "torch-pairs", "torch"]);
        cmd
    };
    let compare = |rows: &[Value]| {
        fs::write(root.join("torch"), jsonl(rows)).unwrap();
        let out = command(&manifest).output().unwrap();
        assert!(out.status.success(), "{:?}", out.stderr);
        assert!(out.stderr.is_empty());
        assert!(!String::from_utf8_lossy(&out.stdout).contains("private"));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    let clean = compare(&torch);
    assert_eq!(clean["candidate"], TORCH);
    // Both out-of-range pairs are scored, clipped, as #7795 rules.
    assert_eq!(clean["scored_pairs"], 3);
    assert_eq!(clean["clipped_pairs"], 2);
    assert_eq!(clean["scored_channels"], 6);
    assert!(clean.get("ineligible_pairs").is_none());
    assert_eq!(clean[GOOGLE]["channel_distances"]["different"], 0);
    assert_eq!(clean[CHALLENGE]["distance"]["max_abs"], 0.5);
    assert_eq!(clean[CHALLENGE]["channel_rms"]["max_abs"], 0.5f64.sqrt());
    let out = command(&manifest).arg("private.json").output().unwrap();
    assert!(out.status.success());
    assert!(out.stderr.is_empty());
    assert_eq!(serde_json::from_slice::<Value>(&out.stdout).unwrap(), clean);
    for profile in [CHALLENGE, GOOGLE] {
        assert!(clean[profile].get("first_unequal").is_none());
    }
    for field in [
        "manifest_sha256",
        "native_scores_sha256",
        "torch_scores_sha256",
        "first_unequal",
    ] {
        assert!(clean.get(field).is_none());
    }
    let bytes = fs::read(root.join("private.json")).unwrap();
    let receipt: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(receipt["summary"], clean);
    assert_eq!(receipt["manifest_sha256"], digest(manifest.as_bytes()));
    assert_eq!(receipt["native_scores_sha256"], digest(jsonl(&native).as_bytes()));
    assert_eq!(receipt["torch_scores_sha256"], digest(jsonl(&torch).as_bytes()));
    assert_eq!(receipt["first_unequal"], json!({
        (CHALLENGE):{"pair_index":0, "channel":1, "native":0.0, "torch":1.0},
        (GOOGLE):null
    }));
    let swapped = compare(&block(TORCH, [1.0, 0.0], false));
    assert_eq!(swapped[GOOGLE]["channel_distances"]["different"], 6);
    assert_eq!(swapped[GOOGLE]["distance"]["different"], 0);
    assert_eq!(swapped[GOOGLE]["channel_rms"]["different"], 0);

    // A half-step is binary32 but impossible for pinned Google. Exercise
    // the Google words just inside each endpoint and allow both peers the half-step.
    let step = 2.0_f64.powi(-24);
    let half = step / 2.0;
    let mut neighbors = block(CHALLENGE, [half, 0.5], true);
    neighbors.extend(block(GOOGLE, [step, 1.0 - step], true));
    fs::write(root.join("native"), jsonl(&neighbors)).unwrap();
    let nearby = compare(&block(TORCH, [half, 0.5], false));
    assert_eq!(nearby[CHALLENGE]["channel_distances"]["different"], 0);
    assert_eq!(nearby[GOOGLE]["channel_distances"]["different"], 6);
    fs::write(root.join("native"), jsonl(&native)).unwrap();
    assert_eq!(compare(&torch), clean);

    let blocked = |frozen: &str, reason: &str| {
        let out = command(frozen).output().unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, format!("BLOCKED {reason}\n").as_bytes());
    };
    let reject = |name: &str, changed: &[u8], reason: &str| {
        let path = root.join(name);
        let original = fs::read(&path).unwrap();
        fs::write(&path, changed).unwrap();
        blocked(&manifest, reason);
        fs::write(&path, original).unwrap();
        assert_eq!(compare(&torch), clean);
    };
    reject("native-pairs", b"{}\n", "staged manifest identity");
    reject("torch-pairs", b"{}\n", "staged manifest identity");
    reject("a.wav", &outside, "staged WAV identity");
    reject("torch", jsonl(&torch[1..]).as_bytes(), "worker pair coverage");
    // Negating a channel preserves RMS. Reject it before either reduction.
    let above_one = f64::from(1.0_f32.next_up());
    let profiles = [("native", &native, 0), ("native", &native, 3), ("torch", &torch, 0)];
    for (file, rows, index) in profiles {
        for value in [-1.0, above_one, 0.5 + half] {
            let mut changed = rows.clone();
            changed[index]["outputs"]["channel_distances"][1]["value"] = json!(value);
            reject(file, jsonl(&changed).as_bytes(), "invalid worker distance");
        }
    }
    let mut off_grid = native.clone();
    off_grid[3]["outputs"]["channel_distances"][0]["value"] = json!(half);
    reject("native", jsonl(&off_grid).as_bytes(), "invalid worker distance");
    let repeated = jsonl(&torch).replacen(r#""value":0.0"#, r#""value":1.0,"value":0.0"#, 1);
    reject("torch", repeated.as_bytes(), "invalid score JSONL");
    let mut undefined = native.clone();
    undefined[3]["outputs"]["channel_distances"][1] =
        json!({"status":"upstream_undefined", "value":null, "reason":"not_a_number"});
    reject("native", jsonl(&undefined).as_bytes(), "missing worker measurement");
    // A failed singleton retry marks every channel of that pair missing.
    let mut failed = torch.clone();
    let missing = json!({"status":"failed", "value":null, "reason":"candidate_scoring_error"});
    failed[0]["outputs"]["channel_distances"] = json!([missing, missing]);
    reject("torch", jsonl(&failed).as_bytes(), "missing worker measurement");
    native.swap(0, 3);
    reject("native", jsonl(&native).as_bytes(), "worker key, order or profile");
    native.swap(0, 3);
    let mut duplicate = torch.clone();
    duplicate[1] = torch[0].clone();
    reject("torch", jsonl(&duplicate).as_bytes(), "worker key, order or profile");
    for (pointer, value, reason) in [
        ("/metric_name", json!(GOOGLE), "worker key, order or profile"),
        ("/metric_name", json!(OLD_RELEASE), "worker key, order or profile"),
        ("/metric_name", json!(OTHER_PIN), "worker key, order or profile"),
        ("/outputs/channel_distances", json!([]), "worker channel count"),
        ("/outputs/channel_distances/0/value", json!(null), "invalid worker distance"),
        ("/outputs/channel_distances/0/status", json!("failed"), "missing worker measurement"),
    ] {
        let mut bad = torch.clone();
        *bad[0].pointer_mut(pointer).unwrap() = value;
        reject("torch", jsonl(&bad).as_bytes(), reason);
    }
    // The rule before #7795 marked an out-of-range pair ineligible on every
    // channel. A worker still doing that, native or candidate, is refused.
    for (file, rows, index) in [("native", &native, 1), ("native", &native, 5), ("torch", &torch, 2)] {
        let mut old_rule = rows.clone();
        let reason = if index % 3 == 2 { "estimate" } else { "reference" };
        let ineligible = json!({"status":"ineligible", "value":null,
                                "reason":format!("{reason}_samples_outside_unit_range")});
        old_rule[index]["outputs"]["channel_distances"] = json!([ineligible, ineligible]);
        let why = "ineligible row from a worker that does not clip";
        reject(file, jsonl(&old_rule).as_bytes(), why);
    }
    // An output nobody declared is still refused, on either worker, as is a
    // level written as null instead of left out.
    for (file, rows, output, value) in [
        ("native", &native, "unexpected_output", scored(0.0)),
        ("torch", &torch, "unexpected_output", scored(0.0)),
        ("torch", &torch, "reference_peak_absolute", json!(null)),
    ] {
        let mut unknown = rows.clone();
        unknown[0]["outputs"][output] = value;
        reject(file, jsonl(&unknown).as_bytes(), "invalid score JSONL");
    }
    // Each level is recounted from the staged bytes, never taken from the
    // worker: one float32 step on a peak, one sample on a count, a missing or
    // unscored level, on either native block, is refused.
    // The right value still fails with another status, with a reason, or moved
    // by one binary64 step.
    let peak_up = f64::from(1.5_f32.next_up());
    let binary64_up = f64::from_bits(1.5_f64.to_bits() + 1);
    let tampered_levels = [
        ("reference_peak_absolute", scored(peak_up)),
        ("estimate_peak_absolute", scored(f64::from(1.5_f32.next_down()))),
        ("reference_samples_outside_unit_range", scored(1.0)),
        ("estimate_samples_outside_unit_range", scored(0.0)),
        ("reference_peak_absolute", json!({"status":"failed", "value":null, "reason":"x"})),
        ("reference_peak_absolute", json!({"status":"failed", "value":1.5, "reason":null})),
        ("reference_peak_absolute", json!({"status":"scored", "value":1.5, "reason":"x"})),
        ("reference_peak_absolute", scored(binary64_up)),
    ];
    for index in [1, 4] {
        for (output, value) in &tampered_levels {
            let mut tampered = native.clone();
            tampered[index]["outputs"][*output] = value.clone();
            reject("native", jsonl(&tampered).as_bytes(), "worker level");
        }
        let mut missing = native.clone();
        missing[index]["outputs"].as_object_mut().unwrap().remove("estimate_peak_absolute");
        reject("native", jsonl(&missing).as_bytes(), "worker level");
    }
    // One native block with all four levels does not excuse the other.
    for [first, second] in [[true, false], [false, true]] {
        let mixed = [block(CHALLENGE, [0.0, 0.0], first), block(GOOGLE, [0.0, 1.0], second)];
        reject("native", jsonl(&mixed.concat()).as_bytes(), "worker level");
    }
    // A 0.9.1 candidate may report the same four levels; then they are checked too.
    let leveled = block(TORCH, [0.0, 1.0], true);
    assert_eq!(compare(&leveled), clean);
    let mut partial = leveled.clone();
    partial[1]["outputs"].as_object_mut().unwrap().remove("estimate_peak_absolute");
    reject("torch", jsonl(&partial).as_bytes(), "worker level");
    let mut tampered = leveled.clone();
    tampered[1]["outputs"]["reference_peak_absolute"] = scored(peak_up);
    reject("torch", jsonl(&tampered).as_bytes(), "worker level");
    // The 0.9.2 and 0.9.3 candidates are accepted when all four levels match bit for bit,
    // and refused if all four or any one is omitted or tampered.
    for candidate_label in [TORCH_092, TORCH_093] {
        let torch_leveled = block(candidate_label, [0.0, 1.0], true);
        let clean_leveled = compare(&torch_leveled);
        assert_eq!(clean_leveled["candidate"], candidate_label);
        assert_eq!(clean_leveled["scored_pairs"], 3);
        assert_eq!(clean_leveled["clipped_pairs"], 2);
        assert_eq!(clean_leveled["scored_channels"], 6);
        assert_eq!(clean_leveled[GOOGLE]["channel_distances"]["different"], 0);
        assert_eq!(clean_leveled[CHALLENGE]["distance"]["max_abs"], 0.5);
        assert_eq!(clean_leveled[CHALLENGE]["channel_rms"]["max_abs"], 0.5f64.sqrt());
        // Planted-mistake negative control: omitting all four levels on 0.9.2/0.9.3 must fail.
        let bare_candidate = block(candidate_label, [0.0, 1.0], false);
        reject("torch", jsonl(&bare_candidate).as_bytes(), "worker level");
        let mut partial_candidate = torch_leveled.clone();
        partial_candidate[1]["outputs"].as_object_mut().unwrap().remove("estimate_peak_absolute");
        reject("torch", jsonl(&partial_candidate).as_bytes(), "worker level");
        for (output, value) in &tampered_levels {
            let mut tampered_candidate = torch_leveled.clone();
            tampered_candidate[1]["outputs"][*output] = value.clone();
            reject("torch", jsonl(&tampered_candidate).as_bytes(), "worker level");
        }
        // Mixing distinct releases in the same Torch file must fail.
        let mut mixed_to_091 = torch_leveled.clone();
        mixed_to_091[1]["metric_name"] = json!(TORCH);
        reject("torch", jsonl(&mixed_to_091).as_bytes(), "worker key, order or profile");
        let mut mixed_from_091 = leveled.clone();
        mixed_from_091[1]["metric_name"] = json!(candidate_label);
        reject("torch", jsonl(&mixed_from_091).as_bytes(), "worker key, order or profile");
    }
    let mut mixed_093_092 = block(TORCH_093, [0.0, 1.0], true);
    mixed_093_092[1]["metric_name"] = json!(TORCH_092);
    reject("torch", jsonl(&mixed_093_092).as_bytes(), "worker key, order or profile");
    // A native worker that omits every level is the pre-#7795 format: refused.
    let bare = [block(CHALLENGE, [0.0, 0.0], false), block(GOOGLE, [0.0, 1.0], false)].concat();
    reject("native", jsonl(&bare).as_bytes(), "worker level");
    // A consistent file from another release or Google pin, so a label taken
    // from the worker's own first row cannot pass.
    for label in [
        OLD_RELEASE,
        UNPINNED_094,
        UNPINNED_095,
        UNPINNED_096,
        UNPINNED_097,
        SKIPPED_098,
        UNPINNED_099,
        UNPINNED_0910,
        RC_RELEASE,
        OTHER_PIN,
    ] {
        let other = block(label, [0.0, 1.0], true);
        reject("torch", jsonl(&other).as_bytes(), "worker key, order or profile");
    }

    // Pin each mutation so identity checks cannot mask the intended rejection.
    let repeated = manifest.replacen(r#""role":null"#, r#""role":null,"role":null"#, 1);
    stage(&repeated);
    blocked(&repeated, "invalid manifest JSONL");
    let mut duplicate = pairs.clone();
    duplicate[1]["pair_key"] = pairs[0]["pair_key"].clone();
    let repeated = jsonl(&duplicate);
    stage(&repeated);
    blocked(&repeated, "invalid or duplicate staged pair");

    let reject_wave = |bytes: &[u8], reason: &str| {
        fs::write(root.join("changed.wav"), bytes).unwrap();
        let mut changed = pairs.clone();
        changed[0] = pair("private/key", "a.wav", "changed.wav");
        let frozen = jsonl(&changed);
        stage(&frozen);
        blocked(&frozen, reason);
    };
    // Each header field, including the high byte of the 16-bit ones.
    for offset in [0, 4, 8, 16, 20, 21, 22, 23, 24, 28, 32, 34, 36, 37, 38, 42, 46, 50, 54] {
        let mut malformed = STEREO.to_vec();
        malformed[offset] ^= 1;
        reject_wave(&malformed, "unsupported staged WAV");
    }
    // Half a stereo frame more data than the frame count covers.
    let mut ragged = STEREO.to_vec();
    ragged.extend([0; 4]);
    ragged[4..8].copy_from_slice(&62_u32.to_le_bytes());
    ragged[54..58].copy_from_slice(&12_u32.to_le_bytes());
    reject_wave(&ragged, "unsupported staged WAV");
    for value in [f32::NAN, f32::INFINITY] {
        reject_wave(&wave(value), "unsupported staged WAV");
    }
    for (frames, reason) in [(0u32, "unsupported staged WAV"), (2, "staged shape mismatch")] {
        let mut changed = STEREO[..58].to_vec();
        changed[4..8].copy_from_slice(&(50 + 8 * frames).to_le_bytes());
        changed[46..50].copy_from_slice(&frames.to_le_bytes());
        changed[54..58].copy_from_slice(&(8 * frames).to_le_bytes());
        changed.resize(58 + 8 * frames as usize, 0);
        reject_wave(&changed, reason);
    }

    // A call holding only out-of-range pairs is still scored, every pair clipped.
    let outside_only = jsonl(&pairs[1..]);
    stage(&outside_only);
    fs::write(root.join("native"), jsonl(&[&native[1..3], &native[4..]].concat())).unwrap();
    fs::write(root.join("torch"), jsonl(&torch[1..])).unwrap();
    let out = command(&outside_only).output().unwrap();
    assert!(out.status.success(), "{:?}", out.stderr);
    let clipped: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!((clipped["scored_pairs"].clone(), clipped["clipped_pairs"].clone()), (json!(2), json!(2)));
    stage(&manifest);
    fs::write(root.join("native"), jsonl(&native)).unwrap();
    assert_eq!(compare(&torch), clean);
}
