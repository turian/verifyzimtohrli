use super::*;
#[path = "../../tests/support/mod.rs"]
mod support;
use support::Scratch;

const OLD: &str = "challenge_era";
const NEW: &str = "google_latest";

fn sample() -> (Vec<Value>, Value, Value) {
    let inputs:Vec<_>=[("short",0,3948),("long",0,4512),("long",1,4512)].into_iter().map(|(name,channel,n)|
        json!({"id":name,"channel":channel,"samples":n,"reference_sha256":"a".repeat(64),"estimate_sha256":"b".repeat(64)})).collect();
    let header =
        json!({"profiles":{"challenge_era":{"exit_status":0},"google_latest":{"exit_status":0}}});
    let mut first = header.clone();
    for p in PROFILES {
        let mut rows = inputs.clone();
        for row in &mut rows {
            row["distance"] = json!(0.5);
        }
        if p == OLD {
            rows[0] = inputs[0].clone();
            rows[0]["unsupported"] = json!("cannot ensure eight frames");
        }
        first["profiles"][p]["rows"] = json!(rows);
    }
    (inputs, header, first)
}

use BaselineApplicability::{Applicable, Unsupported};

#[test]
fn missing_audio_is_distinct_from_silence() {
    let observed = json!({"shapes":{"0":[0,128],"1":[1,128],"564":[1,128],"565":[2,128]},
        "distances":{"0,0":1.0,"0,1":1.0,"1,0":1.0,"1,1":0.0}});
    check_clip_boundaries(&observed).unwrap();
    for (key, bad) in [
        ("/shapes/0", json!([1, 128])),
        ("/distances/0,0", json!(0.0)),
        ("/distances/1,1", json!(-0.0)),
    ] {
        let mut changed = observed.clone();
        *changed.pointer_mut(key).unwrap() = bad;
        assert!(
            check_clip_boundaries(&changed)
                .unwrap_err()
                .to_string()
                .contains("empty-clip")
        );
    }
}

#[test]
fn repeat_change_and_restore() {
    let (inputs, header, first) = sample();
    let check = |second: &Value| compare(&first, second, &header, &inputs).unwrap();
    let good = check(&first);
    assert!(good["first_difference"].is_null());
    assert_eq!(good["profiles"][OLD]["unsupported"], 1);
    assert_eq!(good["profiles"][NEW]["scored"], 3);
    let mut second = first.clone();
    second["profiles"][NEW]["rows"][1]["distance"] = json!(0.5 + 2f64.powi(-24));
    second["profiles"][NEW]["rows"][2]["distance"] = json!(0.5 + 2f64.powi(-23));
    let changed = check(&second);
    assert_eq!(
        changed["first_difference"],
        json!(["google_latest long channel 0", "3f000000", "3f000001"])
    );
    let stats = &changed["profiles"][NEW];
    assert_eq!(stats["changed"], 2);
    assert_eq!(stats["max_abs"], 2f64.powi(-23));
    assert_eq!(stats["max_ulp"], 2);
    assert_eq!(stats["max_abs_at"], "google_latest long channel 1");
    assert_eq!(stats["max_ulp_at"], stats["max_abs_at"]);
    for i in [1usize, 2] {
        second["profiles"][NEW]["rows"][i]["distance"] = json!(0.5);
    }
    assert_eq!(check(&second), good);
}

#[test]
fn private_channel_replay_after_unsupported_and_signed_zero() {
    let (inputs, header, mut first) = sample();
    first["profiles"][OLD]["rows"][2]["distance"] = json!(0.0);
    let check = |second: &Value| compare(&first, second, &header, &inputs).unwrap();
    let good = check(&first);
    let mut second = first.clone();
    second["profiles"][OLD]["rows"][1]["distance"] = json!(0.5 + 2f64.powi(-24));
    second["profiles"][OLD]["rows"][2]["distance"] = json!(-0.0);
    let mut changed = check(&second);
    changed["result"] = json!("FAIL");
    changed["cross_run"] = json!({"status":"SKIPPED"});
    let dir = Scratch::new();
    let path = dir.0.join("repeat.json");
    let mut log = Vec::new();
    assert_eq!(write_result(&dir.0, &changed, &mut log).unwrap(), 1);
    assert_eq!(path.metadata().unwrap().mode() & 0o077, 0);
    assert!(write_result(&dir.0, &changed, &mut log).is_err());
    let (saved, digest) = load_hashed(&path).unwrap();
    assert_eq!(
        String::from_utf8(log).unwrap(),
        format!(
            "repeat.json SHA-256 {digest}\n\
        challenge_era 2 scored, 1 unsupported, 2 different\n\
        google_latest 3 scored, 0 unsupported, 0 different\n\
        First changed channel challenge_era long channel 0\n\
        Native baseline comparison SKIPPED\n"
        )
    );
    let scores = &saved["channel_scores"];
    assert_eq!(scores[NEW]["changes"], json!([]));
    assert_eq!(
        scores[OLD]["changes"],
        json!([
            {"row":1,"second_word":"3f000001","abs":2f64.powi(-24),"ulp":1},
            {"row":2,"second_word":"80000000","abs":0.0,"ulp":0}
        ])
    );
    let mut replay = scores[OLD]["first"].clone();
    assert_eq!(
        replay[3][0],
        json!(["short", 0, "unsupported", "cannot ensure eight frames"])
    );
    for delta in scores[OLD]["changes"].as_array().unwrap() {
        replay[3][delta["row"].as_u64().unwrap() as usize][3] = delta["second_word"].clone();
    }
    let from_second = compare(&second, &second, &header, &inputs).unwrap();
    assert_eq!(
        sha(replay.to_string().as_bytes()),
        super::scores(&from_second)[OLD].as_str().unwrap()
    );
    second = first.clone();
    assert_eq!(check(&second), good);
}

#[test]
fn common_corruption() {
    let (inputs, header, first) = sample();
    let reject = |bad: &Value| assert!(compare(bad, bad, &header, &inputs).is_err());
    for (path, value) in [
        ("/exit_status", json!(false)),
        ("/exit_status", json!(1)),
        ("/rows/0/distance", json!(0.0)),
        ("/rows/0/unsupported", json!("unknown")),
        ("/rows/1/channel", json!(true)),
        ("/rows/1/estimate_sha256", json!("c".repeat(64))),
        ("/rows/1/unsupported", json!(UNSUPPORTED)),
        ("/rows/1/distance", json!(0.1)),
        ("/rows/1/distance", json!(0)),
        ("/rows/1/distance", Value::Null),
    ] {
        let mut bad = first.clone();
        let p = &mut bad["profiles"][OLD];
        if path == "/rows/0/distance" {
            p["rows"][0]["distance"] = value;
        } else if path == "/rows/1/unsupported" {
            p["rows"][1]["unsupported"] = value;
        } else {
            *p.pointer_mut(path).unwrap() = value;
        }
        reject(&bad);
    }
    let mut bad = first.clone();
    bad["profiles"][OLD]["rows"].as_array_mut().unwrap().pop();
    reject(&bad);
    bad = first.clone();
    bad["profiles"][OLD]["rows"]
        .as_array_mut()
        .unwrap()
        .reverse();
    reject(&bad);
    bad = first.clone();
    take(&mut bad["profiles"][OLD]["rows"][1], "distance").unwrap();
    reject(&bad);
    assert!(verifyzimtohrli::json::parse_unique_str("1e999").is_err());
    assert!(verifyzimtohrli::json::parse_unique_str(r#"[{"score":0,"sc\u006fre":1}]"#).is_err());
}

#[test]
fn same_exported_bytes_require_the_frozen_layout() {
    let case = &inventory(INVENTORY).unwrap()[0];
    assert_eq!(case["id"], "first-1");
    let mut fixture =
        json!({"recipe":"synthetic-v1/first-1","sample_rate":48000,"units":"normalized"});
    for (role, w) in [("reference", "3f400000"), ("estimate", "00000000")] {
        fixture[role] = json!({"dtype":"f32","shape":[1,1],"valid":[1,1],"axes":["channel","sample"],
            "origin":[0,0],"sha256":case[format!("{role}_sha256")],"words":[w]});
    }
    let original = input_channels(case, fixture.clone()).unwrap();
    for (path, value, reason) in [
        ("/sample_rate", json!(44100), "input metadata"),
        ("/units", json!("pcm"), "input metadata"),
        ("/recipe", json!("other"), "input metadata"),
        ("/reference/axes", json!(["sample", "channel"]), "layout"),
        ("/reference/origin", json!([0, 1]), "layout"),
        ("/reference/valid", json!([1, 0]), "layout"),
        ("/reference/shape", json!([true, 1]), "layout"),
        ("/reference/dtype", json!("u32"), "layout"),
        ("/reference/words", json!(["3F400000"]), "words"),
        ("/reference/words", json!(["3f400001"]), "bytes"),
    ] {
        let mut changed = fixture.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert!(
            input_channels(case, changed)
                .unwrap_err()
                .to_string()
                .contains(reason),
            "{path}"
        );
    }
    assert_eq!(input_channels(case, fixture).unwrap(), original);
}

#[test]
fn inventory_and_coverage_pins() {
    let cases = inventory(INVENTORY).unwrap();
    let dir = Scratch::new();
    let other = dir.0.join("changed.json");
    let mut raw = fs::read(INVENTORY).unwrap();
    raw.push(b'\n');
    fs::write(&other, raw).unwrap();
    assert_eq!(load_hashed(&other).unwrap().0, json!(cases));
    assert!(
        inventory(&other)
            .unwrap_err()
            .to_string()
            .contains("inventory SHA-256")
    );
    let mut profiles = json!({"google_latest":{"scored":154,"unsupported":0},"challenge_era":{"scored":88,"unsupported":66}});
    check_coverage(&profiles).unwrap();
    profiles[OLD] = json!({"scored":89,"unsupported":65});
    assert!(
        check_coverage(&profiles)
            .unwrap_err()
            .to_string()
            .contains("counts")
    );
}

#[test]
fn common_score_change_survives_repeat_but_changes_fingerprint() {
    let expected = json!({"challenge_era":"957cd9eda7233d581a54034175ab31660fdd5379d4cd05e60d9a7bbbe37f09e4",
        "google_latest":"da446c6ba624c7b5f841a65ad47bc4a04f88bb08e921b4adb1de8a2f116d22bc"});
    let (inputs, header, mut first) = sample();
    let check = |report: &Value| {
        let compared = compare(report, report, &header, &inputs).unwrap();
        assert!(compared["first_difference"].is_null());
        cross_run_with_applicability(&scores(&compared), Applicable, &expected).unwrap()
    };
    let good = check(&first);
    assert_eq!(good["status"], "MATCH");
    let baseline = compare(&first, &first, &header, &inputs).unwrap();
    assert_eq!(scores(&baseline), expected);
    for profile in PROFILES {
        let mut payload = baseline["channel_scores"][profile]["first"].clone();
        assert_eq!(expected[profile], sha(payload.to_string().as_bytes()));
        payload[3].as_array_mut().unwrap().reverse();
        assert_ne!(expected[profile], sha(payload.to_string().as_bytes()));
        first["profiles"][profile]["rows"][1]["distance"] = json!(0.5 + 2f64.powi(-24));
        assert_eq!(
            check(&first),
            json!({"status":"MISMATCH","changed_profiles":[profile]})
        );
        first["profiles"][profile]["rows"][1]["distance"] = json!(0.5);
        assert_eq!(check(&first), good);
    }
}

#[test]
fn historical_scope_and_unsupported_configuration() {
    let runner = json!({"GITHUB_ACTIONS":"true","RUNNER_OS":"Linux","RUNNER_ARCH":"X64"});
    let path = Path::new(HERE).join("pins.json");
    let (pins, digest) = load_hashed(&path).unwrap();
    let scope = |env: &Value, hash: &str| baseline_scope("Linux-test", env, hash);
    assert!(scope(&runner, &digest));
    let mut other = runner.clone();
    other["RUNNER_ARCH"] = json!("ARM64");
    assert!(!scope(&other, &digest));
    assert!(!scope(&json!({}), &digest));
    assert!(!baseline_scope("Other", &runner, &digest));
    let dir = Scratch::new();
    let changed = dir.0.join("pins.json");
    let mut bytes = fs::read(path).unwrap();
    bytes.push(b'\n');
    fs::write(&changed, bytes).unwrap();
    let (parsed, changed_hash) = load_hashed(changed).unwrap();
    assert_eq!(parsed, pins);
    assert!(!scope(&runner, &changed_hash));
    assert!(scope(&runner, &digest));
    let mut scores = baseline_scores();
    let check = |s: &Value, scope| {
        cross_run_with_applicability(s, scope, &baseline_scores()).unwrap()["status"].clone()
    };
    assert_eq!(check(&scores, Applicable), "MATCH");
    assert_eq!(check(&scores, Unsupported), "UNSUPPORTED");
    scores[NEW] = json!("0".repeat(64));
    assert_eq!(check(&scores, Unsupported), "UNSUPPORTED");
    assert_eq!(check(&scores, Applicable), "MISMATCH");
    take(&mut scores, OLD).unwrap();
    assert!(cross_run_with_applicability(&scores, Applicable, &baseline_scores()).is_err());
}

#[test]
fn signed_zero() {
    let (inputs, header, mut first) = sample();
    first["profiles"][NEW]["rows"][0]["distance"] = json!(0.0);
    let mut second = first.clone();
    second["profiles"][NEW]["rows"][0]["distance"] = json!(-0.0);
    let changed = compare(&first, &second, &header, &inputs).unwrap();
    assert_eq!(
        changed["first_difference"],
        json!(["google_latest short channel 0", "00000000", "80000000"])
    );
    let stats = &changed["profiles"][NEW];
    for key in ["max_abs", "max_ulp"] {
        assert!(stats[key].is_u64() && stats[key] == 0);
        assert!(stats.get(format!("{key}_at")).is_none());
    }
}

#[test]
fn non_hosted_linux_x64_repeatability_is_separate_from_hosted_baseline() {
    use std::ffi::OsString;

    let path = Path::new(HERE).join("pins.json");
    let (_, digest) = load_hashed(&path).unwrap();
    let hosted = json!({"GITHUB_ACTIONS":"true","RUNNER_OS":"Linux","RUNNER_ARCH":"X64"});
    let devbox = json!({"GITHUB_ACTIONS":null,"RUNNER_OS":null,"RUNNER_ARCH":null});

    // Hosted Linux X64 always enforces historical baseline in both modes.
    for mode in [
        BaselineMode::RequireHostedBaseline,
        BaselineMode::AllowNonHostedLinuxX64,
    ] {
        assert_eq!(
            classify_baseline_applicability("Linux-6.8.0", &hosted, &digest, "linux", "x86_64", mode),
            BaselineApplicability::Applicable
        );
    }

    // Ordinary Linux x86_64 devbox: UNSUPPORTED under RequireHostedBaseline, NOT_APPLICABLE under AllowNonHostedLinuxX64.
    assert_eq!(
        classify_baseline_applicability(
            "Linux-6.8.0",
            &devbox,
            &digest,
            "linux",
            "x86_64",
            BaselineMode::RequireHostedBaseline,
        ),
        BaselineApplicability::Unsupported
    );
    assert_eq!(
        classify_baseline_applicability(
            "Linux-6.8.0",
            &devbox,
            &digest,
            "linux",
            "x86_64",
            BaselineMode::AllowNonHostedLinuxX64,
        ),
        BaselineApplicability::NotApplicableNonHosted
    );

    // Planted negative controls: host mismatch, OS mismatch, pins mismatch, or non-X64 GitHub runner stay UNSUPPORTED.
    let hosted_arm = json!({"GITHUB_ACTIONS":"true","RUNNER_OS":"Linux","RUNNER_ARCH":"ARM64"});
    let zero_digest = "0".repeat(64);
    for (os, env, pins, host_os, host_arch) in [
        ("Linux-6.8.0", &devbox, digest.as_str(), "macos", "x86_64"),
        ("Linux-6.8.0", &devbox, digest.as_str(), "linux", "aarch64"),
        ("Darwin-24.0", &devbox, digest.as_str(), "linux", "x86_64"),
        ("Linux-6.8.0", &devbox, zero_digest.as_str(), "linux", "x86_64"),
        ("Linux-6.8.0", &hosted_arm, digest.as_str(), "linux", "x86_64"),
    ] {
        assert_eq!(
            classify_baseline_applicability(
                os,
                env,
                pins,
                host_os,
                host_arch,
                BaselineMode::AllowNonHostedLinuxX64,
            ),
            BaselineApplicability::Unsupported,
            "expected UNSUPPORTED for os={os} host={host_os}/{host_arch}"
        );
    }

    // Build a full-coverage synthetic comparison payload (88/66 challenge_era, 154/0 google_latest).
    let make_full_result = |first_diff: Value| {
        json!({
            "schema": "native-repeat-v1",
            "profiles": {
                "challenge_era": {"scored": 88, "unsupported": 66, "changed": if first_diff.is_null() { 0 } else { 1 }, "max_abs": 0, "max_ulp": 0},
                "google_latest": {"scored": 154, "unsupported": 0, "changed": 0, "max_abs": 0, "max_ulp": 0},
            },
            "first_difference": first_diff,
            "channel_scores": {
                "challenge_era": {"first": [SCORE_VERSION, INVENTORY_SHA256, "challenge_era", []], "changes": []},
                "google_latest": {"first": [SCORE_VERSION, INVENTORY_SHA256, "google_latest", []], "changes": []},
            },
        })
    };

    let r1 = "a".repeat(64);
    let r2 = "b".repeat(64);

    // 1. Clean devbox fresh-process match -> PASS (exit 0) with NOT_APPLICABLE hosted baseline.
    let devbox_pass = finish_with_applicability(
        make_full_result(Value::Null),
        [r1.as_str(), r2.as_str()],
        &digest,
        BaselineApplicability::NotApplicableNonHosted,
    )
    .unwrap();
    assert_eq!(devbox_pass["repeatability"], "PASS");
    assert_eq!(devbox_pass["baseline_applicability"], "NOT_APPLICABLE");
    assert_eq!(devbox_pass["cross_run"]["status"], "NOT_APPLICABLE");
    assert_eq!(devbox_pass["result"], "PASS");
    let dir = Scratch::new();
    let mut log = Vec::new();
    assert_eq!(write_result(&dir.0, &devbox_pass, &mut log).unwrap(), 0);
    let log_text = String::from_utf8(log).unwrap();
    assert!(
        log_text.contains("Native baseline comparison NOT_APPLICABLE\n"),
        "{log_text}"
    );

    // 2. Planted negative control: fresh processes differ on devbox -> FAIL (exit 1).
    let devbox_fail = finish_with_applicability(
        make_full_result(json!(["challenge_era long channel 0", "3f000000", "3f000001"])),
        [r1.as_str(), r2.as_str()],
        &digest,
        BaselineApplicability::NotApplicableNonHosted,
    )
    .unwrap();
    assert_eq!(devbox_fail["repeatability"], "FAIL");
    assert_eq!(devbox_fail["baseline_applicability"], "NOT_APPLICABLE");
    assert_eq!(devbox_fail["cross_run"]["status"], "SKIPPED");
    assert_eq!(devbox_fail["result"], "FAIL");
    let dir2 = Scratch::new();
    let mut log2 = Vec::new();
    assert_eq!(write_result(&dir2.0, &devbox_fail, &mut log2).unwrap(), 1);

    // 3. Default RequireHostedBaseline on unsupported host stays UNSUPPORTED (exit 2).
    let unsupported = finish_with_applicability(
        make_full_result(Value::Null),
        [r1.as_str(), r2.as_str()],
        &digest,
        BaselineApplicability::Unsupported,
    )
    .unwrap();
    assert_eq!(unsupported["repeatability"], "PASS");
    assert_eq!(unsupported["baseline_applicability"], "UNSUPPORTED");
    assert_eq!(unsupported["cross_run"]["status"], "UNSUPPORTED");
    assert_eq!(unsupported["result"], "UNSUPPORTED");
    let dir3 = Scratch::new();
    let mut log3 = Vec::new();
    assert_eq!(write_result(&dir3.0, &unsupported, &mut log3).unwrap(), 2);

    // 4. Hosted runner (Applicable) with mismatched scores still fails with BLOCKED (exit 2).
    let hosted_mismatch = finish_with_applicability(
        make_full_result(Value::Null),
        [r1.as_str(), r2.as_str()],
        &digest,
        BaselineApplicability::Applicable,
    )
    .unwrap();
    assert_eq!(hosted_mismatch["repeatability"], "PASS");
    assert_eq!(hosted_mismatch["baseline_applicability"], "APPLICABLE");
    assert_eq!(hosted_mismatch["cross_run"]["status"], "MISMATCH");
    assert_eq!(hosted_mismatch["result"], "BLOCKED");
    let dir4 = Scratch::new();
    let mut log4 = Vec::new();
    assert_eq!(write_result(&dir4.0, &hosted_mismatch, &mut log4).unwrap(), 2);

    // 5. CLI flag parsing.
    let args_default = [OsString::from("/stage"), OsString::from("/inputs")];
    assert_eq!(
        parse_args(&args_default).unwrap(),
        (
            BaselineMode::RequireHostedBaseline,
            Path::new("/stage"),
            Path::new("/inputs"),
        )
    );
    let args_devbox = [
        OsString::from("--allow-non-hosted-baseline"),
        OsString::from("/stage"),
        OsString::from("/inputs"),
    ];
    assert_eq!(
        parse_args(&args_devbox).unwrap(),
        (
            BaselineMode::AllowNonHostedLinuxX64,
            Path::new("/stage"),
            Path::new("/inputs"),
        )
    );
    assert!(parse_args(&[OsString::from("--unknown"), OsString::from("/a"), OsString::from("/b")]).is_err());
    assert!(parse_args(&[OsString::from("--allow-non-hosted-baseline"), OsString::from("/a")]).is_err());
}
