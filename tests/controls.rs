mod support;

#[allow(dead_code)]
#[path = "../adapters/reference/repeat.rs"]
mod native_repeat;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;
use verifyzimtohrli::hex::to_hex;

fn dummy_receipts(path: &std::path::Path) -> (Value, Value) {
    use native_repeat as adapter;
    let (mut native, digest) = adapter::load_hashed(path).unwrap();
    let mut inputs = native["profiles"]["google_latest"]["rows"]
        .as_array()
        .unwrap()
        .clone();
    let mut challenge = Vec::new();
    for row in &mut inputs {
        let distance = row.as_object_mut().unwrap().remove("distance").unwrap();
        let mut observed = row.clone();
        if row["samples"].as_u64().unwrap() <= 3948 {
            observed["unsupported"] = json!(adapter::UNSUPPORTED);
        } else {
            observed["distance"] = distance;
        }
        challenge.push(observed);
    }
    native["profiles"]["challenge_era"] = json!({"exit_status":0,"rows":challenge});
    let mut header = native.clone();
    header["profiles"] =
        json!({"google_latest":{"exit_status":0},"challenge_era":{"exit_status":0}});
    let comparison = adapter::compare(&native, &native, &header, &inputs).unwrap();
    let mut report = adapter::finish_with_applicability(
        comparison,
        [&digest, &digest],
        adapter::BASELINE_PINS,
        adapter::BaselineApplicability::Applicable,
    )
    .unwrap();
    assert_eq!(report["result"], "BLOCKED");
    let candidate = report["profiles"]["google_latest"]["score_sha256"].clone();
    // Known answers for the inventory in channel order with all scored words zero.
    assert_eq!(
        candidate,
        "304d5f98bd7d34bf9a847cd1ce923eb188a168d654f58ac7534bae14f4758763"
    );
    assert_eq!(
        report["profiles"]["challenge_era"]["score_sha256"],
        "03b1a1070a859382bac8afc03071ad5494bcb90af7c01d6531df853f76e2b896"
    );
    // Forge just the success claims. The CLI must still reject the dummy words.
    for (profile, hash) in adapter::baseline_scores().as_object().unwrap() {
        report["profiles"][profile]["score_sha256"] = hash.clone();
    }
    report["result"] = json!("PASS");
    report["cross_run"] = json!({"status":"MATCH","changed_profiles":[]});

    let inventory = adapter::inventory("fixtures/synthetic/v1.json").unwrap();
    let mut groups: Vec<(Value, Vec<usize>)> = Vec::new();
    for (index, case) in inventory.iter().enumerate() {
        let shape = &case["shape"];
        if let Some((_, indices)) = groups.iter_mut().find(|(s, _)| s == shape) {
            indices.push(index);
        } else {
            groups.push((shape.clone(), vec![index]));
        }
    }
    let calls: Vec<_> = groups
        .into_iter()
        .map(|(shape, mut indices)| {
            indices.rotate_left(1);
            json!({"shape":[indices.len(),shape[0],shape[1]],"indices":indices})
        })
        .collect();
    (
        report,
        json!({"schema":"torch-cpu-batch-order-v1","inventory_sha256":adapter::INVENTORY_SHA256,
        "candidate_score_sha256":candidate,"calls":calls}),
    )
}

#[test]
fn identical_native_replays_still_require_valid_distances() {
    let inputs = [json!({"id":"long","channel":0,"samples":4512})];
    let header = json!({"profiles":{"challenge_era":{},"google_latest":{}}});
    let mut report = header.clone();
    for (profile, distance) in [
        ("challenge_era", 2f64.powi(-25)),
        ("google_latest", 2f64.powi(-24)),
    ] {
        let mut row = inputs[0].clone();
        row["distance"] = json!(distance);
        report["profiles"][profile]["rows"] = json!([row]);
    }
    let check = |r: &Value| native_repeat::compare(r, r, &header, &inputs);
    check(&report).unwrap();
    for bad in [-0.25, f64::from(1.0_f32.next_up()), 2f64.powi(-25)] {
        report["profiles"]["google_latest"]["rows"][0]["distance"] = json!(bad);
        assert!(check(&report).is_err());
    }
}

#[test]
fn cli_requires_bound_repeat_and_frozen_inputs_before_reporting_scores() {
    let scratch = Scratch::new();
    let inventory = include_bytes!("../fixtures/synthetic/v1.json");
    let pins = include_bytes!("../adapters/reference/pins.json");
    let google = "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be";
    let sha = |b: &[u8]| to_hex(Sha256::digest(b));
    let mut rows = Vec::new();
    let cases = native_repeat::inventory("fixtures/synthetic/v1.json").unwrap();
    let pairs = verifyzimtohrli::synthetic::generate().unwrap();
    assert_eq!(cases.len(), pairs.len());
    for (case, pair) in cases.iter().zip(pairs) {
        let fixture = &pair.fixture;
        let n = fixture.reference.shape[1];
        let samples = |a: &verifyzimtohrli::schema::Array| {
            a.values()
                .unwrap()
                .into_iter()
                .flat_map(|v| (v as f32).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let x = samples(&fixture.reference);
        let y = samples(&fixture.estimate);
        let exported = native_repeat::input_channels(case, json!(fixture)).unwrap();
        assert_eq!(exported.len(), fixture.reference.shape[0]);
        for (i, (a, b)) in x.chunks(4 * n).zip(y.chunks(4 * n)).enumerate() {
            let mut row = json!({
                "id":pair.id, "channel":i, "samples":n,
                "reference_sha256":sha(a), "estimate_sha256":sha(b),
            });
            assert_eq!(exported[i], row);
            row["distance"] = json!(0.0);
            rows.push(row);
        }
    }
    let native = json!({
        "schema":"native-smoke-v1", "sample_rate":48000, "dtype":"f32le",
        "build":{"inputs":serde_json::from_slice::<Value>(pins).unwrap(), "google_dispatch":"Highway static SSE2"},
        "profiles":{"google_latest":{"rows":rows,"exit_status":0}},
    });
    let native = serde_json::to_vec(&native).unwrap();
    let root = &scratch.0;
    fs::write(root.join("native"), &native).unwrap();
    // Exercise the native adapter's actual profile encoding, including integer
    // zero maxima and absent coordinates. The dummy scores must still fail.
    let (repeat, order) = dummy_receipts(&root.join("native"));
    let cpu = json!({
        "schema":"torch-cpu-controls-v1","inventory_sha256":sha(inventory),
        "sample_rate":48000,"dtype":"f32le","pairs":129,"channels":154,"benchmark_pairs":0,
        "environment":{"machine":"x86_64","threads":1,"python":"3.13.18","torch":"2.14.1+cpu",
            "cpu_dispatch":"AVX2", "module_sha256":{
                "__init__.py":"d61f10470ea3f1494bb8a7339da38991ad4f5788dc85eb36231e48c564419a0f",
                "_alignment.py":"a45fc629f64c9d65771a23aeb6a913cd3f0bb23f994d6c4e345659661cd564ba",
                "_api.py":"dbea482b825f2c22c04764e63a30ef014e1747c3b82f40614aa729601808f3b4",
                "_cuda_fused.py":"a84aa52cc3a287a081fb689a70ee4811b049bdeabff1406b0a07fb58901a0680",
                "_filterbank.py":"63a5a1ebaec9daf01d58330433402da7f3f493066d768e6adf1eae19d3aea7e5",
                "_inputs.py":"8e8423eed78624a911050bcaae1f7adc2e77a408980b2a6a819661bf8fdea9b5",
                "_nsim.py":"bb4124e05221a0398df8bdf316a16a0beed4d2ef95c9576233291529f59790f2",
                "_perceptual.py":"e8a54fa61a7db0606300f02c258ae0aea8a9a7f0692b52592eea08055596c6ea",
                "_resonator.py":"9d66ab6aa9410a9da01e08b67a927ba49d8b180265a37af23b66de02f7a5ba7b",
                "functional.py":"48009d55714216cfa12b67fdade5875d9c0a4242f7379c969e1b3c1909e8226c",
                "metric.py":"24ff8ae6911414ae9563a28bb7a7596e5bbf16d859447fced00a7571e9c72a63"
            }},
        "rows":rows, "comparison":{"target_profile":"google_latest","target_score_sha256":google,
            "candidate_score_sha256":google,"exact_digest_match":true,"channel_differences":[]},
    });
    challenge_batch_order(root, cpu.clone(), &order);
    #[cfg(unix)]
    challenge_replay_distinct_receipts(&native, &repeat, &cpu, &order);
    fs::write(root.join("first"), cpu.to_string()).unwrap();
    let reject_file = |proof: &Value, reason: &str| {
        fs::write(root.join("repeat"), proof.to_string()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .args(["native", "repeat", "first", "candidate"])
            .current_dir(root)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(
            String::from_utf8(out.stderr).unwrap().trim(),
            format!("BLOCKED {reason}")
        );
    };
    let reject = |proof: &Value, candidate: &Value, reason: &str| {
        fs::write(root.join("candidate"), candidate.to_string()).unwrap();
        reject_file(proof, reason);
    };
    #[cfg(unix)]
    {
        fs::hard_link(root.join("first"), root.join("candidate")).unwrap();
        reject_file(&repeat, "expected two candidate receipts");
        fs::remove_file(root.join("candidate")).unwrap();
        fs::write(root.join("candidate"), cpu.to_string()).unwrap();
        for name in ["first", "candidate"] {
            let path = root.join(name);
            let real = root.join("real");
            fs::rename(&path, &real).unwrap();
            std::os::unix::fs::symlink("real", &path).unwrap();
            reject_file(&repeat, "expected regular candidate receipts");
            fs::remove_file(&path).unwrap();
            fs::rename(&real, &path).unwrap();
        }
    }
    // A last-value-wins decoder would recover the pinned map here.
    let duplicate_key = cpu.to_string().replacen(
        r#""metric.py":"#,
        r#""metric.py":"ignored","metric.py":"#,
        1,
    );
    fs::write(root.join("candidate"), duplicate_key).unwrap();
    reject_file(&repeat, "candidate format");
    for pointer in ["/environment", "/rows/153", "/comparison"] {
        let mut extra = cpu.clone();
        extra.pointer_mut(pointer).unwrap()["private_field"] = json!("private/value");
        reject(&repeat, &extra, "candidate format");
    }
    // The same difference must reach the later native digest check on either
    // side of the format mutation. Never relax that check for dummy scores.
    let mut nested = cpu.clone();
    nested["comparison"]["channel_differences"] = json!([{
        "id":"first-1", "channel":0, "native_word":"00000000",
        "candidate_word":"80000000", "absolute_error":0.0
    }]);
    reject(&repeat, &nested, "native score digest");
    let mut extra = nested.clone();
    extra["comparison"]["channel_differences"][0]["private_field"] = json!("private/value");
    reject(&repeat, &extra, "candidate format");
    reject(&repeat, &nested, "native score digest");

    // A line-ending conversion preserves the JSON values but changes the
    // inventory identity. Neither receipt may substitute its new digest.
    let crlf = std::str::from_utf8(inventory)
        .unwrap()
        .replace('\n', "\r\n");
    assert_eq!(
        serde_json::from_str::<Value>(&crlf).unwrap(),
        serde_json::from_slice::<Value>(inventory).unwrap()
    );
    let mut converted = cpu.clone();
    converted["inventory_sha256"] = json!(sha(crlf.as_bytes()));
    let mut stale = repeat.clone();
    stale["inventory_sha256"] = converted["inventory_sha256"].clone();
    reject(&stale, &cpu, "native repeatability receipt");
    reject(&repeat, &converted, "candidate profile or coverage");
    reject(&repeat, &cpu, "native score digest");
    let mut stale = repeat.clone();
    stale["receipt_sha256"][1] = json!("private/path");
    reject(&stale, &cpu, "native repeatability receipt");
    let mut wrong = cpu.clone();
    wrong["environment"]["cpu_dispatch"] = json!("private/path");
    reject(&repeat, &wrong, "candidate profile or coverage");
    wrong["environment"]["cpu_dispatch"] = json!("AVX512");
    reject(&repeat, &wrong, "candidate dispatch changed");
    wrong = cpu.clone();
    wrong["environment"]["module_sha256"]["metric.py"] = json!("0".repeat(64));
    reject(&repeat, &wrong, "installed module hashes");
    let modules = &cpu["environment"]["module_sha256"];
    wrong["environment"]["module_sha256"]["metric.py"] = modules["_nsim.py"].clone();
    wrong["environment"]["module_sha256"]["_nsim.py"] = modules["metric.py"].clone();
    reject(&repeat, &wrong, "installed module hashes");
    wrong = cpu.clone();
    wrong["rows"][0]["id"] = json!("private/path");
    reject(&repeat, &wrong, "control identity, order or samples");
    wrong = cpu.clone();
    wrong["rows"].as_array_mut().unwrap().pop();
    reject(&repeat, &wrong, "control coverage");
    let mut duplicate = cpu.clone();
    duplicate["rows"][153] = cpu["rows"][152].clone();
    reject(&repeat, &duplicate, "control identity, order or samples");
    let mut reversed = cpu.clone();
    reversed["rows"].as_array_mut().unwrap().swap(152, 153);
    reject(&repeat, &reversed, "control identity, order or samples");
    let mut changed = cpu.clone();
    changed["rows"][153]["estimate_sha256"] = json!("private/path");
    reject(&repeat, &changed, "control identity, order or samples");
    // A plausible-looking success receipt cannot promote all-zero dummy scores.
    reject(&repeat, &cpu, "native score digest");

    // Control: MISMATCH written once is read and rejected.
    let mut mismatch = repeat.clone();
    mismatch["cross_run"]["status"] = json!("MISMATCH");
    reject_file(&mismatch, "native repeatability receipt");
    // Repeated keys inside dynamically typed receipt objects must be rejected
    // as format errors rather than resolving to the last copy.
    for (old, new) in [
        (r#""cross_run":{"#, r#""cross_run":{"status":"MISMATCH","#),
        (r#""scored":154"#, r#""scored":0,"scored":154"#),
    ] {
        let ambiguous = repeat.to_string().replacen(old, new, 1);
        assert_ne!(ambiguous, repeat.to_string());
        fs::write(root.join("repeat"), ambiguous).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .args(["native", "repeat", "first", "candidate"])
            .current_dir(root)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(
            String::from_utf8(out.stderr).unwrap().trim(),
            "BLOCKED repeatability format"
        );
    }
    let native_text = std::str::from_utf8(&native).unwrap();
    let ambiguous_native = native_text.replacen(
        r#""cxxflags":"#,
        r#""cxxflags":"wrong","cxxflags":"#,
        1,
    );
    assert_ne!(ambiguous_native, native_text);
    fs::write(root.join("native"), ambiguous_native).unwrap();
    reject_file(&repeat, "native format");
    fs::write(root.join("native"), &native).unwrap();
    reject_file(&repeat, "native score digest");
}

#[test]
fn check_replay_rejects_repeated_keys_in_match_and_session() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let sha = |b: &[u8]| to_hex(Sha256::digest(b));
    let verifier = "1".repeat(40);
    let wheel = "2".repeat(64);
    let archive = json!({
        "schema": "candidate-identity-v1",
        "identity": "MATCH",
        "qualification": "UNMEASURED",
        "source_modules_checked": 11,
        "commit": "3".repeat(40),
        "manifest_sha256": "4".repeat(64),
        "uv_lock_sha256": "5".repeat(64),
        "wheel_sha256": wheel,
        "sdist_sha256": "6".repeat(64),
    });
    let session = json!({
        "schema": "installed-wheel-replay-v1",
        "qualification": "UNMEASURED",
        "verifier": verifier,
        "run_id": "123",
        "attempt": "1",
        "runner_os": "Linux",
        "device": "cpu",
        "module": "torchzimtohrli/__init__.py",
        "origin": "verified-local-wheel",
        "inventory_sha256": "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee",
        "benchmark_pairs": 0,
        "archive": archive,
    });
    let archive_text = archive.to_string();
    let session_text = session.to_string();
    let pin = sha(session_text.as_bytes());
    let blocked = |digest: &str, reason: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .arg("check-replay")
            .arg(root)
            .args([verifier.as_str(), wheel.as_str(), digest])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, format!("BLOCKED {reason}\n").as_bytes());
    };

    // Baseline: both receipts parse and pass identity/context checks before reading the
    // candidate receipts, which this fixture omits.
    fs::write(root.join("match.json"), &archive_text).unwrap();
    fs::write(root.join("candidate-wheel-replay.json"), &session_text).unwrap();
    blocked(&pin, "expected regular candidate receipts");

    // Control: MISMATCH written once in match.json fails wheel identity.
    let mismatch = archive_text.replacen(r#""identity":"MATCH""#, r#""identity":"MISMATCH""#, 1);
    assert_ne!(mismatch, archive_text);
    fs::write(root.join("match.json"), mismatch).unwrap();
    blocked(&pin, "CPU wheel identity");

    // Repeated "identity" key (failing value first, passing value last) in match.json.
    let ambiguous_match = archive_text.replacen(
        r#""identity":"MATCH""#,
        r#""identity":"MISMATCH","identity":"MATCH""#,
        1,
    );
    assert_ne!(ambiguous_match, archive_text);
    fs::write(root.join("match.json"), ambiguous_match).unwrap();
    blocked(&pin, "archive identity format");
    fs::write(root.join("match.json"), &archive_text).unwrap();

    // Repeated top-level and nested keys in the pinned CPU replay receipt.
    for (old, new) in [
        (r#""device":"cpu""#, r#""device":"cuda","device":"cpu""#),
        (
            r#""identity":"MATCH""#,
            r#""identity":"MISMATCH","identity":"MATCH""#,
        ),
    ] {
        let ambiguous = session_text.replacen(old, new, 1);
        assert_ne!(ambiguous, session_text);
        let bad_pin = sha(ambiguous.as_bytes());
        fs::write(root.join("candidate-wheel-replay.json"), ambiguous).unwrap();
        blocked(&bad_pin, "CPU receipt format");
    }

    fs::write(root.join("candidate-wheel-replay.json"), &session_text).unwrap();
    blocked(&pin, "expected regular candidate receipts");
}

// Only the order check can succeed with dummy scores. The separate native
// recount above still requires the pinned reference digest.
fn challenge_batch_order(root: &std::path::Path, mut cpu: Value, order: &Value) {
    let batched = root.join("batched");
    let sidecar = root.join("batched.batch-order.json");
    cpu["comparison"]["candidate_score_sha256"] = order["candidate_score_sha256"].clone();
    cpu["comparison"]["exact_digest_match"] = json!(false);
    fs::write(&batched, cpu.to_string()).unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_controls"))
            .arg("check-batches")
            .arg(&batched)
            .arg(&sidecar)
            .output()
            .unwrap()
    };
    let blocked = |reason: &str| {
        let out = run();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, format!("BLOCKED {reason}\n").as_bytes());
    };
    blocked("expected regular batch receipts");
    #[cfg(unix)]
    {
        let linked = root.join("linked-order");
        fs::write(&linked, order.to_string()).unwrap();
        std::os::unix::fs::symlink(&linked, &sidecar).unwrap();
        blocked("expected regular batch receipts");
        fs::remove_file(&sidecar).unwrap();
    }
    fs::write(&sidecar, order.to_string()).unwrap();
    let clean = run();
    assert!(clean.status.success());
    let report: Value = serde_json::from_slice(&clean.stdout).unwrap();
    assert_eq!(report["batch_order"], "MATCH");
    assert_eq!(report["calls"], 20);
    assert_eq!(report["pairs"], 129);
    assert_eq!(report["channels"], 154);
    assert_eq!(report["qualification"], "UNMEASURED");
    assert_eq!(order["calls"][0]["indices"], json!([1, 2, 3, 40, 0]));
    let mut swapped = order["calls"].clone();
    swapped.as_array_mut().unwrap().swap(0, 1);
    let mut missing = order["calls"].clone();
    missing.as_array_mut().unwrap().pop();
    let mismatch = "batch shape or permutation";
    let mut duplicate = order["calls"].clone();
    duplicate[1] = duplicate[0].clone();
    for (pointer, fault, reason) in [
        ("/calls", missing, "batch order coverage"),
        ("/calls", swapped, mismatch),
        ("/calls", duplicate, mismatch),
        ("/calls/0/indices", json!([1, 2, 3, 40, 1]), mismatch),
        ("/calls/0/indices", json!([1, 2, 3, 40]), mismatch),
        ("/calls/0/indices", json!([0, 1, 2, 3, 40]), mismatch),
        ("/calls/0/shape", json!([5, 2, 1]), mismatch),
        ("/calls/0/indices/0", json!(true), "batch order format"),
        (
            "/calls/0",
            json!([[5, 1, 1], [1, 2, 3, 40, 0]]),
            "batch order format",
        ),
        (
            "/inventory_sha256",
            json!("private"),
            "batch order identity",
        ),
        (
            "/candidate_score_sha256",
            json!("private"),
            "batch order identity",
        ),
    ] {
        let mut changed = order.clone();
        *changed.pointer_mut(pointer).unwrap() = fault;
        fs::write(&sidecar, changed.to_string()).unwrap();
        blocked(reason);
    }
    fs::write(&sidecar, order.to_string()).unwrap();
    let mut changed = cpu.clone();
    for bad in [json!(-0.25), json!(1), json!(1.0_f64.next_down())] {
        changed["rows"][0]["distance"] = bad;
        fs::write(&batched, changed.to_string()).unwrap();
        blocked("invalid distance");
    }
    changed["rows"][0]["distance"] = json!(-0.0);
    fs::write(&batched, changed.to_string()).unwrap();
    blocked("batch score digest");
    fs::write(&batched, cpu.to_string()).unwrap();
    let restored = run();
    assert!(restored.status.success());
    assert_eq!(restored.stdout, clean.stdout);
}

#[cfg(unix)]
fn challenge_replay_distinct_receipts(native: &[u8], repeat: &Value, cpu: &Value, order: &Value) {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let sha = |b: &[u8]| to_hex(Sha256::digest(b));
    let verifier = "a".repeat(40);
    let wheel = "3".repeat(64);
    let archive = json!({
        "schema": "candidate-identity-v1",
        "identity": "MATCH",
        "qualification": "UNMEASURED",
        "source_modules_checked": 11,
        "commit": "b".repeat(40),
        "manifest_sha256": "1".repeat(64),
        "uv_lock_sha256": "2".repeat(64),
        "wheel_sha256": wheel,
        "sdist_sha256": "4".repeat(64),
    });
    fs::write(root.join("match.json"), archive.to_string()).unwrap();
    let session = json!({
        "schema": "installed-wheel-replay-v1",
        "qualification": "UNMEASURED",
        "verifier": verifier,
        "run_id": "1",
        "attempt": "1",
        "runner_os": "Linux",
        "device": "cpu",
        "module": "torchzimtohrli/__init__.py",
        "origin": "verified-local-wheel",
        "inventory_sha256": cpu["inventory_sha256"],
        "benchmark_pairs": 0,
        "archive": archive,
    });
    let session_bytes = serde_json::to_vec(&session).unwrap();
    let pin = sha(&session_bytes);
    fs::write(root.join("candidate-wheel-replay.json"), &session_bytes).unwrap();
    let zimt = root.join("zimt");
    fs::create_dir(&zimt).unwrap();
    fs::write(zimt.join("fixtures.json"), native).unwrap();
    fs::write(zimt.join("repeat.json"), repeat.to_string()).unwrap();
    let first = root.join("candidate-controls-first.json");
    let second = root.join("candidate-controls-second.json");
    let batched = root.join("candidate-controls-batched.json");
    let sidecar = root.join("candidate-controls-batched.json.batch-order.json");
    let body = cpu.to_string();
    fs::write(&first, &body).unwrap();
    fs::write(&second, &body).unwrap();
    fs::write(&batched, &body).unwrap();
    fs::write(&sidecar, order.to_string()).unwrap();

    let blocked = |reason: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .arg("check-replay")
            .arg(root)
            .arg(&verifier)
            .arg(&wheel)
            .arg(&pin)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, format!("BLOCKED {reason}\n").as_bytes());
    };
    blocked("native score digest");
    for (source, target) in [(&second, &batched), (&first, &second), (&first, &batched)] {
        fs::remove_file(target).unwrap();
        fs::hard_link(source, target).unwrap();
        blocked("expected two candidate receipts");
        fs::remove_file(target).unwrap();
        fs::write(target, &body).unwrap();
        blocked("native score digest");
    }
}

#[test]
fn installed_check_reads_regular_python_files_without_importing_them() {
    let root = Scratch::new();
    let check = |dir: &std::path::Path, reason: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .arg("check-installed")
            .arg(dir)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, format!("BLOCKED {reason}\n").as_bytes());
    };
    fs::write(root.0.join("unexpected.py"), b"raise RuntimeError").unwrap();
    check(&root.0, "installed module hashes");
    // Missing or extra arguments must not fall through to the four-file comparison.
    // Three paths make four arguments, the shape of that comparison.
    for paths in [0, 2, 3] {
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .arg("check-installed")
            .args(std::iter::repeat_n(&root.0, paths))
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{paths} paths");
        assert_eq!(
            out.stderr,
            b"BLOCKED usage: controls check-installed PACKAGE_DIR\n"
        );
    }
    for file in [
        "metric.pyc",
        "metric.abi3.so",
        "metric.cpython-313-x86_64-linux-gnu.so",
    ] {
        fs::write(root.0.join(file), b"private").unwrap();
        check(&root.0, "installed module files");
        fs::remove_file(root.0.join(file)).unwrap();
    }
    for directory in ["__pycache__", "metric", "metric.py"] {
        fs::create_dir(root.0.join(directory)).unwrap();
        check(&root.0, "installed module files");
        fs::remove_dir(root.0.join(directory)).unwrap();
    }
    #[cfg(unix)]
    {
        let links = Scratch::new();
        let linked = links.0.join("torchzimtohrli");
        std::os::unix::fs::symlink(&root.0, &linked).unwrap();
        check(&linked, "installed module files");
        check(&linked.join(""), "installed module files");
        std::os::unix::fs::symlink("unexpected.py", root.0.join("metric.py")).unwrap();
        check(&root.0, "installed module files");
        fs::remove_file(root.0.join("metric.py")).unwrap();
        let empty_target = links.0.join("empty-marker");
        fs::write(&empty_target, b"").unwrap();
        std::os::unix::fs::symlink(&empty_target, root.0.join("py.typed")).unwrap();
        check(&root.0, "installed module files");
        fs::remove_file(root.0.join("py.typed")).unwrap();
    }
    // Empty regular py.typed passes the directory scan and reaches the pinned hash check,
    // while non-empty or directory py.typed is rejected as an invalid file.
    fs::write(root.0.join("py.typed"), b"").unwrap();
    check(&root.0, "installed module hashes");
    fs::write(root.0.join("py.typed"), b"partial\n").unwrap();
    check(&root.0, "installed module files");
    fs::remove_file(root.0.join("py.typed")).unwrap();
    fs::create_dir(root.0.join("py.typed")).unwrap();
    check(&root.0, "installed module files");
    fs::remove_dir(root.0.join("py.typed")).unwrap();
    check(&root.0, "installed module hashes");
}

#[test]
fn cli_check_energy_accepts_valid_summary_and_blocks_invalid() {
    let scratch = Scratch::new();
    let path = scratch.0.join("energy.log");
    let valid = json!({
        "frames": 1280,
        "frames_different": 0,
        "frames_max_abs": 0.0,
        "carry": 640,
        "carry_different": 0,
        "carry_max_abs": 0.0,
    });
    fs::write(&path, format!("private line\nCPU_FRAME_ENERGY {valid}\n")).unwrap();
    let ok = Command::new(env!("CARGO_BIN_EXE_controls"))
        .arg("check-energy")
        .arg(&path)
        .output()
        .unwrap();
    assert!(ok.status.success());
    let report: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(report["status"], "MEASURED");
    assert_eq!(report["energy"], valid);
    assert!(!String::from_utf8_lossy(&ok.stdout).contains("private"));

    fs::write(&path, "no energy record\n").unwrap();
    let bad = Command::new(env!("CARGO_BIN_EXE_controls"))
        .arg("check-energy")
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(bad.stdout.is_empty());
    assert_eq!(bad.stderr, b"BLOCKED missing energy observation\n");
}

#[test]
#[ignore = "requires the pinned CPU installation"]
fn challenge_installed_import_and_restore() {
    let source = std::env::var_os("ZIMT_CONTROL_MODULES").unwrap();
    let scratch = Scratch::new();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        assert!(entry.file_type().unwrap().is_file());
        fs::copy(entry.path(), scratch.0.join(entry.file_name())).unwrap();
    }
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_controls"))
            .arg("check-installed")
            .arg(&scratch.0)
            .output()
            .unwrap()
    };
    let clean = run();
    assert!(clean.status.success());
    assert!(!clean.stdout.is_empty());
    for name in ["metric.abi3.so", "metric.pyc"] {
        let file = scratch.0.join(name);
        fs::write(&file, b"private").unwrap();
        let changed = run();
        assert_eq!(changed.status.code(), Some(2));
        assert!(changed.stdout.is_empty());
        assert_eq!(
            changed.stderr.as_slice(),
            b"BLOCKED installed module files\n"
        );
        fs::remove_file(file).unwrap();
        let restored = run();
        assert!(restored.status.success());
        assert_eq!(restored.stdout, clean.stdout);
    }
}

#[test]
fn the_recipe_names_scalar_or_batched_calls() {
    let run = |mode: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_controls")).args(["recipe", mode]).output();
        output.unwrap()
    };
    for (mode, calls) in [("scalar", 129), ("batched", 20)] {
        let recipe: Value = serde_json::from_slice(&run(mode).stdout).unwrap();
        assert_eq!(recipe["batched"], mode == "batched");
        assert_eq!(recipe["calls"].as_array().unwrap().len(), calls);
    }
    assert_eq!(run("other").status.code(), Some(2));
}

// The hosted launcher supplies both real receipts. Never allow a test digest
// to stand in for the pinned native score on the CLI.
#[test]
#[ignore = "requires the staged native and installed CPU replays"]
fn challenge_each_replay_and_restore() {
    use std::path::{Path, PathBuf};
    let root = PathBuf::from(std::env::var_os("RUNNER_TEMP").unwrap());
    let first = root.join("candidate-controls-first.json");
    let second = root.join("candidate-controls-second.json");
    let run = |left: &Path, right: &Path, expected: i32| -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .arg(root.join("zimt/fixtures.json"))
            .arg(root.join("zimt/repeat.json"))
            .arg(left)
            .arg(right)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(expected),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };
    let clean = run(&first, &second, 0);
    let scratch = Scratch::new();
    let altered = scratch.0.join("altered.json");
    for change_first in [false, true] {
        let (left, right, source, first_report, second_report) = if change_first {
            (&altered, &second, &first, "MISMATCH", "MATCH")
        } else {
            (&first, &altered, &second, "MATCH", "MISMATCH")
        };
        let original = fs::read(source).unwrap();
        let mut replay: Value = serde_json::from_slice(&original).unwrap();
        let distance = replay["rows"][0]["distance"].as_f64().unwrap() as f32;
        let old = distance.to_bits();
        // Keep the mutation within [0, 1], including at either signed zero.
        let new = match old {
            0x8000_0000 => 1,
            0x3f80_0000 => old - 1,
            _ => old ^ 1,
        };
        replay["rows"][0]["distance"] = json!(f64::from(f32::from_bits(new)));
        fs::write(&altered, replay.to_string()).unwrap();
        let changed = run(left, right, 1);
        assert_eq!(changed["candidate_report"], first_report);
        let repeat = &changed["candidate_repeat"];
        assert_eq!(repeat["candidate_report"], second_report);
        assert_eq!(repeat["different_channels"], 1);
        assert_eq!(repeat["max_ulp"], 1);
        let (a, b) = if change_first { (new, old) } else { (old, new) };
        assert_eq!(
            repeat["first_difference"],
            json!({
                "id":"first-1", "channel":0,
                "first_word":format!("{a:08x}"), "second_word":format!("{b:08x}"),
            })
        );
        fs::write(&altered, &original).unwrap();
        assert_eq!(run(left, right, 0), clean);

        // Change only the report. The independently recounted rows must still match.
        let mut replay: Value = serde_json::from_slice(&original).unwrap();
        let flag = &mut replay["comparison"]["exact_digest_match"];
        *flag = json!(!flag.as_bool().unwrap());
        fs::write(&altered, replay.to_string()).unwrap();
        let stale = run(left, right, 1);
        assert_eq!(stale["candidate_report"], first_report);
        assert_eq!(stale["candidate_repeat"]["candidate_report"], second_report);
        assert_eq!(stale["candidate_repeat"]["different_channels"], 0);
        assert!(stale["candidate_repeat"]["first_difference"].is_null());
        fs::write(&altered, original).unwrap();
        assert_eq!(run(left, right, 0), clean);
    }
}
