//! Synthetic records exercise the readers. None is run evidence.
use super::super::{Problem, tests::Bundle};
use super::*;
use serde_json::json;

const OBSERVER: &str = "a-reviewed-observer";
const WORKER: &str = "2d3a730053abbe67bf869bd262dcd8e0acd663fa1e50efe54abd8b57dd325cde";
const SANITIZED_WHEEL: &str = "3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1";

/// The archived L4 capture, relabelled as an L40S. The L40S has the same capability.
fn log() -> String {
    include_str!("../../../verification/cuda-sanitizer-0.9.4.log").replace("NVIDIA L4", "NVIDIA L40S")
}

fn loader(wheel: &str) -> Value {
    let mut native = gpu_loader::fixture(wheel);
    native["quiet_bands"] = quiet::fixture();
    native["gpu_name"] = json!("NVIDIA H200");
    native["compute_capability"] = json!([9, 0]);
    native["driver_version"] = json!([13, 0]);
    native["nvrtc_version"] = json!([13, 2]);
    native
}

fn driver_580(wheel: &str) -> Value {
    json!({
        "schema": "torchzimtohrli-gpu-driver-580-v1",
        "observer_sha256": OBSERVER,
        "wheel_sha256": wheel,
        "driver_package": "580.95.05",
        "native": loader(wheel),
        "forced_ptx": {"artifact_format": "ptx", "loaded": false,
                       "error": "CUDAError: CUDA_ERROR_UNSUPPORTED_PTX_VERSION"},
        "gate_fallback": {
            "fused_available": false,
            "completed_fused_launches": 0,
            "warning": "cuda_fused CUDA driver version 13.0 is older than NVRTC 13.2 and \
                        cannot JIT-compile PTX; use SASS/CUBIN compilation",
            "auto": quiet::fixture()["auto"],
        },
    })
}

fn isolation(wheel: &str) -> Value {
    let gpu = |i: u32| {
        json!({"index": i, "name": "NVIDIA L40S", "compute_capability": [8, 9],
               "uuid": format!("GPU-{i}")})
    };
    let run = |device: u32| {
        let kernels: Vec<_> = ["fir", "resonate", "bank", "walk", "resonate_adjoint", "bank_adjoint"]
            .iter()
            .map(|name| json!({"name": name, "device": device, "stream": 20}))
            .collect();
        json!({"device": device, "ambient_before": 1 - device, "ambient_after": 1 - device,
               "stream": 20, "default_stream": 7, "kernels": kernels,
               "distances": quiet::fixture()["fused"]})
    };
    json!({
        "schema": "torchzimtohrli-gpu-isolation-v1",
        "observer_sha256": OBSERVER,
        "wheel_sha256": wheel,
        "driver_package": "620.70.10",
        "gpus": [gpu(0), gpu(1)],
        "runs": [run(0), run(1)],
        "mixed_device": {"error": "reference and estimate must be on the same device",
                         "kernel_launches": 0},
    })
}

struct Study {
    manifest: Vec<u8>,
    google: Value,
    torch: Value,
    calls: Value,
}

/// 30 trials of 7 files. Trial `i` scores `(i + 1) * 2^-12` in both channels.
fn study() -> Study {
    let score = |i: usize| (i + 1) as f64 / 4096.;
    let hash = |text: String| digest(text.as_bytes());
    let pairs: Vec<_> = (0..210)
        .map(|i| {
            json!({"id": format!("trial{}/file{}.wav", i / 7, i % 7),
                   "reference_sha256": hash(format!("reference {}", i / 7)),
                   "estimate_sha256": hash(format!("estimate {i}")),
                   "channels": 2, "samples_per_channel": 480, "ratings": 42, "mos": 50})
        })
        .collect();
    let manifest = serde_json::to_vec(&json!(
        {"version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": pairs}
    ))
    .unwrap();
    let rows: Vec<_> = (0..210)
        .map(|i| json!({"id": pairs[i]["id"], "distances": [score(i), score(i)]}))
        .collect();
    let calls: Vec<_> = (0..210usize)
        .collect::<Vec<_>>()
        .chunks(14)
        .map(|batch| {
            let column = |key: &str| {
                batch.iter().map(|&i| pairs[i][key].clone()).collect::<Vec<_>>()
            };
            json!({"fs": 48000, "dtype": "torch.float32",
                   "preds": column("estimate_sha256"), "target": column("reference_sha256"),
                   "distances": batch.iter().map(|&i| [score(i), score(i)]).collect::<Vec<_>>()})
        })
        .collect();
    let scores = |profile: &str, device: &str| {
        json!({"version": "odaq-v1-bsu", "manifest_sha256": digest(&manifest),
               "profile": profile, "device": device, "rows": rows})
    };
    Study {
        google: scores("google", "cpu"),
        torch: scores("torch", "cuda"),
        calls: json!(calls),
        manifest,
    }
}

/// A bundle with one submitted cell and the pins that its observer would have.
struct Submitted {
    bundle: Bundle,
    manifest_sha256: String,
    google_sha256: String,
}

impl Submitted {
    fn new() -> Self {
        let mut bundle = Bundle::new();
        bundle.index.wheel_sha256 = SANITIZED_WHEEL.into();
        Self {
            bundle,
            manifest_sha256: String::new(),
            google_sha256: String::new(),
        }
    }

    fn put(&mut self, name: &str, value: &Value) {
        self.bundle.add(name, &serde_json::to_vec(value).unwrap());
    }

    /// Store the study, then bind the device record to whatever was stored.
    fn put_study(&mut self, study: &Study, edit: impl FnOnce(&mut Value)) {
        self.bundle.add("odaq-manifest.json", &study.manifest);
        self.put("odaq-google.json", &study.google);
        self.put("odaq-torch.json", &study.torch);
        self.put("odaq-calls.json", &study.calls);
        let file = |name: &str| self.bundle.index.files[name].clone();
        self.manifest_sha256 = file("odaq-manifest.json");
        self.google_sha256 = file("odaq-google.json");
        let mut record = json!({
            "schema": "torchzimtohrli-gpu-odaq-v1",
            "observer_sha256": OBSERVER,
            "wheel_sha256": SANITIZED_WHEEL,
            "gpu_name": "NVIDIA L40S",
            "compute_capability": [8, 9],
            "driver_package": "620.70.10",
            "manifest_sha256": self.manifest_sha256,
            "predictions_sha256": file("odaq-torch.json"),
            "calls_sha256": file("odaq-calls.json"),
        });
        edit(&mut record);
        self.put(ODAQ, &record);
    }

    fn reviewed(&self) -> Reviewed<'_> {
        Reviewed {
            sanitizer: Some(WORKER),
            driver_580: Some(OBSERVER),
            isolation: Some(OBSERVER),
            odaq: Some(OBSERVER),
            odaq_manifest: &self.manifest_sha256,
            odaq_google: Some(&self.google_sha256),
        }
    }

    fn judge(&self, reviewed: &Reviewed, full: bool) -> Check<()> {
        let mut coverage = Coverage::new();
        check(&self.bundle.dir, &self.bundle.index, true, full, reviewed, &mut coverage)
    }

    fn result(&self) -> Check<()> {
        self.judge(&self.reviewed(), false)
    }
}

fn complete() -> Submitted {
    let mut s = Submitted::new();
    s.put(DRIVER_580, &driver_580(SANITIZED_WHEEL));
    s.put(ISOLATION, &isolation(SANITIZED_WHEEL));
    s.bundle.add(SANITIZER, log().as_bytes());
    s.put_study(&study(), |_| {});
    s
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Expect {
    Fail,
    Block,
}
use Expect::{Block, Fail};

fn expect(result: Check<()>, want: Expect, reason: &str) {
    let (got, message) = match result {
        Err(Problem::Failed(message)) => (Fail, message),
        Err(Problem::Blocked(message)) => (Block, message),
        Ok(()) => panic!("{reason}: passed"),
    };
    assert_eq!(got, want, "{reason}: {message}");
}

#[test]
fn every_cell_passes_together_and_the_full_sweep_needs_each_one() {
    let s = complete();
    s.judge(&s.reviewed(), true).unwrap();
    for (name, missing) in [
        (DRIVER_580, "driver-580"),
        (ISOLATION, "two-L40S"),
        (SANITIZER, "sanitizer"),
        (ODAQ, "ODAQ"),
    ] {
        let mut s = complete();
        s.bundle.index.files.remove(name);
        if name == ODAQ {
            for file in ODAQ_FILES {
                s.bundle.index.files.remove(file);
            }
        }
        // The architecture observations alone do not owe the release cells.
        s.result().unwrap();
        assert!(
            matches!(s.judge(&s.reviewed(), true), Err(Problem::Blocked(m)) if m.contains(missing)),
            "{name}"
        );
    }
    // Part of the study is not an absent cell, even outside the full sweep.
    for name in ODAQ_FILES.iter().chain(&[ODAQ]) {
        let mut s = complete();
        s.bundle.index.files.remove(*name);
        expect(s.result(), Block, name);
    }
}

#[test]
fn no_cell_passes_without_a_reviewed_observer() {
    let s = complete();
    let cells = || Reviewed {
        odaq_manifest: &s.manifest_sha256,
        odaq_google: Some(&s.google_sha256),
        ..REVIEWED
    };
    for name in ["driver-580", "isolation", "ODAQ"] {
        let mut only = complete();
        let keep = match name {
            "driver-580" => vec![DRIVER_580],
            "isolation" => vec![ISOLATION],
            _ => [&ODAQ_FILES[..], &[ODAQ]].concat(),
        };
        only.bundle.index.files.retain(|file, _| keep.contains(&file.as_str()));
        assert!(
            matches!(only.judge(&cells(), false), Err(Problem::Blocked(m)) if m.contains("reviewed") && m.contains(name)),
            "{name}"
        );
    }
    // The reviewed worker is not the one that made the archived capture.
    let mut only = complete();
    only.bundle.index.files.retain(|file, _| file == SANITIZER);
    expect(only.judge(&cells(), false), Block, "stale worker");
}

/// Change one field of one record and require the stated verdict.
fn plant(name: &str, base: &Value, cases: &[(&str, Value, Expect)]) {
    for (field, value, want) in cases {
        let mut s = complete();
        let mut record = base.clone();
        *record.pointer_mut(field).unwrap_or_else(|| panic!("{field}")) = value.clone();
        s.put(name, &record);
        expect(s.result(), *want, field);
    }
    // A missing field, a positional record, a duplicate key and broken JSON.
    let object = base.as_object().unwrap();
    for field in object.keys() {
        let mut s = complete();
        let mut record = base.clone();
        record.as_object_mut().unwrap().remove(field);
        s.put(name, &record);
        expect(s.result(), Block, field);
    }
    let positional = json!(object.values().collect::<Vec<_>>());
    let text = base.to_string();
    let twice = text.replacen('{', "{\"wheel_sha256\":\"other\",", 1);
    for bytes in [positional.to_string(), twice, text[..text.len() / 2].into(), "{}".into()] {
        let mut s = complete();
        s.bundle.add(name, bytes.as_bytes());
        expect(s.result(), Block, &bytes[..bytes.len().min(40)]);
    }
    // Bytes that differ from the pinned ones.
    let s = complete();
    std::fs::write(s.bundle.dir.join(name), b"{}").unwrap();
    expect(s.result(), Block, "changed bytes");
}

#[test]
fn planted_driver_580_mistakes_are_rejected() {
    let base = driver_580(SANITIZED_WHEEL);
    plant(
        DRIVER_580,
        &base,
        &[
            ("/schema", json!("v0"), Block),
            ("/observer_sha256", json!("other"), Block),
            ("/wheel_sha256", json!("0".repeat(64)), Block),
            ("/driver_package", json!("620.70.10"), Fail),
            ("/driver_package", json!("580"), Fail),
            ("/native/driver_version", json!([13, 5]), Fail),
            ("/native/nvrtc_version", json!([13, 0]), Fail),
            ("/native/gpu_name", json!("NVIDIA L40S"), Fail),
            ("/native/compute_capability", json!([8, 9]), Fail),
            ("/native/wheel_sha256", json!("0".repeat(64)), Block),
            ("/native/modules/0/artifact_format", json!("ptx"), Fail),
            ("/native/fused_executed/walk", json!(0), Fail),
            ("/native/quiet_bands/fused/single/5", json!(0.), Fail),
            ("/native/quiet_bands", Value::Null, Block),
            ("/forced_ptx/artifact_format", json!("cubin"), Fail),
            ("/forced_ptx/loaded", json!(true), Fail),
            ("/forced_ptx/error", json!("RuntimeError: out of memory"), Fail),
            ("/gate_fallback/fused_available", json!(true), Fail),
            ("/gate_fallback/completed_fused_launches", json!(1), Fail),
            ("/gate_fallback/warning", json!("cuda_fused is unavailable"), Fail),
            ("/gate_fallback/auto/single/5", json!(0.), Fail),
            ("/gate_fallback/auto/single", json!([0.]), Block),
        ],
    );
    // A declared substitute passes with a warning.
    let mut s = complete();
    let mut record = base;
    record["native"]["gpu_name"] = json!("NVIDIA H100 PCIe");
    s.put(DRIVER_580, &record);
    let mut coverage = Coverage::new();
    check(&s.bundle.dir, &s.bundle.index, true, true, &s.reviewed(), &mut coverage).unwrap();
    assert_eq!(coverage.warnings, ["NVIDIA H100 PCIe substituted for H200"]);
}

#[test]
fn planted_isolation_mistakes_are_rejected() {
    let base = isolation(SANITIZED_WHEEL);
    let mut third = base["gpus"].clone();
    third.as_array_mut().unwrap().push(base["gpus"][0].clone());
    plant(
        ISOLATION,
        &base,
        &[
            ("/schema", json!("v0"), Block),
            ("/observer_sha256", json!("other"), Block),
            ("/wheel_sha256", json!("0".repeat(64)), Block),
            ("/driver_package", json!("unknown"), Block),
            ("/gpus", json!([base["gpus"][0]]), Fail),
            ("/gpus", third, Fail),
            ("/gpus/1/name", json!("NVIDIA L4"), Fail),
            ("/gpus/1/compute_capability", json!([9, 0]), Fail),
            ("/gpus/1/uuid", json!("GPU-0"), Fail),
            ("/gpus/1/index", json!(0), Block),
            ("/runs", json!([base["runs"][0]]), Block),
            ("/runs", json!([base["runs"][0], base["runs"][0]]), Block),
            ("/runs/1/ambient_after", json!(1), Fail),
            ("/runs/1/ambient_before", json!(1), Fail),
            ("/runs/1/stream", json!(7), Block),
            ("/runs/1/kernels/0/device", json!(0), Fail),
            ("/runs/1/kernels/0/stream", json!(7), Fail),
            ("/runs/1/kernels/0/name", json!("drive"), Fail),
            ("/runs/1/kernels", json!([]), Fail),
            ("/runs/1/distances/single/5", json!(0.), Fail),
            ("/mixed_device/kernel_launches", json!(1), Fail),
            ("/mixed_device/error", json!("other"), Fail),
        ],
    );
    // Without the gradient kernels the same trace names kernels the wheel lacks.
    let mut s = complete();
    s.bundle.index.files.retain(|name, _| name == ISOLATION);
    let mut coverage = Coverage::new();
    expect(
        check(&s.bundle.dir, &s.bundle.index, false, false, &s.reviewed(), &mut coverage),
        Fail,
        "gradient kernels",
    );
}

#[test]
fn planted_sanitizer_mistakes_are_rejected() {
    let judge = |text: &str| {
        let mut s = complete();
        s.bundle.add(SANITIZER, text.as_bytes());
        s.result()
    };
    judge(&log()).unwrap();
    for (old, new, want) in [
        (SANITIZED_WHEEL, "other", Block),
        (WORKER, "other", Block),
        ("620.70.10", "unknown", Block),
        ("[8, 9]", "[9, 0]", Block),
        ("CUDA_AUDIT_SUMMARY", "TRUNCATED", Block),
        ("CUDA_AUDIT_ENV", "CUDA_AUDIT_ENV []\n", Block),
        (r#""clean": true"#, r#""clean": false"#, Block),
        (r#""ok": true"#, r#""ok": false"#, Fail),
    ] {
        let text = log().replacen(old, new, 1);
        assert_ne!(text, log(), "{old}");
        expect(judge(&text), want, old);
    }
    // Another device, consistently named, is a failure and not missing evidence.
    let other = include_str!("../../../verification/cuda-sanitizer-0.9.4.log");
    expect(judge(other), Fail, "L4");
    expect(judge(""), Block, "empty");
    expect(judge(&log()[..log().len() / 2]), Block, "half");
}

#[test]
fn planted_odaq_mistakes_are_rejected() {
    let judge = |edit: &dyn Fn(&mut Study), record: &dyn Fn(&mut Value)| {
        let mut s = complete();
        let mut study = study();
        edit(&mut study);
        s.put_study(&study, |r| record(r));
        s.result()
    };
    let keep = |_: &mut Study| {};
    judge(&keep, &|_| {}).unwrap();
    for (field, value, want) in [
        ("/schema", json!("v0"), Block),
        ("/observer_sha256", json!("other"), Block),
        ("/wheel_sha256", json!("0".repeat(64)), Block),
        ("/gpu_name", json!("NVIDIA L4"), Fail),
        ("/compute_capability", json!([9, 0]), Fail),
        ("/driver_package", json!(""), Block),
        ("/manifest_sha256", json!("0".repeat(64)), Block),
        ("/predictions_sha256", json!("0".repeat(64)), Block),
        ("/calls_sha256", json!("0".repeat(64)), Block),
    ] {
        expect(judge(&keep, &|r| *r.pointer_mut(field).unwrap() = value.clone()), want, field);
    }
    // One trial short everywhere, so that the files still agree with each other.
    let partial = |s: &mut Study| {
        s.torch["rows"].as_array_mut().unwrap().pop();
        s.google["rows"].as_array_mut().unwrap().pop();
        let last = &mut s.calls.as_array_mut().unwrap()[14];
        for key in ["preds", "target", "distances"] {
            last[key].as_array_mut().unwrap().pop();
        }
    };
    expect(judge(&partial, &|_| {}), Block, "partial");
    let no_call = |s: &mut Study| {
        s.calls.as_array_mut().unwrap().pop();
    };
    expect(judge(&no_call, &|_| {}), Block, "missing call");
    expect(judge(&|s| s.torch["device"] = json!("cpu"), &|_| {}), Fail, "cpu");
    expect(judge(&|s| s.google["profile"] = json!("torch"), &|_| {}), Block, "profile");
    expect(judge(&|s| s.google["rows"].as_array_mut().unwrap().swap(0, 1), &|_| {}), Block, "order");
    // Both the predictions and the observed calls carry the changed value.
    let set = |s: &mut Study, i: usize, value: f64| {
        s.torch["rows"][i]["distances"] = json!([value, value]);
        s.calls[i / 14]["distances"][i % 14] = json!([value, value]);
    };
    let base = 1. / 4096.;
    judge(&|s| set(s, 0, base + ODAQ_LIMIT), &|_| {}).unwrap();
    expect(judge(&|s| set(s, 0, base + 2. * ODAQ_LIMIT), &|_| {}), Fail, "over the limit");
    // Google ties two trials and the candidate splits them within the allowance.
    let split = |s: &mut Study| {
        s.google["rows"][1]["distances"] = json!([base, base]);
        set(s, 1, base + ODAQ_LIMIT);
        set(s, 0, base);
    };
    expect(judge(&split, &|_| {}), Fail, "split tie");
    // Another study under its own digest is still not the frozen one.
    let s = complete();
    let frozen = Reviewed {
        odaq_manifest: REVIEWED.odaq_manifest,
        ..s.reviewed()
    };
    expect(s.judge(&frozen, false), Block, "frozen manifest");
}

#[test]
fn a_failure_outranks_missing_evidence() {
    let mut s = complete();
    s.bundle.add(DRIVER_580, b"{}");
    let mut record = isolation(SANITIZED_WHEEL);
    record["mixed_device"]["kernel_launches"] = json!(1);
    s.put(ISOLATION, &record);
    expect(s.result(), Fail, "isolation");
}
