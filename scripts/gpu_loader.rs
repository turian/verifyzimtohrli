//! Read a separate, hash-bound probe of the wheel's CUDA loader in a fresh process.
//! The private ODAQ study and this synthetic probe need not share a GPU.
use super::{Fail, Pass, Read, Result, Status};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read as _};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::{is_blank, parse_unique_value, record_from_value};

pub(super) const OBSERVER: &str = "5a8a4be76c7bc45a12b2fd98e329900812f220d1";
const SOURCE: &str = "8b28655dd5ee8973a712a254078c275322c7a50570e534bf6c0af496b9c71675";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    observer_path: String,
    observer_sha256: String,
    wheel_sha256: String,
    python: String,
    torch: String,
    cuda: String,
    torchmetrics: String,
    cuda_bindings: String,
    gpu_name: String,
    device: u32,
    compute_capability: [u16; 2],
    driver_version: [u16; 2],
    nvrtc_version: [u16; 2],
    modules: Vec<Module>,
    calls: Calls,
    fused_executed: Executed,
    inputs_sha256: [String; 2],
    scores: [f64; 3],
    auto_scores: [f64; 3],
    replicas: [Replica; 2],
    merged: Replica,
    mean: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Module {
    device: u32,
    names: Vec<String>,
    sha256: String,
    artifact_format: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Calls {
    explicit: Call,
    auto: Call,
    left: Call,
    right: Call,
    merge: Call,
    compute: Call,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    ambient_before: u32,
    ambient_after: u32,
    completed: Counts,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Counts {
    fir: u32,
    resonate: u32,
    bank: u32,
    walk: u32,
    drive: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Executed {
    frontend: u32,
    walk: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Replica {
    total: u32,
    sum_distance: f64,
}

fn inputs() -> [String; 2] {
    const N: usize = 5640;
    let sample = |i: usize| (((i * 37) % 1024) as f32 - 512.0) / 1024.0;
    let mut preds = Sha256::new();
    let mut target = Sha256::new();
    for i in 0..3 * N {
        target.update(sample(i).to_le_bytes());
        let pred = match i / N {
            0 => sample(i) / 2.0,
            1 => sample(i),
            _ => sample(2 * N + (i + N - 17) % N),
        };
        preds.update(pred.to_le_bytes());
    }
    [preds, target].map(|h| to_hex(h.finalize()))
}

fn valid_version(s: &str) -> bool {
    let release = s.split('+').next().unwrap_or_default();
    release.contains('.')
        && release
            .split('.')
            .all(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
}

/// The kernels of the similarity module that a wheel declares, in the order in which it
/// compiles them. A wheel without a readable declaration declares none, and we refuse it
/// elsewhere.
pub(super) fn similarity_kernels(wheel: &[u8]) -> Vec<&'static str> {
    let declaration = || -> Option<Value> {
        let mut wheel = zip::ZipArchive::new(Cursor::new(wheel)).ok()?;
        let member = wheel.by_name("torchzimtohrli/gpu-capabilities.json").ok()?;
        let mut text = Vec::new();
        member.take(4096).read_to_end(&mut text).ok()?;
        parse_unique_value(&text).ok()
    };
    let declaration = declaration().unwrap_or_default();
    ["trailing_sum", "repeat_sum"]
        .into_iter()
        .filter(|kernel| declaration["kernels"].as_array().is_some_and(|all| all.contains(&(*kernel).into())))
        .collect()
}

/// `similarity` names the kernels of `similarity_kernels` for the same wheel.
pub(super) fn verify(raw: Value, wheel: &str, similarity: &[&str]) -> Result<Status> {
    // An explicit negative observation differs from absent evidence.
    if raw["fused_executed"] == false || raw["fused_executed"] == 0 {
        return Ok(Fail);
    }
    let obs: Observation = record_from_value(raw).map_err(|_| Read("GPU loader schema"))?;
    let [major, minor] = obs.compute_capability;
    if obs.schema != "torchzimtohrli-gpu-loader-v1"
        || obs.observer_path != "tools/verification/gpu_loader.py"
        || obs.observer_sha256 != SOURCE
        || obs.wheel_sha256 != wheel
        || obs.inputs_sha256 != inputs()
        || ![
            &obs.python,
            &obs.torch,
            &obs.cuda,
            &obs.torchmetrics,
            &obs.cuda_bindings,
        ]
        .into_iter()
        .all(|s| valid_version(s))
        || is_blank(&obs.gpu_name)
        || obs.gpu_name.chars().any(char::is_control)
        || major == 0
        || minor > 9
        || obs.device > 1
        || [obs.driver_version, obs.nvrtc_version]
            .iter()
            .any(|v| v[0] == 0 || v[1] > 99)
    {
        return Err(Read("GPU loader identity"));
    }
    let c = &obs.calls;
    if obs.fused_executed.frontend == 0 || obs.fused_executed.walk == 0 {
        return Ok(Fail);
    }
    // A wheel with the window-sum kernel loads it in a third module, later with the
    // repeat kernel. The record must hold that module exactly when the wheel declares it.
    // The observer does not report their launches, so their presence shows only that they
    // loaded.
    let [frontend, walk, similar @ ..] = obs.modules.as_slice() else {
        return Err(Read("GPU loader modules"));
    };
    let digests: std::collections::BTreeSet<_> = obs.modules.iter().map(|m| &m.sha256).collect();
    if frontend.names != ["fir", "resonate", "bank"]
        || !(walk.names == ["walk"] || walk.names == ["walk", "local_grid"])
        || similar.len() != usize::from(!similarity.is_empty())
        || similar.iter().any(|m| m.names != similarity)
        || digests.iter().any(|d| !super::devbox_receipt::is_sha256(d))
        || digests.len() != obs.modules.len()
    {
        return Err(Read("GPU loader module identity"));
    }
    if obs
        .modules
        .iter()
        .any(|m| !matches!(m.artifact_format.as_str(), "cubin" | "ptx") || m.device != obs.device)
    {
        return Ok(Fail);
    }
    for (call, expected) in [
        (&c.explicit, 1),
        (&c.auto, 1),
        (&c.left, 1),
        (&c.right, 1),
        (&c.merge, 0),
        (&c.compute, 0),
    ] {
        let h = &call.completed;
        if call.ambient_before != 0
            || call.ambient_after != 0
            || h.drive != 0
            || [h.fir, h.resonate, h.bank, h.walk] != [expected; 4]
        {
            return Ok(Fail);
        }
    }
    let [a, b, d] = obs.scores;
    let [left, right] = &obs.replicas;
    let sum = a + b + d;
    if obs.fused_executed.frontend != c.explicit.completed.bank
        || obs.fused_executed.walk != c.explicit.completed.walk
        || obs.scores.map(f64::to_bits) != obs.auto_scores.map(f64::to_bits)
        || obs
            .scores
            .iter()
            .any(|&x| !(0.0..=1.0).contains(&x) || x.is_sign_negative() || x != f64::from(x as f32))
        || a == 0.0
        || b != 0.0
        || d == 0.0
        || a == d
        || (left.total, right.total, obs.merged.total) != (1, 2, 3)
        || left.sum_distance != a
        || right.sum_distance != b + d
        || obs.merged.sum_distance != sum
        || obs.mean != f64::from((sum / 3.0) as f32)
    {
        return Ok(Fail);
    }
    eprintln!(
        "MEASURED GPU loader probe {:?} device={} sm_{major}{minor} driver API {}.{} NVRTC {}.{} frontend={} walk={} similarity={} explicit and auto fused calls synchronized. UNMEASURED other architectures, driver packages and loader combinations.",
        obs.gpu_name,
        obs.device,
        obs.driver_version[0],
        obs.driver_version[1],
        obs.nvrtc_version[0],
        obs.nvrtc_version[1],
        frontend.artifact_format,
        walk.artifact_format,
        similar.first().map_or("undeclared".into(), |m| format!("{} ({})", m.artifact_format, m.names.join(", ")))
    );
    Ok(Pass)
}

#[cfg(test)]
pub(super) fn fixture(wheel: &str) -> Value {
    // Only the review-envelope tests use a synthetic wheel. The replay below
    // reads the untouched observations and independently pins the real wheel.
    let mut v: Value =
        serde_json::from_slice(include_bytes!("../verification/gpu-loader-0.9.4-l4.json")).unwrap();
    v["wheel_sha256"] = Value::from(wheel);
    v
}

/// The same record with the third module that a wheel with these kernels loads.
#[cfg(test)]
pub(super) fn with_similarity(mut record: Value, kernels: &[&str]) -> Value {
    if !kernels.is_empty() {
        let mut module = record["modules"][1].clone();
        module["names"] = kernels.into();
        module["sha256"] = "a".repeat(64).into();
        record["modules"].as_array_mut().unwrap().push(module);
    }
    record
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const WHEEL: &str = "3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1";

    #[test]
    fn measured_loader_and_replica_observations() {
        for (bytes, digest) in [
            (
                include_bytes!("../verification/gpu-loader-0.9.4-l4.json").as_slice(),
                "bf3c26114e3e662702de076aaf6e7f2397768e2b4183126ccd3ae0a10826dbb9",
            ),
            (
                include_bytes!("../verification/gpu-loader-0.9.4-a100.json").as_slice(),
                "370280cc469ce21546b3fd680e73455953dd200912f78c80f03d07b50bf69c05",
            ),
        ] {
            assert_eq!(to_hex(Sha256::digest(bytes)), digest);
            let observation = verifyzimtohrli::json::parse_unique_value(bytes).unwrap();
            assert_eq!(verify(observation, WHEEL, &[]).unwrap(), Pass);
        }
    }

    #[test]
    fn distances_outside_the_unit_interval_fail() {
        // Keep the replicas, merged sum and mean consistent with the wrong distances.
        for [a, d] in [[7.0_f64, 3.0], [0.5, 1.5], [1.0, 0.5]] {
            let mut v = fixture(WHEEL);
            v["scores"] = json!([a, 0.0, d]);
            v["auto_scores"] = json!([a, 0.0, d]);
            v["replicas"][0]["sum_distance"] = json!(a);
            v["replicas"][1]["sum_distance"] = json!(d);
            v["merged"]["sum_distance"] = json!(a + d);
            v["mean"] = json!(f64::from(((a + d) / 3.0) as f32));
            let expected = if a <= 1.0 && d <= 1.0 { Pass } else { Fail };
            assert_eq!(verify(v, WHEEL, &[]).unwrap(), expected, "{a} {d}");
        }
    }

    #[test]
    fn accept_the_walker_module_with_the_grid_kernel() {
        let mut v = fixture(WHEEL);
        v["modules"][1]["names"] = json!(["walk", "local_grid"]);
        assert_eq!(verify(v, WHEEL, &[]).unwrap(), Pass);
    }

    #[test]
    fn the_third_module_must_hold_the_kernels_that_the_wheel_declares() {
        let sum: &[&str] = &["trailing_sum"];
        let both: &[&str] = &["trailing_sum", "repeat_sum"];
        let without = fixture(WHEEL);
        for declared in [sum, both] {
            let v = with_similarity(without.clone(), declared);
            assert_eq!(verify(v.clone(), WHEEL, declared).unwrap(), Pass);
            // Neither a missing nor an undeclared module, nor the other declaration's.
            assert!(verify(without.clone(), WHEEL, declared).is_err());
            for other in [&[][..], sum, both] {
                assert_eq!(verify(v.clone(), WHEEL, other).is_ok(), other == declared);
            }
            for (path, replacement) in [
                ("/modules/2/names", json!(["walk"])),
                ("/modules/2/names", json!([])),
                ("/modules/2/names", json!(["repeat_sum"])),
                ("/modules/2/names", json!(["repeat_sum", "trailing_sum"])),
                ("/modules/2/names", json!(["trailing_sum", "extra"])),
                ("/modules/2/sha256", json!("bad")),
                ("/modules/2/sha256", v["modules"][0]["sha256"].clone()),
            ] {
                let mut wrong = v.clone();
                *wrong.pointer_mut(path).unwrap() = replacement;
                assert!(verify(wrong, WHEEL, declared).is_err(), "{path}");
            }
            for (path, replacement) in [
                ("/modules/2/device", json!(0)),
                ("/modules/2/artifact_format", json!("unknown")),
            ] {
                let mut wrong = v.clone();
                *wrong.pointer_mut(path).unwrap() = replacement;
                assert_eq!(verify(wrong, WHEEL, declared).unwrap(), Fail, "{path}");
            }
            let mut four = v;
            let mut extra = four["modules"][2].clone();
            extra["sha256"] = json!("b".repeat(64));
            four["modules"].as_array_mut().unwrap().push(extra);
            assert!(verify(four, WHEEL, declared).is_err());
        }
    }

    #[test]
    fn the_wheel_says_which_similarity_kernels_it_has() {
        use crate::candidate_archives::write;
        let dir = crate::support::Scratch::new();
        let name = "torchzimtohrli-0.9.7-py3-none-any.whl";
        for (declaration, expected) in [
            (Some(include_str!("gpu_sweep/manifest.json")), &["trailing_sum", "repeat_sum"][..]),
            (Some(include_str!("gpu_sweep/manifest-eight-kernels.json")), &["trailing_sum"]),
            (Some(include_str!("gpu_sweep/manifest-seven-kernels.json")), &[]),
            (Some("not JSON"), &[]),
            (None, &[]),
        ] {
            write(&dir.0, name, |_, gpu| *gpu = declaration.map(str::to_owned));
            let wheel = std::fs::read(dir.0.join(name)).unwrap();
            assert_eq!(similarity_kernels(&wheel), expected);
        }
        assert!(similarity_kernels(b"not a wheel").is_empty());
    }

    #[test]
    fn require_identity_version_kernel_and_state_evidence() {
        let base = fixture(WHEEL);
        for field in [
            "gpu_name",
            "device",
            "driver_version",
            "nvrtc_version",
            "compute_capability",
            "observer_path",
            "observer_sha256",
            "cuda",
            "torch",
            "cuda_bindings",
            "python",
            "torchmetrics",
            "inputs_sha256",
            "modules",
            "fused_executed",
            "calls",
            "replicas",
            "merged",
        ] {
            let mut v = base.clone();
            v.as_object_mut().unwrap().remove(field);
            assert!(verify(v, WHEEL, &[]).is_err(), "{field}");
        }
        for (path, replacement) in [
            ("/gpu_name", json!("  ")),
            ("/gpu_name", json!("\u{feff}")),
            ("/compute_capability", json!([8, 90])),
            ("/driver_version", json!([0, 0])),
            ("/nvrtc_version", json!([13])),
            ("/wheel_sha256", json!("0".repeat(64))),
            ("/observer_path", json!("other.py")),
            ("/observer_sha256", json!("0".repeat(64))),
            ("/inputs_sha256/1", json!("0".repeat(64))),
            ("/modules/1/sha256", json!("bad")),
            ("/modules/0/names/1", json!("walk")),
            ("/modules/1/names/0", json!("local_grid")),
        ] {
            let mut v = base.clone();
            *v.pointer_mut(path).unwrap() = replacement;
            assert!(verify(v, WHEEL, &[]).is_err(), "{path}");
        }
        for (path, replacement) in [
            ("/modules/1/device", json!(0)),
            ("/modules/1/artifact_format", json!("unknown")),
            ("/fused_executed", json!(false)),
            ("/fused_executed", json!(0)),
            ("/fused_executed/walk", json!(0)),
            ("/fused_executed/frontend", json!(2)),
            ("/calls/auto/completed/drive", json!(1)),
            ("/calls/auto/completed/fir", json!(0)),
            ("/calls/explicit/completed/walk", json!(0)),
            ("/calls/right/ambient_after", json!(1)),
            ("/calls/compute/ambient_before", json!(1)),
            ("/auto_scores/2", json!(0.0)),
            ("/auto_scores/1", json!(-0.0)),
            ("/replicas/0/total", json!(2)),
            ("/replicas/1/sum_distance", json!(0.0)),
            ("/merged/total", json!(2)),
            ("/mean", json!(0.0)),
        ] {
            let mut v = base.clone();
            *v.pointer_mut(path).unwrap() = replacement;
            assert_eq!(verify(v, WHEEL, &[]).unwrap(), Fail, "{path}");
        }
    }
}
