//! Require each architecture to run the two CUDA gradient kernels, and compare the
//! gradients they returned with the ones that `front-end-gradient` derives itself.
use super::{Blocked, Check, Failed, Value};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

#[allow(dead_code)] // Its own program also installs wheels and plants faults on CPU.
#[path = "../../src/bin/front-end-gradient.rs"]
mod front_end;

pub(super) const OBSERVER: &str = "b2e06373c584c0b0c0b0730ef2620440dd8ae2c5";
const SOURCES: [(&str, &str); 3] = [
    (
        "gpu_loader.py",
        "8b28655dd5ee8973a712a254078c275322c7a50570e534bf6c0af496b9c71675",
    ),
    (
        "observe_front_end_gradient.py",
        "2376c778e99761a48fa350c983d15d372e63564e4d691a219b334bcfa1238be7",
    ),
    (
        "observe_gpu_gradient.py",
        "61ddd7f36af849833164b25262b31435c90c8ea91119e9bcbef4ac2ec78ff427",
    ),
];
/// Wheels known to predate the gradient kernels: the 0.9.5 rehearsal and the published
/// 0.9.5. We name them by digest, because a scan of the source could miss a moved kernel.
pub(super) const EXEMPT: [&str; 2] = [
    "462a1fb219f3be35a380b924160398f2be7b3090688214c44bb0138b397fa162",
    "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645",
];
const FORWARD: [&str; 3] = ["fir", "resonate", "bank"];
const GRADIENT: [&str; 2] = ["resonate_adjoint", "bank_adjoint"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    wheel_sha256: String,
    observers_sha256: BTreeMap<String, String>,
    python: String,
    cuda: String,
    cuda_bindings: String,
    compute_capability: [u16; 2],
    driver_version: [u16; 2],
    nvrtc_version: [u16; 2],
    modules: Vec<Module>,
    launches: Vec<BTreeMap<String, u32>>,
    report: front_end::Report,
    /// The second lane of each case, which the first lane's gradient does not reveal.
    second_lane: Vec<front_end::Observed>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Module {
    names: Vec<String>,
    sha256: String,
    artifact_format: String,
}

fn ours() -> Check<&'static front_end::Ours> {
    static OURS: OnceLock<Result<front_end::Ours, String>> = OnceLock::new();
    OURS.get_or_init(|| front_end::Ours::new().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| Blocked(format!("our own gradient: {e}")))
}

/// Check one gradient record. `loader` is the checked loader record of the same request.
/// Return the digests of the two binaries.
pub(super) fn check(raw: Value, loader: &Value, wheel: &str, sku: &str) -> Check<[String; 2]> {
    let r: Record = verifyzimtohrli::json::record_from_value(raw)
        .map_err(|e| Blocked(format!("{sku} gradient record: {e}")))?;
    let sources = SOURCES.map(|(name, pin)| (name.to_owned(), pin.to_owned()));
    if r.schema != "torchzimtohrli-gpu-gradient-v1" || r.observers_sha256 != BTreeMap::from(sources)
    {
        return Err(Blocked(format!("{sku} gradient observer changed")));
    }
    if r.wheel_sha256 != wheel {
        return Err(Blocked(format!(
            "{sku} gradient record names another wheel"
        )));
    }
    let versions = [&r.python, &r.cuda, &r.cuda_bindings, &r.report.torch];
    if versions
        .iter()
        .any(|v| !v.starts_with(|c: char| c.is_ascii_digit()))
        || r.driver_version[0] == 0
        || r.nvrtc_version[0] == 0
    {
        return Err(Blocked(format!("{sku} gradient runtime is not identified")));
    }
    // The coverage rules judge the loader record's device, so this one must match it.
    if loader["gpu_name"] != r.report.device.as_str()
        || loader["compute_capability"] != serde_json::json!(r.compute_capability)
    {
        return Err(Blocked(format!(
            "{sku} gradient record names another device"
        )));
    }
    let ours = ours()?;
    if !ours.read_by(&r.report) {
        return Err(Blocked(format!("{sku} gradient inputs changed")));
    }
    let module = |names: &[&str]| {
        let mut found = r.modules.iter().filter(|m| m.names == names);
        match (found.next(), found.next()) {
            (Some(module), None) => Ok(module),
            _ => Err(Failed(format!(
                "{sku} did not load {} once",
                names.join(" and ")
            ))),
        }
    };
    let pair = [module(&FORWARD)?, module(&GRADIENT)?];
    if r.modules.len() != pair.len() || pair[0].sha256 == pair[1].sha256 {
        return Err(Blocked(format!("{sku} gradient module inventory")));
    }
    for module in pair {
        if !super::super::devbox_receipt::is_sha256(&module.sha256) {
            return Err(Blocked(format!("{sku} gradient module identity")));
        }
        if module.artifact_format != "cubin" {
            return Err(Failed(format!("{sku} missing native gradient binary")));
        }
    }
    // Only the plain route runs kernels. Its node can fall back to recorded operations,
    // so its name does not show that a gradient kernel ran.
    let once: BTreeMap<_, _> = FORWARD
        .iter()
        .chain(&GRADIENT)
        .map(|name| (name.to_string(), 1))
        .collect();
    if r.launches.len() != ours.expected.len() {
        return Err(Blocked(format!("{sku} gradient case inventory")));
    }
    if let Some((i, seen)) = r
        .launches
        .iter()
        .enumerate()
        .find(|(_, seen)| **seen != once)
    {
        return Err(Failed(format!(
            "{sku} gradient case {i} completed launches {seen:?}"
        )));
    }
    ours.accept(&r.report)
        .map_err(|e| Failed(format!("{sku} gradient: {e}")))?;
    let digests = pair.map(|m| m.sha256.clone());
    ours.accept_second_lane(&r.report, r.second_lane)
        .map_err(|e| Failed(format!("{sku} gradient of the second lane: {e}")))?;
    Ok(digests)
}

/// A synthetic record that agrees with a loader record. It is never run evidence.
#[cfg(test)]
pub(super) fn fixture(loader: &Value, sku: &str) -> Value {
    use super::digest;
    use serde_json::json;
    let names = FORWARD.iter().chain(&GRADIENT);
    let once: BTreeMap<_, _> = names.map(|name| (name.to_string(), 1)).collect();
    let module = |names: &[&str]| {
        json!({"names": names, "artifact_format": "cubin",
               "sha256": digest(format!("{sku} {names:?}").as_bytes())})
    };
    let ours = ours().unwrap();
    let cases = |lane: &[Vec<f64>]| -> Vec<Value> {
        let case = |gradient: &Vec<f64>| {
            json!({"plain": {"gradient": gradient, "nodes": ["_FrontendBackward"]},
                   "checkpointed": {"gradient": gradient, "nodes": []}})
        };
        lane.iter().map(case).collect()
    };
    json!({
        "schema": "torchzimtohrli-gpu-gradient-v1",
        "wheel_sha256": loader["wheel_sha256"],
        "observers_sha256": BTreeMap::from(SOURCES),
        "python": "3.12.3", "cuda": "13.0", "cuda_bindings": "13.3.1",
        "compute_capability": loader["compute_capability"],
        "driver_version": [13, 5], "nvrtc_version": [13, 0],
        "modules": [module(&GRADIENT), module(&FORWARD)],
        "launches": vec![once; ours.expected.len()],
        "report": {
            "input_sha256": digest(&[ours.raw.as_slice(), b"\n"].concat()),
            "torch": "2.14.1+cu130",
            "device": loader["gpu_name"],
            "cases": cases(&ours.expected),
        },
        "second_lane": cases(&ours.second_lane),
    })
}
