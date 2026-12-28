use super::super::{Status, gpu_loader};
use super::{Blocked, Check, Coverage, Failed, Path, Value};
use serde::Deserialize;
use std::collections::BTreeMap;
pub(super) use verifyzimtohrli::json::parse_record;
use verifyzimtohrli::json::parse_unique_value;

#[path = "gradient.rs"]
mod gradient;
#[path = "quiet.rs"]
mod quiet;
#[path = "repeat.rs"]
mod repeat;
#[path = "transform.rs"]
mod transform;

pub(super) const PRODUCT: &str = "torchzimtohrli";
pub(super) const LIMIT: &str =
    "Loader calls establish execution, not reference parity or the driver package.";

pub(super) fn unique(bytes: &[u8]) -> Option<Value> {
    parse_unique_value(bytes).ok()
}

/// The index of one sweep, `sweep.json`.
#[derive(Default, Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
pub(super) struct Index {
    pub(super) schema: String,
    pub(super) product: String,
    pub(super) wheel_sha256: String,
    pub(super) observer_commit: Option<String>,
    pub(super) gradient_observer_commit: Option<String>,
    pub(super) files: BTreeMap<String, String>,
}

#[cfg(test)]
impl Index {
    /// The same fields as an array, in the order above. Serde alone would accept it.
    pub(super) fn positional(&self) -> Value {
        serde_json::json!([
            self.schema, self.product, self.wheel_sha256, self.observer_commit, self.gradient_observer_commit, self.files
        ])
    }
}

/// Write the waveforms that one of our observers reads.
/// The waveforms that a command writes, and the digest we pinned for them.
pub(super) fn generated(command: &str) -> Option<(Vec<u8>, &'static str)> {
    match command {
        "quiet-band-inputs" => Some((quiet::waves(), quiet::INPUT)),
        "repeated-gradient-inputs" => Some((repeat::pair(), repeat::INPUT)),
        _ => None,
    }
}

pub(super) fn replay(dir: &Path, index: &Index, wheel: &[u8], coverage: &mut Coverage) -> Check<()> {
    let gradients = !gradient::EXEMPT.contains(&index.wheel_sha256.as_str());
    replay_records(dir, index, gradients, &gpu_loader::similarity_kernels(wheel), coverage)
}

/// Replay every record in the index. `gradients` says whether the wheel ships gradient
/// kernels, and then each architecture must show that they ran, that gradients repeat
/// and that scores work inside `torch.func` transforms. `similarity` names the kernels that
/// the wheel declares for its third module.
fn replay_records(
    dir: &Path,
    index: &Index,
    gradients: bool,
    similarity: &[&str],
    coverage: &mut Coverage,
) -> Check<()> {
    // Keep the original single-device example readable. It cannot cover the matrix.
    let historical = index.files.len() == 1
        && index.files.get("A100-40GB.json").map(String::as_str)
            == Some("370280cc469ce21546b3fd680e73455953dd200912f78c80f03d07b50bf69c05")
        && index.observer_commit.as_deref() == Some(gpu_loader::OBSERVER);
    if !historical && index.observer_commit.as_deref() != Some(quiet::OBSERVER) {
        return Err(Blocked("missing or stale GPU loader observer".into()));
    }
    // The historical example covers one architecture and can never pass.
    let gradients = gradients && !historical;
    if index.gradient_observer_commit.as_deref() != gradients.then_some(gradient::OBSERVER) {
        return Err(Blocked("missing, stale or unexpected gradient observer".into()));
    }
    let suffixes: &[&str] = if gradients {
        &[
            ".json",
            ".gradient.json",
            ".repeated-gradient.json",
            ".transformed-gradient.json",
        ]
    } else {
        &[".json"]
    };
    let (mut known, mut requests) = (0, Vec::new());
    for cell in &coverage.policy.cells {
        let submitted = suffixes
            .iter()
            .filter(|s| index.files.contains_key(&format!("{}{s}", cell.sku)))
            .count();
        known += submitted;
        if submitted > 0 {
            requests.push(cell.sku.clone());
        }
    }
    if known != index.files.len() {
        return Err(Blocked("unexpected GPU evidence attachment".into()));
    }
    let mut binaries = std::collections::BTreeSet::new();
    for requested in &requests {
        let mut raw = index.attachment(dir, &format!("{requested}.json"))?;
        if !historical {
            let scores = raw.as_object_mut().and_then(|map| map.remove("quiet_bands"))
                .ok_or_else(|| Blocked(format!("missing {requested} quiet-band scores")))?;
            quiet::check(scores, requested)?;
        }
        match gpu_loader::verify(raw.clone(), &index.wheel_sha256, similarity) {
            Ok(Status::Pass) => {}
            Ok(Status::Fail) => return Err(Failed(format!("{requested} GPU loader check failed"))),
            _ => return Err(Blocked(format!("invalid {requested} GPU loader evidence"))),
        }
        // The general loader probe also accepts PTX. Architecture evidence
        // requires actual native binaries for both frontend and walk.
        for module in raw["modules"].as_array().unwrap() {
            if module["artifact_format"] != "cubin" {
                return Err(Failed(format!("{requested} missing native binary")));
            }
            if !binaries.insert(module["sha256"].as_str().unwrap().to_owned()) {
                return Err(Blocked(format!(
                    "{requested} repeats a binary from another architecture"
                )));
            }
        }
        // Judge the device first: a substituted device is a failure, not missing evidence.
        let cc = &raw["compute_capability"];
        coverage.record(
            requested,
            raw["gpu_name"].as_str().unwrap(),
            &format!("{}.{}", cc[0], cc[1]),
        )?;
        if gradients {
            let record = index.attachment(dir, &format!("{requested}.gradient.json"))?;
            let [forward, adjoint] =
                gradient::check(record, &raw, &index.wheel_sha256, requested)?;
            // The same compiler gives this architecture the same forward binary twice.
            let own = raw["modules"][0]["sha256"] == forward.as_str();
            if !(own || binaries.insert(forward)) || !binaries.insert(adjoint) {
                return Err(Blocked(format!(
                    "{requested} repeats a gradient binary from another architecture"
                )));
            }
            let record = index.attachment(dir, &format!("{requested}.repeated-gradient.json"))?;
            repeat::check(record, &raw, &index.wheel_sha256, requested)?;
            let record = index.attachment(dir, &format!("{requested}.transformed-gradient.json"))?;
            transform::check(record, &raw, &index.wheel_sha256, requested)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Coverage, digest, run, tests::Bundle};
    use super::*;
    use serde_json::json;

    #[test]
    fn each_command_writes_the_inputs_that_we_pinned_for_it() {
        for (command, pin) in
            [("quiet-band-inputs", quiet::INPUT), ("repeated-gradient-inputs", repeat::INPUT)]
        {
            let (bytes, named) = generated(command).unwrap();
            assert_eq!((digest(&bytes).as_str(), named), (pin, pin), "{command}");
        }
    }

    #[test]
    fn seven_archived_quiet_band_runs_cover_the_matrix() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("verification/quiet-bands-0.9.5");
        let data = super::super::pinned(
            &dir.join("sweep.json"),
            "a2ceddb9619f30202102566a6ee511e1382cb6e8b89a3272ee69ae0f7101e9cf",
            32 << 10,
        ).unwrap();
        let index: Index = serde_json::from_slice(&data).unwrap();
        let mut coverage = Coverage::new();
        replay_records(&dir, &index, false, &[], &mut coverage).unwrap();
        coverage.complete().unwrap();
        assert_eq!(coverage.seen.len(), 7);
    }

    #[test]
    fn real_loader_observation_does_not_cover_the_matrix() {
        let mut bundle = Bundle::new();
        bundle.add(
            "A100-40GB.json",
            include_bytes!("../../verification/gpu-loader-0.9.4-a100.json"),
        );
        bundle.use_documented_index();
        let mut coverage = Coverage::new();
        replay_records(&bundle.dir, &bundle.index, true, &[], &mut coverage).unwrap();
        assert_eq!(coverage.warnings.len(), 1);
        assert!(matches!(coverage.complete(),Err(Blocked(reason)) if reason.contains("T4")));
    }

    // This synthetic bundle exercises the reader. It is never run evidence.
    fn synthetic() -> Bundle {
        synthetic_with_wheel(&super::super::capabilities::fixture(|_| {}))
    }

    fn synthetic_with_wheel(wheel: &[u8]) -> Bundle {
        let mut bundle = Bundle::new();
        std::fs::write(bundle.dir.join("wheel"), wheel).unwrap();
        bundle.index.wheel_sha256 = digest(wheel);
        bundle.index.observer_commit = Some(quiet::OBSERVER.into());
        bundle.index.gradient_observer_commit = Some(gradient::OBSERVER.into());
        let similarity = gpu_loader::similarity_kernels(wheel);
        for cell in Coverage::new().policy.cells {
            let raw = gpu_loader::fixture(&bundle.index.wheel_sha256);
            let mut raw = gpu_loader::with_similarity(raw, &similarity);
            raw["quiet_bands"] = quiet::fixture();
            raw["gpu_name"] = json!(cell.names[0]);
            raw["compute_capability"] = json!(
                cell.cc
                    .split('.')
                    .map(|n| n.parse::<u16>().unwrap())
                    .collect::<Vec<_>>()
            );
            for (i, module) in raw["modules"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                module["sha256"] = json!(digest(format!("{}-{i}", cell.sku).as_bytes()));
            }
            bundle.add(
                &format!("{}.gradient.json", cell.sku),
                &serde_json::to_vec(&gradient::fixture(&raw, &cell.sku)).unwrap(),
            );
            bundle.add(
                &format!("{}.repeated-gradient.json", cell.sku),
                &serde_json::to_vec(&repeat::fixture(&raw)).unwrap(),
            );
            bundle.add(
                &format!("{}.transformed-gradient.json", cell.sku),
                &serde_json::to_vec(&transform::fixture(&raw)).unwrap(),
            );
            bundle.add(
                &format!("{}.json", cell.sku),
                &serde_json::to_vec(&raw).unwrap(),
            );
        }
        bundle
    }

    #[test]
    fn observations_cannot_authorize_a_release() {
        let mut bundle = synthetic();
        let mut args = bundle.args();
        assert!(matches!(run(&args),Err(Blocked(s)) if s.contains("driver-580")));
        let missing = synthetic_with_wheel(b"synthetic wheel");
        assert_eq!(
            run(&missing.args()),
            Err(Blocked("invalid GPU wheel".into()))
        );
        args.push("--observations-only".into());
        run(&args).unwrap();
        bundle.index.files.retain(|name, _| !name.starts_with("B300."));
        let mut args = bundle.args();
        args.push("--observations-only".into());
        run(&args).unwrap();
        bundle.index.files.retain(|name, _| !name.starts_with("H200."));
        assert_eq!(
            run(&bundle.args()),
            Err(Blocked("missing GPU observations: H200".into()))
        );
        bundle.index.observer_commit = Some("f".repeat(40));
        assert!(matches!(run(&bundle.args()),Err(Blocked(s)) if s.contains("observer")));
    }

    /// The synthetic wheel declares both kernels of the similarity module, so every record
    /// needs a third module that holds them.
    #[test]
    fn a_record_must_load_the_similarity_kernels_that_the_wheel_declares() {
        let mut bundle = synthetic();
        only_observations(&bundle).unwrap();
        let original = bundle.index.attachment(&bundle.dir, "T4.json").unwrap();
        assert_eq!(original["modules"][2]["names"], json!(["trailing_sum", "repeat_sum"]));
        let mut missing = original.clone();
        missing["modules"].as_array_mut().unwrap().pop();
        let mut older = original.clone();
        older["modules"][2]["names"] = json!(["trailing_sum"]);
        for raw in [missing, older] {
            bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
            let refused = Err(Blocked("invalid T4 GPU loader evidence".into()));
            assert_eq!(only_observations(&bundle), refused);
        }
        // A binary of the third module must be native and belong to one architecture.
        let mut raw = original.clone();
        raw["modules"][2]["artifact_format"] = json!("ptx");
        bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
        assert_eq!(only_observations(&bundle), Err(Failed("T4 missing native binary".into())));
        let mut raw = original;
        let other = bundle.index.attachment(&bundle.dir, "H200.json").unwrap();
        raw["modules"][2]["sha256"] = other["modules"][2]["sha256"].clone();
        bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
        assert!(matches!(only_observations(&bundle), Err(Blocked(s)) if s.contains("repeats a binary")));
    }

    #[test]
    fn quiet_band_evidence_is_mandatory_even_with_a_valid_loader() {
        let mut bundle = synthetic();
        let original = bundle.index.attachment(&bundle.dir, "T4.json").unwrap();
        let mut args = bundle.args();
        args.push("--observations-only".into());
        run(&args).unwrap();
        for (field, value, missing) in [
            ("/quiet_bands", Value::Null, true),
            ("/quiet_bands/input_sha256", json!("changed"), true),
            ("/quiet_bands/observer_sha256", json!("changed"), true),
            ("/quiet_bands/auto/single", json!([0.]), true),
            ("/quiet_bands/cpu/channels/0/0", json!(1e-10), false),
            ("/quiet_bands/fused/reversed_batch/1", json!(0.), false),
            ("/quiet_bands/cuda/single/5", json!(0.), false),
        ] {
            let mut raw = original.clone();
            *raw.pointer_mut(field).unwrap() = value;
            bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
            let result = run(&bundle.args());
            if missing {
                assert!(matches!(result, Err(Blocked(ref msg)) if msg.contains("quiet-band")), "{field}");
            } else {
                assert!(matches!(result, Err(Failed(_))), "{field}");
            }
        }
        // The key itself absent, as opposed to present and null.
        let mut raw = original.clone();
        raw.as_object_mut().unwrap().remove("quiet_bands").unwrap();
        bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
        assert_eq!(
            run(&bundle.args()),
            Err(Blocked("missing T4 quiet-band scores".into()))
        );
        bundle.add("T4.json", &serde_json::to_vec(&original).unwrap());
        // Restore the index on disk and require the original digest.
        assert_eq!(bundle.args(), args[..3]);
        run(&args).unwrap();
    }

    #[test]
    fn even_advisory_devices_must_show_real_native_execution() {
        for (field, value) in [
            ("/calls/auto/completed/walk", json!(0)),
            ("/fused_executed/frontend", json!(0)),
            ("/modules/0/artifact_format", json!("ptx")),
            ("/gpu_name", json!("NVIDIA B200")),
            ("/compute_capability", json!([10, 0])),
        ] {
            let mut bundle = synthetic();
            let mut raw = bundle.index.attachment(&bundle.dir, "B300.json").unwrap();
            *raw.pointer_mut(field).unwrap() = value;
            bundle.add("B300.json", &serde_json::to_vec(&raw).unwrap());
            assert!(matches!(run(&bundle.args()), Err(Failed(_))), "{field}");
        }
    }

    fn only_observations(bundle: &Bundle) -> Check<()> {
        let mut args = bundle.args();
        args.push("--observations-only".into());
        run(&args)
    }

    #[test]
    fn a_wheel_with_gradient_kernels_owes_evidence_that_they_ran() {
        let complete = synthetic();
        only_observations(&complete).unwrap();
        // The forward evidence alone was once enough for this wheel.
        let mut bundle = synthetic();
        bundle.index.files.retain(|name, _| !name.contains("gradient"));
        assert_eq!(
            only_observations(&bundle),
            Err(Blocked("missing T4.gradient.json".into()))
        );
        bundle.index.gradient_observer_commit = None;
        assert!(matches!(only_observations(&bundle), Err(Blocked(s)) if s.contains("gradient observer")));
        // One architecture without it, and one with nothing else.
        for name in [
            "B200.gradient.json",
            "B200.repeated-gradient.json",
            "B200.transformed-gradient.json",
            "B200.json",
        ] {
            let mut bundle = synthetic();
            bundle.index.files.remove(name);
            assert_eq!(only_observations(&bundle), Err(Blocked(format!("missing {name}"))));
        }
        // The sweep reads the record that repeats the gradient, not only its name.
        let mut bundle = synthetic();
        let name = "A10.repeated-gradient.json";
        let mut raw = bundle.index.attachment(&bundle.dir, name).unwrap();
        raw["calls"][9]["gradients_sha256"][0] = json!("0".repeat(64));
        bundle.add(name, &serde_json::to_vec(&raw).unwrap());
        assert!(matches!(only_observations(&bundle), Err(Failed(s)) if s.contains("A10")));
        // It also reads the record of the transforms.
        let mut bundle = synthetic();
        let name = "A10.transformed-gradient.json";
        let mut raw = bundle.index.attachment(&bundle.dir, name).unwrap();
        raw["transforms"]["vjp"]["value"] = json!(0.0);
        bundle.add(name, &serde_json::to_vec(&raw).unwrap());
        assert!(matches!(only_observations(&bundle), Err(Failed(s)) if s.contains("vjp")));
    }

    #[test]
    fn only_wheels_named_by_digest_owe_no_gradient_evidence() {
        let forward = "__global__ void fir( __global__ void resonate( __global__ void bank( \
                       nvrtcCompileProgram(";
        // The loader looks like 0.9.5 and the gradient kernels sit in another module.
        for module in ["_cuda_gradient.py", "_filterbank.py", "gradient/__init__.py"] {
            let mut bundle = synthetic_with_wheel(&super::super::capabilities::fixture(|files| {
                files.insert("torchzimtohrli/_cuda_fused.py".into(), forward.into());
                files.insert(
                    format!("torchzimtohrli/{module}"),
                    "from cuda.bindings import nvrtc\n__global__ void resonate_adjoint( \
                     __global__ void bank_adjoint("
                        .into(),
                );
            }));
            bundle.index.files.retain(|name, _| !name.contains("gradient"));
            assert_eq!(
                only_observations(&bundle),
                Err(Blocked("missing T4.gradient.json".into())),
                "{module}"
            );
            bundle.index.gradient_observer_commit = None;
            assert!(matches!(only_observations(&bundle), Err(Blocked(s)) if s.contains("observer")));
        }
        // The archived rehearsal is exempt, and an exempt wheel takes no gradient evidence.
        let rehearsal = include_str!("../../verification/quiet-bands-0.9.5/sweep.json");
        let index: Index = serde_json::from_str(rehearsal).unwrap();
        assert!(gradient::EXEMPT.contains(&index.wheel_sha256.as_str()));
        let mut bundle = synthetic();
        let replayed = |bundle: &Bundle| {
            let similarity = ["trailing_sum", "repeat_sum"];
            replay_records(&bundle.dir, &bundle.index, false, &similarity, &mut Coverage::new())
        };
        assert!(matches!(replayed(&bundle), Err(Blocked(s)) if s.contains("unexpected")));
        bundle.index.gradient_observer_commit = None;
        assert!(matches!(replayed(&bundle), Err(Blocked(s)) if s.contains("attachment")));
        bundle.index.files.retain(|name, _| !name.contains("gradient"));
        replayed(&bundle).unwrap();
    }

    #[test]
    fn planted_gradient_mistakes_are_rejected() {
        let mut bundle = synthetic();
        let name = "RTX-PRO-6000.gradient.json";
        let original = bundle.index.attachment(&bundle.dir, name).unwrap();
        let other = bundle.index.attachment(&bundle.dir, "B200.gradient.json").unwrap();
        // The longest case, wrong by a uniform 0.05%.
        let longest = "/report/cases/3/plain/gradient";
        let scaled: Vec<f64> = original.pointer(longest).unwrap().as_array().unwrap()
            .iter().map(|g| g.as_f64().unwrap() * 1.0005).collect();
        // The second lane, wrong in the same way or a copy of the first.
        let second = "/second_lane/3/plain/gradient";
        let scaled_second: Vec<f64> = original.pointer(second).unwrap().as_array().unwrap()
            .iter().map(|g| g.as_f64().unwrap() * 1.0005).collect();
        for (field, value, blocked) in [
            (second, json!(scaled_second), false),
            (second, original.pointer(longest).unwrap().clone(), false),
            ("/second_lane/0/checkpointed/gradient", json!([0.0]), false),
            ("/second_lane/1/plain/nodes", json!(["_ResonateBackward"]), false),
            ("/second_lane", json!([]), false),
            ("/driver_version", json!([0, 0]), true),
            ("/cuda", json!("unknown"), true),
            ("/modules/0/sha256", json!("bad"), true),
            // The hand-written node fell back to recorded operations.
            ("/launches/2/bank_adjoint", json!(0), false),
            ("/launches/0/resonate_adjoint", json!(0), false),
            ("/launches/3/fir", json!(2), false),
            ("/launches", json!([]), true),
            ("/modules/0/artifact_format", json!("ptx"), false),
            ("/modules/0/names", json!(["bank_adjoint"]), false),
            ("/modules/0/sha256", other["modules"][0]["sha256"].clone(), true),
            ("/modules/1/sha256", other["modules"][1]["sha256"].clone(), true),
            ("/modules/1/sha256", original["modules"][0]["sha256"].clone(), true),
            (longest, json!(scaled), false),
            ("/report/cases/1/plain/nodes", json!(["_ResonateBackward"]), false),
            ("/report/device", json!("cpu"), true),
            ("/report/device", json!("NVIDIA B200"), true),
            ("/report/input_sha256", json!("0".repeat(64)), true),
            ("/compute_capability", json!([10, 0]), true),
            ("/wheel_sha256", json!("0".repeat(64)), true),
            ("/observers_sha256/gpu_loader.py", json!("0".repeat(64)), true),
            ("/schema", json!("torchzimtohrli-gpu-gradient-v0"), true),
        ] {
            let mut raw = original.clone();
            *raw.pointer_mut(field).unwrap() = value;
            bundle.add(name, &serde_json::to_vec(&raw).unwrap());
            let result = only_observations(&bundle);
            let expected = match &result {
                Err(Blocked(reason)) => blocked && reason.contains("gradient"),
                Err(Failed(_)) => !blocked,
                Ok(()) => false,
            };
            assert!(expected, "{field}: {result:?}");
        }
        bundle.index.gradient_observer_commit = Some("f".repeat(40));
        assert!(matches!(only_observations(&bundle), Err(Blocked(s)) if s.contains("stale")));
        bundle.index.gradient_observer_commit = Some(gradient::OBSERVER.into());
        bundle.add(name, &serde_json::to_vec(&original).unwrap());
        only_observations(&bundle).unwrap();
    }
}
