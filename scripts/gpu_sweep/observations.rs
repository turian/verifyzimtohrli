use super::super::{Status, gpu_loader};
use super::{Blocked, Check, Coverage, Failed, Index, Path, Value, quiet};
use verifyzimtohrli::json::parse_unique_value;

pub(super) const PRODUCT: &str = "torchzimtohrli";
pub(super) const LIMIT: &str =
    "Loader calls establish execution, not reference parity or the driver package.";

pub(super) fn unique(bytes: &[u8]) -> Option<Value> {
    parse_unique_value(bytes).ok()
}

pub(super) fn replay(dir: &Path, index: &Index, coverage: &mut Coverage) -> Check<()> {
    // Keep the original single-device example readable. It cannot cover the matrix.
    let historical = index.files.len() == 1
        && index.files.get("A100-40GB.json").map(String::as_str)
            == Some("370280cc469ce21546b3fd680e73455953dd200912f78c80f03d07b50bf69c05")
        && index.observer_commit.as_deref() == Some(gpu_loader::OBSERVER);
    if !historical && index.observer_commit.as_deref() != Some(quiet::OBSERVER) {
        return Err(Blocked("missing or stale GPU loader observer".into()));
    }
    if index.files.keys().any(|name| {
        !coverage
            .policy
            .cells
            .iter()
            .any(|c| name == &format!("{}.json", c.sku))
    }) {
        return Err(Blocked("unexpected GPU evidence attachment".into()));
    }
    let mut binaries = std::collections::BTreeSet::new();
    for sku in index.files.keys() {
        let mut raw = index.attachment(dir, sku)?;
        let requested = sku.trim_end_matches(".json");
        if !historical {
            let scores = raw.as_object_mut().and_then(|map| map.remove("quiet_bands"))
                .ok_or_else(|| Blocked(format!("missing {requested} quiet-band scores")))?;
            quiet::check(scores, requested)?;
        }
        match gpu_loader::verify(raw.clone(), &index.wheel_sha256) {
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
        let cc = &raw["compute_capability"];
        coverage.record(
            requested,
            raw["gpu_name"].as_str().unwrap(),
            &format!("{}.{}", cc[0], cc[1]),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Coverage, digest, run, tests::Bundle};
    use super::*;
    use serde_json::json;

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
        replay(&dir, &index, &mut coverage).unwrap();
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
        replay(&bundle.dir, &bundle.index, &mut coverage).unwrap();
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
        for cell in Coverage::new().policy.cells {
            let mut raw = gpu_loader::fixture(&bundle.index.wheel_sha256);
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
        bundle.index.files.remove("B300.json");
        let mut args = bundle.args();
        args.push("--observations-only".into());
        run(&args).unwrap();
        bundle.index.files.remove("H200.json");
        assert_eq!(
            run(&bundle.args()),
            Err(Blocked("missing GPU observations: H200".into()))
        );
        bundle.index.observer_commit = Some("f".repeat(40));
        assert!(matches!(run(&bundle.args()),Err(Blocked(s)) if s.contains("observer")));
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
}
