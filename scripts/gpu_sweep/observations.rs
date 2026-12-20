use super::super::{Status, gpu_loader};
use super::{Blocked, Check, Coverage, Failed, Index, Path, Value};
use verifyzimtohrli::json::parse_unique_value;

pub(super) const PRODUCT: &str = "torchzimtohrli";
pub(super) const LIMIT: &str =
    "Loader calls establish execution, not reference parity or the driver package.";

pub(super) fn unique(bytes: &[u8]) -> Option<Value> {
    parse_unique_value(bytes).ok()
}

pub(super) fn replay(dir: &Path, index: &Index, coverage: &mut Coverage) -> Check<()> {
    if index.observer_commit.as_deref() != Some(gpu_loader::OBSERVER) {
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
        let raw = index.attachment(dir, sku)?;
        let requested = sku.trim_end_matches(".json");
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
        bundle.index.observer_commit = Some(gpu_loader::OBSERVER.into());
        for cell in Coverage::new().policy.cells {
            let mut raw = gpu_loader::fixture(&bundle.index.wheel_sha256);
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
