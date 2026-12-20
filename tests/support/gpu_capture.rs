//! Exact environment of the paired 0.9.3 captures. Neither archive recorded its
//! observer, so neither can stand in for a new installed-wheel loader probe.
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ReceiptPins {
    pub(super) torchzimtohrli_version: String,
    pub(super) torchzimtohrli_commit: String,
    pub(super) wheel_sha256: String,
    pub(super) torch: String,
    pub(super) cuda: String,
    pub(super) cuda_driver: String,
    pub(super) cuda_bindings: String,
    pub(super) python: String,
    pub(super) torchmetrics: String,
    pub(super) container_image: String,
    pub(super) modal_app_id: String,
    pub(super) modal_sandbox_id: String,
    pub(super) gpu_spec: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct GpuInfo {
    pub(super) index: usize,
    pub(super) name: String,
    pub(super) uuid: String,
    pub(super) compute_capability: String,
    pub(super) total_memory_bytes: u64,
    pub(super) multi_processor_count: u32,
}

pub(super) fn verify(pins: &ReceiptPins, gpus: &[GpuInfo]) -> Result<(), String> {
    const IMAGE: &str =
        "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44";
    for (field, actual, expected) in [
        ("torch", pins.torch.as_str(), "2.14.1+cu130"),
        ("cuda", &pins.cuda, "13.0"),
        ("cuda_driver", &pins.cuda_driver, "620.70.10"),
        ("cuda_bindings", &pins.cuda_bindings, "13.3.1"),
        ("python", &pins.python, "3.12.3"),
        ("torchmetrics", &pins.torchmetrics, "1.9.0"),
        ("container_image", &pins.container_image, IMAGE),
        (
            "modal_app_id",
            &pins.modal_app_id,
            "ap-JTOH1GqK32YjcPHvawWsOf",
        ),
        (
            "modal_sandbox_id",
            &pins.modal_sandbox_id,
            "sb-mcAwrwnCLrkHJwtAHSl2YK",
        ),
        ("gpu_spec", &pins.gpu_spec, "L4:2"),
    ] {
        if actual != expected {
            return Err(format!(
                "pins.{field} mismatch: expected {expected}, observed {actual}"
            ));
        }
    }
    let uuids = [
        "GPU-d586ae03-d35b-d001-1b4d-f52f50819a60",
        "GPU-422ef1ec-494a-6968-724d-f0dfd2609d71",
    ];
    if gpus.len() != uuids.len() {
        return Err(format!(
            "expected exactly two GPUs, observed {}",
            gpus.len()
        ));
    }
    if gpus[0].uuid == gpus[1].uuid {
        return Err("duplicate GPU UUID".into());
    }
    for (index, (gpu, uuid)) in gpus.iter().zip(uuids).enumerate() {
        if gpu.index != index
            || gpu.uuid != uuid
            || gpu.name != "NVIDIA L4"
            || gpu.compute_capability != "8.9"
            || gpu.total_memory_bytes != 23_712_694_272
            || gpu.multi_processor_count != 58
        {
            return Err(format!(
                "GPU {index} differs from the pinned L4 observation: {gpu:?}"
            ));
        }
    }
    Ok(())
}

// Feed each alteration back through the corresponding typed receipt reader.
// Each replacement is well-formed, including the tag object in the commit slot.
pub(super) fn controls(bytes: &[u8], check: impl Fn(Value) -> Result<(), String>) {
    let original: Value = serde_json::from_slice(bytes).unwrap();
    check(original.clone()).unwrap();
    for (field, replacement) in [
        (
            "torchzimtohrli_commit",
            "d8020826da8e4003428260d2aee64d869eaf7151",
        ),
        ("torch", "2.14.0+cu130"),
        ("cuda", "13.1"),
        ("cuda_driver", "620.70.11"),
        ("cuda_bindings", "13.3.0"),
        ("python", "3.12.4"),
        ("torchmetrics", "1.9.1"),
        (
            "container_image",
            "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf45",
        ),
        ("modal_app_id", "ap-JTOH1GqK32YjcPHvawWsOg"),
        ("modal_sandbox_id", "sb-mcAwrwnCLrkHJwtAHSl2YL"),
        ("gpu_spec", "L40S:2"),
    ] {
        let mut altered = original.clone();
        altered["pins"][field] = json!(replacement);
        assert!(check(altered).unwrap_err().contains(field), "{field}");
    }
    for i in 0..2 {
        for (field, replacement) in [
            ("name", json!("NVIDIA L40S")),
            ("compute_capability", json!("9.0")),
            ("uuid", json!("GPU-422ef1ec-494a-6968-724d-f0dfd2609d72")),
            ("index", json!(1 - i)),
            ("total_memory_bytes", json!(23_712_694_273_u64)),
            ("multi_processor_count", json!(59)),
        ] {
            let mut altered = original.clone();
            altered["gpus"][i][field] = replacement;
            assert!(
                check(altered).unwrap_err().contains(&format!("GPU {i}")),
                "{field}"
            );
        }
    }
}
