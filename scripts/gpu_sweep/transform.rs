//! Require scores of plain CUDA tensors to work inside `torch.func` transforms.
//!
//! `torch.func.grad` and its relatives wrap every tensor made inside them, and a wrapper has
//! no memory for a kernel to read. The published 0.9.7 raises there and must fail here. A
//! wrapper can also hide that the score depends on a variable outside the transform. A repair
//! that runs the kernels on unwrapped tensors then returns the right score with a zero
//! gradient, so we check that gradient as well.
//!
//! `torch.func.functionalize` wraps its function's arguments and every tensor made from numbers.
//! There the published 0.9.7 hands a kernel a null pointer, which ends all CUDA work in the process.
use super::gradient::{LOADER, Origin};
use super::{Blocked, Check, Failed, Value, repeat};
use serde::Deserialize;
use std::collections::BTreeMap;

const SOURCES: [(&str, &str); 2] = [
    LOADER,
    (
        "observe_transformed_gradient.py",
        "c21cb3759c798801843b2a61a818b2f49d9ab02ffc5dda74039e6368456ee397",
    ),
];
const TRANSFORMS: [&str; 6] = ["grad", "hessian", "jacfwd", "jacrev", "jvp", "vjp"];
/// Ways to reach the gradient that an inner transform hides.
const OUTER: [&str; 2] = ["backward", "grad"];
/// The relative error that torchzimtohrli allows between two routes on one GPU.
const RELATIVE: f64 = 1e-5;
const REFUSAL: &str = "RuntimeError: cuda_fused cannot run inside torch.func transforms";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    wheel_sha256: String,
    observers_sha256: BTreeMap<String, String>,
    python: String,
    torch: String,
    cuda: String,
    cuda_bindings: String,
    gpu_name: String,
    compute_capability: [u16; 2],
    driver_version: [u16; 2],
    nvrtc_version: [u16; 2],
    input_sha256: String,
    /// The ordinary call, outside any transform, and the kernels it finished.
    score: f64,
    completed: BTreeMap<String, u32>,
    /// The derivative of y times the score, which is the score.
    transforms: BTreeMap<String, Outcome>,
    explicit_kernels: Outcome,
    /// y times the score inside `functionalize`, with y = 1. The observer runs it last.
    functionalize: Outcome,
    recorded_gradient_norm: f64,
    outer_gradient_errors: BTreeMap<String, Outcome>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    value: Option<f64>,
    error: Option<String>,
}

impl Outcome {
    /// The observer returns a value or an error, never both.
    fn read(&self) -> Option<Result<f64, &str>> {
        match (self.value, &self.error) {
            (Some(value), None) => Some(Ok(value)),
            (None, Some(error)) => Some(Err(error)),
            _ => None,
        }
    }
}

/// Check one record. `loader` is the checked loader record of the same request.
pub(super) fn check(raw: Value, loader: &Value, wheel: &str, sku: &str) -> Check<()> {
    let blocked = |reason: &str| Err(Blocked(format!("{sku} transformed gradient {reason}")));
    let r: Record = match verifyzimtohrli::json::record_from_value(raw) {
        Ok(record) => record,
        Err(e) => return blocked(&format!("record: {e}")),
    };
    if r.schema != "torchzimtohrli-transformed-gradient-v2" {
        return blocked("observer changed");
    }
    Origin {
        observers: &r.observers_sha256,
        wheel: &r.wheel_sha256,
        versions: [&r.python, &r.cuda, &r.cuda_bindings, &r.torch],
        driver: r.driver_version,
        nvrtc: r.nvrtc_version,
        device: &r.gpu_name,
        compute_capability: r.compute_capability,
    }
    .check(
        &SOURCES,
        loader,
        wheel,
        &format!("{sku} transformed gradient"),
    )?;
    if r.input_sha256 != repeat::INPUT {
        return blocked("inputs changed");
    }
    // Where the kernels do not run at all, the defect cannot show.
    if r.completed.get("bank") != Some(&1) {
        return blocked("ordinary call did not run the kernels");
    }
    if r.score <= 0.0 || r.recorded_gradient_norm <= 0.0 {
        return blocked("inputs give no score or no gradient");
    }
    if !r.transforms.keys().eq(TRANSFORMS) || !r.outer_gradient_errors.keys().eq(OUTER) {
        return blocked("case inventory");
    }
    let outcomes = r
        .transforms
        .values()
        .chain(r.outer_gradient_errors.values());
    if outcomes
        .chain([&r.explicit_kernels, &r.functionalize])
        .any(|o| o.read().is_none())
    {
        return blocked("outcome is neither a value nor an error");
    }
    // The kernels and PyTorch's operations give the same score bits.
    let functionalize = "functionalize".to_owned();
    for (name, seen) in r
        .transforms
        .iter()
        .chain([(&functionalize, &r.functionalize)])
    {
        if seen.read() != Some(Ok(r.score)) {
            return Err(Failed(format!("{sku} score inside {name}: {seen:?}")));
        }
    }
    let right = match r.explicit_kernels.read() {
        Some(Ok(value)) => value == r.score,
        Some(Err(error)) => error.starts_with(REFUSAL),
        None => false,
    };
    if !right {
        return Err(Failed(format!(
            "{sku} explicit kernels inside grad: {:?}",
            r.explicit_kernels
        )));
    }
    for (name, seen) in &r.outer_gradient_errors {
        let close = |e| (0.0..=RELATIVE * r.recorded_gradient_norm).contains(&e);
        if !matches!(seen.read(), Some(Ok(e)) if close(e)) {
            return Err(Failed(format!(
                "{sku} outer gradient by {name}: {seen:?} against a norm of {}",
                r.recorded_gradient_norm
            )));
        }
    }
    Ok(())
}

/// The measured T4 record, relabelled to agree with a loader record. It is never run evidence.
#[cfg(test)]
pub(super) fn fixture(loader: &Value) -> Value {
    let mut raw = tests::record(tests::FIXED_T4);
    for field in ["wheel_sha256", "gpu_name", "compute_capability"] {
        raw[field] = loader[field].clone();
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::super::super::digest;
    use super::*;
    use serde_json::json;

    const PUBLISHED: &str = "cbe9ffe0d3a02781f2e226022a6a08eaa4aa5f28831eb0162704c963d03f337d";
    /// Built from torchzimtohrli d525daa569314bd18164d5aba6ca68ac88eca607.
    const FIXED: &str = "29b8052f926bd751456985a851a8a53439daf264588a3e45fb8af85afd7f6020";
    pub(super) const FIXED_T4: &[u8] =
        include_bytes!("../../verification/transformed-gradient/fixed-t4.json");

    pub(super) fn record(bytes: &[u8]) -> Value {
        verifyzimtohrli::json::parse_unique_value(bytes).unwrap()
    }

    fn t4() -> Value {
        json!({"gpu_name": "Tesla T4", "compute_capability": [7, 5]})
    }

    /// The four records are real runs of the pinned observer. The published 0.9.7 wheel
    /// has the defect, so this is where we require its known failure.
    #[test]
    fn the_published_0_9_7_wheel_fails_and_the_fix_passes() {
        let a100 = json!({"gpu_name": "NVIDIA A100-SXM4-40GB", "compute_capability": [8, 0]});
        for (bytes, pin, loader) in [
            (
                include_bytes!("../../verification/transformed-gradient/published-0.9.7-t4.json")
                    .as_slice(),
                "64876b6c84dac419a9c6e25689ee3cb9e5ef58b5a0c9b79707a91f99d59298f2",
                t4(),
            ),
            (
                include_bytes!("../../verification/transformed-gradient/published-0.9.7-a100.json")
                    .as_slice(),
                "48ff06dc57c7a4424f473085da9150dd315ca60dd9601ae4b21a86183cc9228a",
                a100.clone(),
            ),
        ] {
            assert_eq!(digest(bytes), pin);
            let result = check(record(bytes), &loader, PUBLISHED, "test");
            assert!(
                matches!(&result, Err(Failed(s)) if s.starts_with("test score inside grad")
                    && s.contains("doesn't have storage")),
                "{result:?}"
            );
            // A wheel that repairs only the other transforms must still fail.
            let mut partial = record(FIXED_T4);
            partial["functionalize"] = record(bytes)["functionalize"].clone();
            let result = check(partial, &t4(), FIXED, "test");
            assert!(
                matches!(&result, Err(Failed(s)) if s.starts_with("test score inside functionalize")
                    && s.contains("illegal memory access")),
                "{result:?}"
            );
        }
        for (bytes, pin, loader) in [
            (
                FIXED_T4,
                "3cbe7c34aecc430ee75d48f26fe7dbffb5bcaffbb8c081281d35c4bb4b00f941",
                t4(),
            ),
            (
                include_bytes!("../../verification/transformed-gradient/fixed-a100.json")
                    .as_slice(),
                "ea9775cbff7c70473ce8ae10b9b7d3992735157543c1ea53e441580a09c45040",
                a100,
            ),
        ] {
            assert_eq!(digest(bytes), pin);
            check(record(bytes), &loader, FIXED, "test").unwrap();
        }
    }

    #[test]
    fn planted_transform_mistakes_are_rejected() {
        let original = record(FIXED_T4);
        let score = original["score"].as_f64().unwrap();
        let norm = original["recorded_gradient_norm"].clone();
        let storage =
            "RuntimeError: Cannot access data pointer of Tensor that doesn't have storage";
        let mut fewer = original["transforms"].clone();
        fewer.as_object_mut().unwrap().remove("jvp");
        for (field, value, blocked) in [
            // Unwrapped kernels lose the outer gradient: the error is then the whole gradient.
            ("/outer_gradient_errors/grad/value", norm.clone(), false),
            ("/outer_gradient_errors/backward/value", norm, false),
            (
                "/outer_gradient_errors/grad",
                json!({"value": null, "error": storage}),
                false,
            ),
            ("/transforms/jvp/value", json!(0.0), false),
            (
                "/transforms/jacfwd/value",
                json!(score * (1.0 + 1e-6)),
                false,
            ),
            (
                "/transforms/vjp",
                json!({"value": null, "error": storage}),
                false,
            ),
            ("/functionalize/value", json!(0.0), false),
            ("/functionalize/value", json!(score * (1.0 + 1e-6)), false),
            (
                "/functionalize",
                json!({"value": null, "error": storage}),
                false,
            ),
            ("/functionalize/value", Value::Null, true),
            ("/explicit_kernels/error", json!(storage), false),
            (
                "/explicit_kernels",
                json!({"value": 0.0, "error": null}),
                false,
            ),
            ("/transforms/grad/value", Value::Null, true),
            ("/transforms", fewer, true),
            ("/outer_gradient_errors", json!({}), true),
            ("/completed", json!({}), true),
            ("/score", json!(0.0), true),
            ("/recorded_gradient_norm", json!(0.0), true),
            ("/input_sha256", json!("0".repeat(64)), true),
            ("/wheel_sha256", json!(PUBLISHED), true),
            ("/gpu_name", json!("NVIDIA A10"), true),
            ("/torch", json!("unknown"), true),
            ("/observers_sha256", json!({}), true),
            (
                "/schema",
                json!("torchzimtohrli-transformed-gradient-v0"),
                true,
            ),
        ] {
            let mut raw = original.clone();
            *raw.pointer_mut(field).unwrap() = value;
            let result = check(raw, &t4(), FIXED, "test");
            let expected = match &result {
                Err(Blocked(_)) => blocked,
                Err(Failed(_)) => !blocked,
                Ok(()) => false,
            };
            assert!(expected, "{field}: {result:?}");
        }
        // A later release may run the kernels there, if it returns the right score.
        let mut supported = original.clone();
        supported["explicit_kernels"] = json!({"value": score, "error": null});
        check(supported, &t4(), FIXED, "test").unwrap();
        check(original, &t4(), FIXED, "test").unwrap();
    }
}
