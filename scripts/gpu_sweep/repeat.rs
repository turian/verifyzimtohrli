//! Require identical default gradient calls to return identical bits on each architecture.
//!
//! An alignment path can visit one frame several times. The backward of PyTorch's `gather`
//! adds those visits with atomic operations, in any order, so from three visits the rounding
//! can differ between calls. `repeat_sum` adds them in path order. We exempt no wheel that
//! ships gradient kernels: the published 0.9.6 lacks `repeat_sum` and must fail here.
use super::gradient::{LOADER, Origin};
use super::{Blocked, Check, Failed, Value};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

const SOURCES: [(&str, &str); 2] = [
    LOADER,
    (
        "observe_repeated_gradient.py",
        "de611faf9c3469816276de2d22ef57a9d34e5b89872fc50423c6243436be4a99",
    ),
];
pub(super) const INPUT: &str = "a0925835a4305a5d62823948e4a6dcc236f15e404dae4ab25eed45a67d169638";
const CALLS: usize = 16;
/// Two visits add to the same bits in either order.
const VISITS: u32 = 3;

/// White noise that decays at two rates, reference first, so that the path must revisit
/// frames. The factors are exp(-20/48000) and exp(-60/48000). We multiply them
/// repeatedly, because a library exponential may round differently elsewhere.
pub(super) fn pair() -> Vec<u8> {
    const SAMPLES: usize = 16_384;
    let noise = verifyzimtohrli::gradient::seeded_direction(2 * SAMPLES, 1);
    let mut bytes = Vec::with_capacity(8 * SAMPLES);
    for (lane, factor) in noise
        .chunks(SAMPLES)
        .zip([0.9995834201268338, 0.9987507809245809])
    {
        let mut level = 1.0_f64;
        for sign in lane {
            bytes.extend((sign * level as f32).to_le_bytes());
            level *= factor;
        }
    }
    bytes
}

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
    deterministic_algorithms: bool,
    input_sha256: String,
    calls: Vec<Call>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    /// Of the reference and the estimate, like the visits.
    gradients_sha256: [String; 2],
    /// The most often that this call's own path visits one frame.
    most_visits: [u32; 2],
    completed: BTreeMap<String, u32>,
}

/// Check one record. `loader` is the checked loader record of the same request.
pub(super) fn check(raw: Value, loader: &Value, wheel: &str, sku: &str) -> Check<()> {
    let blocked = |reason: &str| Err(Blocked(format!("{sku} repeated gradient {reason}")));
    let r: Record = match verifyzimtohrli::json::record_from_value(raw) {
        Ok(record) => record,
        Err(e) => return blocked(&format!("record: {e}")),
    };
    if r.schema != "torchzimtohrli-repeated-gradient-v1" {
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
    .check(&SOURCES, loader, wheel, &format!("{sku} repeated gradient"))?;
    if r.input_sha256 != INPUT {
        return blocked("inputs changed");
    }
    if r.deterministic_algorithms {
        return blocked("record does not use PyTorch's default settings");
    }
    if r.calls.len() != CALLS {
        return blocked(&format!("record has {} calls", r.calls.len()));
    }
    // Without a third visit, the order of additions cannot show.
    if r.calls
        .iter()
        .any(|c| c.most_visits.iter().all(|&n| n < VISITS))
    {
        return blocked("path visits no frame three times");
    }
    if !r
        .calls
        .iter()
        .flat_map(|c| &c.gradients_sha256)
        .all(|d| super::super::super::devbox_receipt::is_sha256(d))
    {
        return blocked("digest is malformed");
    }
    let distinct = r
        .calls
        .iter()
        .map(|c| &c.gradients_sha256)
        .collect::<BTreeSet<_>>()
        .len();
    if distinct != 1 {
        return Err(Failed(format!(
            "{sku} {CALLS} identical gradient calls gave {distinct} different results"
        )));
    }
    // One launch for the reference and one for the estimate.
    if let Some(i) = r
        .calls
        .iter()
        .position(|c| c.completed.get("repeat_sum") != Some(&2))
    {
        return Err(Failed(format!(
            "{sku} gradient call {i} completed launches {:?}",
            r.calls[i].completed
        )));
    }
    Ok(())
}

/// The measured L40S record, relabelled to agree with a loader record. It is never run evidence.
#[cfg(test)]
pub(super) fn fixture(loader: &Value) -> Value {
    let mut raw = tests::record(tests::FIXED_L40S);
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

    const PUBLISHED: &str = "5549b6582f1236c05a86b5b9c467256e03d9bfb3ce6965337050b5616dfce427";
    /// Built from torchzimtohrli 4fb7d4fbb20bb2a364464191cdcb711b3dbdf35f.
    const FIXED: &str = "d1c25be89bbcb0086ab7e1c63b64d847a79abb4cd38d9546204ef0411985665c";
    pub(super) const FIXED_L40S: &[u8] =
        include_bytes!("../../verification/repeated-gradient/fixed-l40s.json");

    pub(super) fn record(bytes: &[u8]) -> Value {
        verifyzimtohrli::json::parse_unique_value(bytes).unwrap()
    }

    fn l40s() -> Value {
        json!({"gpu_name": "NVIDIA L40S", "compute_capability": [8, 9]})
    }

    #[test]
    fn inputs_are_the_pinned_bytes() {
        assert_eq!(digest(&pair()), INPUT);
    }

    /// The four records are real runs of the pinned observer. The published 0.9.6 wheel
    /// has the defect, so this is where we require its known failure.
    #[test]
    fn the_published_0_9_6_wheel_fails_and_the_fix_passes() {
        let a10 = json!({"gpu_name": "NVIDIA A10G", "compute_capability": [8, 6]});
        for (bytes, pin, loader) in [
            (
                include_bytes!("../../verification/repeated-gradient/published-0.9.6-l40s.json")
                    .as_slice(),
                "a2aca69f534823d8789d639cbc6aad75c4e0ab66eaf3a500754953418e0f155d",
                l40s(),
            ),
            (
                include_bytes!("../../verification/repeated-gradient/published-0.9.6-a10.json")
                    .as_slice(),
                "1b77b974f9c84df9db2598c7a122a013effb5f5d4501055a338802980046c3ba",
                a10.clone(),
            ),
        ] {
            assert_eq!(digest(bytes), pin);
            assert_eq!(
                check(record(bytes), &loader, PUBLISHED, "test"),
                Err(Failed(
                    "test 16 identical gradient calls gave 16 different results".into()
                ))
            );
            // One result by luck would still leave the kernel missing.
            let mut lucky = record(bytes);
            let first = lucky["calls"][0].clone();
            lucky["calls"].as_array_mut().unwrap().fill(first);
            assert!(
                matches!(check(lucky, &loader, PUBLISHED, "test"), Err(Failed(s)) if s.contains("launches"))
            );
        }
        for (bytes, pin, loader) in [
            (
                FIXED_L40S,
                "60e6acfe1450b1fd09bd9b0f367c8ea95eac5088927583627b88be3541538338",
                l40s(),
            ),
            (
                include_bytes!("../../verification/repeated-gradient/fixed-a10.json").as_slice(),
                "03a21a849e43dc2202ee0196a179e57781ab6c3882e8bc453c7c395fcea5a8b1",
                a10,
            ),
        ] {
            assert_eq!(digest(bytes), pin);
            check(record(bytes), &loader, FIXED, "test").unwrap();
        }
    }

    #[test]
    fn planted_repeat_mistakes_are_rejected() {
        let original = record(FIXED_L40S);
        let mut fewer = original["calls"].clone();
        fewer.as_array_mut().unwrap().pop();
        for (field, value, blocked) in [
            // One call returned other bits for one of its two gradients.
            ("/calls/7/gradients_sha256/0", json!("0".repeat(64)), false),
            ("/calls/15/gradients_sha256/1", json!("0".repeat(64)), false),
            ("/calls/3/completed/repeat_sum", json!(1), false),
            ("/calls/0/completed", json!({}), false),
            ("/calls/4/gradients_sha256/0", json!("bad"), true),
            ("/calls/5/most_visits", json!([2, 2]), true),
            ("/calls", fewer, true),
            ("/calls", json!([]), true),
            ("/deterministic_algorithms", json!(true), true),
            ("/input_sha256", json!("0".repeat(64)), true),
            ("/wheel_sha256", json!(PUBLISHED), true),
            ("/gpu_name", json!("NVIDIA A10"), true),
            ("/compute_capability", json!([8, 6]), true),
            ("/torch", json!("unknown"), true),
            ("/driver_version", json!([0, 0]), true),
            (
                "/observers_sha256/observe_repeated_gradient.py",
                json!("0".repeat(64)),
                true,
            ),
            ("/observers_sha256", json!({}), true),
            (
                "/schema",
                json!("torchzimtohrli-repeated-gradient-v0"),
                true,
            ),
        ] {
            let mut raw = original.clone();
            *raw.pointer_mut(field).unwrap() = value;
            let result = check(raw, &l40s(), FIXED, "test");
            let expected = match &result {
                Err(Blocked(_)) => blocked,
                Err(Failed(_)) => !blocked,
                Ok(()) => false,
            };
            assert!(expected, "{field}: {result:?}");
        }
        check(original, &l40s(), FIXED, "test").unwrap();
    }
}
