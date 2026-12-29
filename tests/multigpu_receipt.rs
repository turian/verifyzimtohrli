#![forbid(unsafe_code)]
//! Pin-keyed recorded multi-GPU (`cuda:1`), mixed-device zero-launch, and
//! `CUDAGraph` capture receipt verifier with planted-mistake negative controls
//! (<https://github.com/turian/verifyzimtohrli/issues/394>; sibling reference
//! <https://github.com/turian/verify2fmodel/issues/285>).
//!
//! Offline Rust cannot execute PyTorch CUDA kernels, multi-GPU device contexts,
//! or `CUDAGraph` capture directly. We verify a recorded ephemeral Modal `L4:2`
//! receipt anchored to the exact PyPI `torchzimtohrli==0.9.3` wheel
//! (`534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c`, commit
//! `3bfe4d3f4282052256942e57eb884c85b37d80ca`, Modal
//! `ap-JTOH1GqK32YjcPHvawWsOf` / `sb-mcAwrwnCLrkHJwtAHSl2YK`, PyTorch
//! `2.14.1+cu130`, CUDA `13.0`, driver `620.70.10`, `cuda-bindings 13.3.1`).

use serde::Deserialize;
use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;
#[path = "support/gpu_capture.rs"]
mod gpu_capture;
use gpu_capture::{GpuInfo, ReceiptPins};
use verifyzimtohrli::releases::{PINNED_RELEASES, PinnedRelease};

const RECEIPT_SCHEMA: &str = "zimtohrli-multigpu-cuda-receipt-v1";
const PINNED_VERSION: &str = "0.9.3";
const PINNED_COMMIT: &str = "3bfe4d3f4282052256942e57eb884c85b37d80ca";
const PINNED_WHEEL_SHA256: &str =
    "534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c";
const VERIFIER_ISSUE: &str = "https://github.com/turian/verifyzimtohrli/issues/394";
const PINNED_RECEIPT_BYTES: &[u8] = include_bytes!("../verification/multigpu-receipt-0.9.3.json");

// Pinned expected deterministic fixture digests (`seed 3940`, 4513 samples,
// `torchzimtohrli==0.9.3`), preventing an internally consistent but numerically
// fabricated receipt from passing.
const PINNED_FORWARD_SHA256: &str =
    "8c2fe25f98982e0a88f72eded840da8f33bbe5798035044f238c0c8c9ef55be3";
const PINNED_METRIC_MEAN_SHA256: &str =
    "c821103ee67051c3996394ee72b9ad4c949394a60fa72a98b576c69956deb6db";
const PINNED_GRAD_PREDS_SHA256: &str =
    "de30d43baf2162975fba035860af75aa590b130b15ddf9657c0176a7d29f0319";
const PINNED_GRAD_TARGET_SHA256: &str =
    "32a5363e01de281d8c03b838b664a6b6a8785bb6ddb26902ef4dd4244fc9d30c";

const REQUIRED_PUBLIC_CAPTURE_SITES: [&str; 6] = [
    "zimtohrli.torch",
    "zimtohrli.cuda_fused",
    "Zimtohrli.torch",
    "Zimtohrli.cuda_fused",
    "_cuda_fused.frontend",
    "_alignment._cuda_walk",
];

const REQUIRED_WARM_CAPTURE_SITES: [(&str, bool); 8] = [
    ("_perceptual.scale_pair", true),
    ("_alignment.align_torch", true),
    ("_nsim.nsim", true),
    ("_nsim.reduce_channels_rms", true),
    ("composed_scale_align_nsim", true),
    ("_filterbank._coefficients", false),
    ("_perceptual.perceptual", false),
    ("_resonator.drive_short", false),
];

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SourceIssues {
    verifier_claim: String,
    sib_reference: String,
    cuda_matrix_tracking: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct AmbientRestoration {
    cuda1_calls_ambient_before: usize,
    cuda1_calls_ambient_after: Vec<usize>,
    bidirectional_cuda0_calls_ambient_before: usize,
    bidirectional_cuda0_calls_ambient_after: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FixtureWitness {
    forward_samples: usize,
    forward_seed: u64,
    grad_samples: usize,
    grad_seed: u64,
    lane_roles: Vec<String>,
    torch_forward_scores: Vec<f32>,
    torch_forward_bits: Vec<String>,
    cuda_fused_forward_scores: Vec<f32>,
    cuda_fused_forward_bits: Vec<String>,
    grad_forward_scores: Vec<f32>,
    grad_forward_bits: Vec<String>,
    torch_vs_cuda_fused_mismatches: u64,
    torch_vs_cuda_fused_max_ulp: u64,
    torch_vs_cuda_fused_max_abs_diff: f64,
    silent_lane_grad_preds_max_abs: f64,
    silent_lane_grad_target_max_abs: f64,
    active_lane0_grad_preds_max_abs: f64,
    active_lane2_grad_preds_max_abs: f64,
    cuda_fused_grad_rejection_error: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ParityCheck {
    output: String,
    dtype: String,
    shape: Vec<usize>,
    reference_sha256: String,
    observed_sha256: String,
    output_device: String,
    expected_device: String,
    mismatches: u64,
    max_ulp: u64,
    max_abs_diff: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ParityGroups {
    cuda1_under_ambient0: Vec<ParityCheck>,
    bidirectional_cuda0_under_ambient1: Vec<ParityCheck>,
    zimtohrli_metric_cuda1_under_ambient0: Vec<ParityCheck>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MixedDeviceCheck {
    case: String,
    error_type: String,
    error: String,
    cupti_cuda_kernels_launched: u64,
    cuda_dispatch_ops_launched: u64,
    kernel_names: Vec<String>,
    dispatch_op_names: Vec<String>,
    ambient_after: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PublicCaptureRejection {
    site: String,
    rejected: bool,
    error_type: String,
    error: String,
    ambient_after: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct WarmCaptureSite {
    site: String,
    ok: bool,
    error: Option<String>,
    output_device: String,
    ambient_after: usize,
    eager_sha256: Option<String>,
    replay_sha256: Option<String>,
    mismatches: Option<u64>,
    max_ulp: Option<u64>,
    max_abs_diff: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MultiGpuReceipt {
    schema: String,
    source_issues: SourceIssues,
    pins: ReceiptPins,
    gpus: Vec<GpuInfo>,
    ambient_device_restoration: AmbientRestoration,
    fixture_witness: FixtureWitness,
    parity_checks: ParityGroups,
    mixed_device_checks: Vec<MixedDeviceCheck>,
    public_graph_capture_rejections: Vec<PublicCaptureRejection>,
    warm_cuda_graph_capture: Vec<WarmCaptureSite>,
}

struct ExpectedRowSpec {
    output: &'static str,
    dtype: &'static str,
    shape: &'static [usize],
}

struct ExpectedMixedSpec {
    case: &'static str,
    error_type: &'static str,
    error_substring: &'static str,
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn sha256_f32_le(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &v in values {
        hasher.update(v.to_le_bytes());
    }
    to_hex(hasher.finalize())
}

fn verify_f32_vec_bits(
    label: &str,
    expected_len: usize,
    values: &[f32],
    hex_bits: &[String],
) -> Result<(), String> {
    if values.len() != expected_len {
        return Err(format!(
            "{label}: expected length {expected_len}, observed {}",
            values.len()
        ));
    }
    if values.len() != hex_bits.len() {
        return Err(format!(
            "{label}: length mismatch ({} values vs {} hex strings)",
            values.len(),
            hex_bits.len()
        ));
    }
    for (i, (&val, bits)) in values.iter().zip(hex_bits.iter()).enumerate() {
        if !val.is_finite() {
            return Err(format!("{label}[{i}]: non-finite value {val:?}"));
        }
        if !is_lower_hex(bits, 8) {
            return Err(format!("{label}[{i}]: invalid hex bits {bits:?}"));
        }
        let expected = format!("{:08x}", val.to_bits());
        if bits != &expected {
            return Err(format!(
                "{label}[{i}]: float32 value {val:?} (bits {expected}) disagrees with recorded bits {bits}"
            ));
        }
    }
    Ok(())
}

fn verify_parity_group(
    group_name: &str,
    rows: &[ParityCheck],
    expected_rows: &[ExpectedRowSpec],
    expected_device: &str,
) -> Result<(), String> {
    if rows.len() != expected_rows.len() {
        return Err(format!(
            "{group_name}: expected {} outputs, observed {}",
            expected_rows.len(),
            rows.len()
        ));
    }
    for (row, spec) in rows.iter().zip(expected_rows.iter()) {
        if row.output != spec.output {
            return Err(format!(
                "{group_name}: expected output {:?}, observed {:?}",
                spec.output, row.output
            ));
        }
        if row.dtype != spec.dtype {
            return Err(format!(
                "{group_name}.{}: dtype mismatch (expected {:?}, observed {:?})",
                row.output, spec.dtype, row.dtype
            ));
        }
        if row.shape.as_slice() != spec.shape {
            return Err(format!(
                "{group_name}.{}: shape mismatch (expected {:?}, observed {:?})",
                row.output, spec.shape, row.shape
            ));
        }
        if !is_lower_hex(&row.reference_sha256, 64) || !is_lower_hex(&row.observed_sha256, 64) {
            return Err(format!(
                "{group_name}.{}: invalid SHA-256 digest",
                row.output
            ));
        }
        if row.output_device != expected_device || row.expected_device != expected_device {
            return Err(format!(
                "{group_name}.{}: device mismatch (expected {expected_device:?}, observed output_device={:?}, expected_device={:?})",
                row.output, row.output_device, row.expected_device
            ));
        }
        if row.reference_sha256 != row.observed_sha256 {
            return Err(format!(
                "{group_name}.{}: non-current device digest divergence (ref {}, obs {})",
                row.output, row.reference_sha256, row.observed_sha256
            ));
        }
        if row.mismatches != 0
            || row.max_ulp != 0
            || row.max_abs_diff != 0.0
            || !row.max_abs_diff.is_finite()
        {
            return Err(format!(
                "{group_name}.{}: nonzero parity diff (mismatches={}, max_ulp={}, max_abs_diff={})",
                row.output, row.mismatches, row.max_ulp, row.max_abs_diff
            ));
        }
    }
    Ok(())
}

fn pinned_093_release() -> PinnedRelease {
    *PINNED_RELEASES
        .iter()
        .find(|rel| rel.version == PINNED_VERSION)
        .expect("0.9.3 release must be registered in verifyzimtohrli::releases::PINNED_RELEASES")
}

fn verify_receipt(r: &MultiGpuReceipt) -> Result<(), String> {
    let release = pinned_093_release();
    if release.commit != PINNED_COMMIT || release.wheel_sha256 != PINNED_WHEEL_SHA256 {
        return Err(format!(
            "local 0.9.3 pins drifted from src/releases.rs (commit {} vs {}, wheel {} vs {})",
            PINNED_COMMIT, release.commit, PINNED_WHEEL_SHA256, release.wheel_sha256
        ));
    }
    if r.schema != RECEIPT_SCHEMA {
        return Err(format!(
            "schema mismatch: expected {RECEIPT_SCHEMA:?}, observed {:?}",
            r.schema
        ));
    }
    if r.source_issues.verifier_claim != VERIFIER_ISSUE {
        return Err(format!(
            "source_issues.verifier_claim mismatch: expected {VERIFIER_ISSUE:?}, observed {:?}",
            r.source_issues.verifier_claim
        ));
    }

    if r.pins.torchzimtohrli_version != PINNED_VERSION {
        return Err(format!(
            "torchzimtohrli_version mismatch: expected {PINNED_VERSION:?}, observed {:?}",
            r.pins.torchzimtohrli_version
        ));
    }
    if r.pins.torchzimtohrli_commit != PINNED_COMMIT {
        return Err(format!(
            "torchzimtohrli_commit mismatch: expected {PINNED_COMMIT}, observed {}",
            r.pins.torchzimtohrli_commit
        ));
    }
    if r.pins.wheel_sha256 != PINNED_WHEEL_SHA256 {
        return Err(format!(
            "wheel_sha256 mismatch: expected {PINNED_WHEEL_SHA256}, observed {}",
            r.pins.wheel_sha256
        ));
    }
    gpu_capture::verify(&r.pins, &r.gpus)?;

    if r.ambient_device_restoration.cuda1_calls_ambient_before != 0
        || r.ambient_device_restoration.cuda1_calls_ambient_after.len() < 10
        || r.ambient_device_restoration
            .cuda1_calls_ambient_after
            .iter()
            .any(|&d| d != 0)
    {
        return Err(format!(
            "ambient current_device mutated during cuda:1 calls: before={}, after={:?}",
            r.ambient_device_restoration.cuda1_calls_ambient_before,
            r.ambient_device_restoration.cuda1_calls_ambient_after
        ));
    }
    if r.ambient_device_restoration
        .bidirectional_cuda0_calls_ambient_before
        != 1
        || r.ambient_device_restoration
            .bidirectional_cuda0_calls_ambient_after
            .len()
            < 5
        || r.ambient_device_restoration
            .bidirectional_cuda0_calls_ambient_after
            .iter()
            .any(|&d| d != 1)
    {
        return Err(format!(
            "ambient current_device mutated during bidirectional cuda:0 calls: before={}, after={:?}",
            r.ambient_device_restoration
                .bidirectional_cuda0_calls_ambient_before,
            r.ambient_device_restoration
                .bidirectional_cuda0_calls_ambient_after
        ));
    }

    let w = &r.fixture_witness;
    if w.forward_samples < 4096 || w.forward_samples % 564 == 0 {
        return Err(format!(
            "forward_samples={} must be >= 4096 (cuda_fused dispatch) and non-multiple of 564 (partial-block flush)",
            w.forward_samples
        ));
    }
    if w.grad_samples == 0 || w.grad_samples * 3 > 16_384 {
        return Err(format!(
            "grad_samples={} violates autograd lane-sample budget",
            w.grad_samples
        ));
    }
    if w.lane_roles != ["active_mild", "identical_silence", "active_severe"] {
        return Err(format!("unexpected fixture lane_roles {:?}", w.lane_roles));
    }
    verify_f32_vec_bits(
        "torch_forward_scores",
        3,
        &w.torch_forward_scores,
        &w.torch_forward_bits,
    )?;
    verify_f32_vec_bits(
        "cuda_fused_forward_scores",
        3,
        &w.cuda_fused_forward_scores,
        &w.cuda_fused_forward_bits,
    )?;
    verify_f32_vec_bits(
        "grad_forward_scores",
        3,
        &w.grad_forward_scores,
        &w.grad_forward_bits,
    )?;

    // Non-degeneracy checks: active lanes strictly in (0, 1) with severe > mild;
    // silent lane exactly 0.0 with zero gradients.
    if !(0.0 < w.torch_forward_scores[0]
        && w.torch_forward_scores[0] < w.torch_forward_scores[2]
        && w.torch_forward_scores[2] < 1.0)
    {
        return Err(format!(
            "active forward scores must satisfy 0 < mild < severe < 1, observed {:?}",
            w.torch_forward_scores
        ));
    }
    if w.torch_forward_scores[1] != 0.0 || w.grad_forward_scores[1] != 0.0 {
        return Err(format!(
            "identical silence lane 1 must have exact distance 0.0 (forward={}, grad={})",
            w.torch_forward_scores[1], w.grad_forward_scores[1]
        ));
    }
    if w.torch_forward_bits != w.cuda_fused_forward_bits
        || w.torch_vs_cuda_fused_mismatches != 0
        || w.torch_vs_cuda_fused_max_ulp != 0
        || w.torch_vs_cuda_fused_max_abs_diff != 0.0
    {
        return Err("torch and cuda_fused forward scores diverged".into());
    }
    if w.silent_lane_grad_preds_max_abs != 0.0 || w.silent_lane_grad_target_max_abs != 0.0 {
        return Err(format!(
            "silent lane 1 must have zero gradients (preds={}, target={})",
            w.silent_lane_grad_preds_max_abs, w.silent_lane_grad_target_max_abs
        ));
    }
    if !(w.active_lane0_grad_preds_max_abs > 0.0
        && w.active_lane0_grad_preds_max_abs.is_finite()
        && w.active_lane2_grad_preds_max_abs > 0.0
        && w.active_lane2_grad_preds_max_abs.is_finite())
    {
        return Err("active lanes must have strictly positive finite gradients".into());
    }
    if !w
        .cuda_fused_grad_rejection_error
        .contains("cannot track gradients")
    {
        return Err(format!(
            "unexpected cuda_fused grad rejection error {:?}",
            w.cuda_fused_grad_rejection_error
        ));
    }

    // Anchor deterministic fixture digests to pinned torchzimtohrli==0.9.3 reference
    // so an internally consistent but numerically fabricated receipt fails closed.
    let expected_fwd_sha = sha256_f32_le(&w.torch_forward_scores);
    if expected_fwd_sha != PINNED_FORWARD_SHA256 {
        return Err(format!(
            "forward fixture digest mismatch against pinned 0.9.3 anchor (expected {PINNED_FORWARD_SHA256}, observed {expected_fwd_sha})"
        ));
    }
    // Independently compute Zimtohrli float64-accumulated 3-lane mean narrowed to float32.
    let expected_mean_f32 = ((w.torch_forward_scores[0] as f64
        + w.torch_forward_scores[1] as f64
        + w.torch_forward_scores[2] as f64)
        / 3.0_f64) as f32;
    let expected_mean_sha = sha256_f32_le(&[expected_mean_f32]);
    if expected_mean_sha != PINNED_METRIC_MEAN_SHA256 {
        return Err(format!(
            "metric mean digest mismatch against pinned 0.9.3 anchor (expected {PINNED_METRIC_MEAN_SHA256}, observed {expected_mean_sha})"
        ));
    }

    const SHAPE_3: &[usize] = &[3];
    const SHAPE_GRAD: &[usize] = &[3, 2256];
    const SHAPE_SCALAR: &[usize] = &[];

    verify_parity_group(
        "cuda1_under_ambient0",
        &r.parity_checks.cuda1_under_ambient0,
        &[
            ExpectedRowSpec { output: "torch.forward", dtype: "float32", shape: SHAPE_3 },
            ExpectedRowSpec { output: "cuda_fused.forward", dtype: "float32", shape: SHAPE_3 },
            ExpectedRowSpec { output: "auto.forward", dtype: "float32", shape: SHAPE_3 },
            ExpectedRowSpec { output: "torch.backward_preds", dtype: "float32", shape: SHAPE_GRAD },
            ExpectedRowSpec { output: "torch.backward_target", dtype: "float32", shape: SHAPE_GRAD },
        ],
        "cuda:1",
    )?;
    for idx in 0..3 {
        if r.parity_checks.cuda1_under_ambient0[idx].observed_sha256 != expected_fwd_sha {
            return Err(format!(
                "cuda1_under_ambient0[{}] digest disagrees with fixture forward witness",
                r.parity_checks.cuda1_under_ambient0[idx].output
            ));
        }
    }
    if r.parity_checks.cuda1_under_ambient0[3].observed_sha256 != PINNED_GRAD_PREDS_SHA256
        || r.parity_checks.cuda1_under_ambient0[4].observed_sha256 != PINNED_GRAD_TARGET_SHA256
    {
        return Err("cuda1_under_ambient0 backward digests disagree with pinned 0.9.3 anchor".into());
    }

    verify_parity_group(
        "bidirectional_cuda0_under_ambient1",
        &r.parity_checks.bidirectional_cuda0_under_ambient1,
        &[
            ExpectedRowSpec { output: "torch.forward", dtype: "float32", shape: SHAPE_3 },
            ExpectedRowSpec { output: "cuda_fused.forward", dtype: "float32", shape: SHAPE_3 },
            ExpectedRowSpec { output: "torch.backward_preds", dtype: "float32", shape: SHAPE_GRAD },
            ExpectedRowSpec { output: "torch.backward_target", dtype: "float32", shape: SHAPE_GRAD },
            ExpectedRowSpec { output: "metric.torch.merge_state_compute", dtype: "float32", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "metric.cuda_fused.merge_state_compute", dtype: "float32", shape: SHAPE_SCALAR },
        ],
        "cuda:0",
    )?;
    if r.parity_checks.bidirectional_cuda0_under_ambient1[0].observed_sha256 != expected_fwd_sha
        || r.parity_checks.bidirectional_cuda0_under_ambient1[1].observed_sha256 != expected_fwd_sha
    {
        return Err("bidirectional forward digests disagree with fixture forward witness".into());
    }
    if r.parity_checks.bidirectional_cuda0_under_ambient1[2].observed_sha256
        != PINNED_GRAD_PREDS_SHA256
        || r.parity_checks.bidirectional_cuda0_under_ambient1[3].observed_sha256
            != PINNED_GRAD_TARGET_SHA256
    {
        return Err("bidirectional backward digests disagree with pinned 0.9.3 anchor".into());
    }
    if r.parity_checks.bidirectional_cuda0_under_ambient1[4].observed_sha256 != expected_mean_sha
        || r.parity_checks.bidirectional_cuda0_under_ambient1[5].observed_sha256
            != expected_mean_sha
    {
        return Err("bidirectional merge_state digests disagree with 3-lane mean".into());
    }

    verify_parity_group(
        "zimtohrli_metric_cuda1_under_ambient0",
        &r.parity_checks.zimtohrli_metric_cuda1_under_ambient0,
        &[
            ExpectedRowSpec { output: "torch.forward", dtype: "float32", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "torch.backward_preds", dtype: "float32", shape: SHAPE_GRAD },
            ExpectedRowSpec { output: "torch.backward_target", dtype: "float32", shape: SHAPE_GRAD },
            ExpectedRowSpec { output: "torch.compute", dtype: "float32", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "torch.merge_state_compute", dtype: "float32", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "cuda_fused.forward", dtype: "float32", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "cuda_fused.compute", dtype: "float32", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "cuda_fused.merge_state_compute", dtype: "float32", shape: SHAPE_SCALAR },
        ],
        "cuda:1",
    )?;
    for &idx in &[0usize, 3, 4, 5, 6, 7] {
        let row = &r.parity_checks.zimtohrli_metric_cuda1_under_ambient0[idx];
        if row.observed_sha256 != expected_mean_sha {
            return Err(format!(
                "zimtohrli_metric_cuda1_under_ambient0.{} digest disagrees with 3-lane mean (expected {expected_mean_sha}, observed {})",
                row.output, row.observed_sha256
            ));
        }
    }

    // The metric differentiates the mean. Its gradients have different
    // digests from the unpooled functional output.
    for (row, digest) in r.parity_checks.zimtohrli_metric_cuda1_under_ambient0[1..=2]
        .iter()
        .zip([
            "f7aaa5b8e57c46d6c8dfca60e68773da0ed2a8300d562062c62a9a04fc8022be",
            "ba07b56beb475565c40fd6590159479ce014c5e908a8f22228398051fb373dec",
        ])
    {
        if row.observed_sha256 != digest {
            return Err(format!("metric gradient digest mismatch for {}", row.output));
        }
    }

    // Verify zero-launch mixed-device rejection across all 7 cases.
    let expected_mixed = [
        ExpectedMixedSpec {
            case: "zimtohrli_torch_cuda0_vs_cuda1",
            error_type: "ValueError",
            error_substring: "same device",
        },
        ExpectedMixedSpec {
            case: "zimtohrli_cuda_fused_cuda0_vs_cuda1",
            error_type: "ValueError",
            error_substring: "same device",
        },
        ExpectedMixedSpec {
            case: "zimtohrli_torch_cpu_vs_cuda0",
            error_type: "ValueError",
            error_substring: "same device",
        },
        ExpectedMixedSpec {
            case: "zimtohrli_cuda_fused_cuda0_vs_cpu",
            error_type: "ValueError",
            error_substring: "same device",
        },
        ExpectedMixedSpec {
            case: "metric_cuda1_with_cuda0_inputs",
            error_type: "RuntimeError",
            error_substring: "Zimtohrli is on cuda:1",
        },
        ExpectedMixedSpec {
            case: "alignment_cuda0_vs_cuda1",
            error_type: "ValueError",
            error_substring: "same device",
        },
        ExpectedMixedSpec {
            case: "nsim_paths0_lengths1",
            error_type: "ValueError",
            error_substring: "same device",
        },
    ];
    if r.mixed_device_checks.len() != expected_mixed.len() {
        return Err(format!(
            "expected {} mixed-device cases, observed {}",
            expected_mixed.len(),
            r.mixed_device_checks.len()
        ));
    }
    for (row, spec) in r.mixed_device_checks.iter().zip(expected_mixed.iter()) {
        if row.case != spec.case {
            return Err(format!(
                "mixed_device_checks case mismatch: expected {:?}, observed {:?}",
                spec.case, row.case
            ));
        }
        if row.error_type != spec.error_type || !row.error.contains(spec.error_substring) {
            return Err(format!(
                "mixed_device_checks.{}: unexpected error ({}: {:?})",
                row.case, row.error_type, row.error
            ));
        }
        if row.cupti_cuda_kernels_launched != 0 || !row.kernel_names.is_empty() {
            return Err(format!(
                "mixed_device_checks.{}: launched {} CUPTI CUDA kernels before rejecting mixed-device inputs",
                row.case, row.cupti_cuda_kernels_launched
            ));
        }
        if row.cuda_dispatch_ops_launched != 0 || !row.dispatch_op_names.is_empty() {
            return Err(format!(
                "mixed_device_checks.{}: dispatched {} CUDA ATen ops before rejecting mixed-device inputs",
                row.case, row.cuda_dispatch_ops_launched
            ));
        }
        if row.ambient_after != 0 {
            return Err(format!(
                "mixed_device_checks.{}: ambient device mutated to {}",
                row.case, row.ambient_after
            ));
        }
    }

    // Verify public fail-closed CUDA graph capture rejection across all 6 entry points.
    if r.public_graph_capture_rejections.len() != REQUIRED_PUBLIC_CAPTURE_SITES.len() {
        return Err(format!(
            "expected {} public graph capture rejections, observed {}",
            REQUIRED_PUBLIC_CAPTURE_SITES.len(),
            r.public_graph_capture_rejections.len()
        ));
    }
    for (row, &expected_site) in r
        .public_graph_capture_rejections
        .iter()
        .zip(REQUIRED_PUBLIC_CAPTURE_SITES.iter())
    {
        if row.site != expected_site {
            return Err(format!(
                "public_graph_capture_rejections site mismatch: expected {expected_site:?}, observed {:?}",
                row.site
            ));
        }
        if !row.rejected
            || row.error_type != "RuntimeError"
            || !row.error.contains("does not support CUDA graph capture")
        {
            return Err(format!(
                "public_graph_capture_rejections.{}: failed to reject CUDA graph capture cleanly ({:?})",
                row.site, row
            ));
        }
        if row.ambient_after != 0 {
            return Err(format!(
                "public_graph_capture_rejections.{}: ambient device mutated to {}",
                row.site, row.ambient_after
            ));
        }
    }

    // Verify warm internal pure-PyTorch CUDA graph capture & replay on cuda:1 under ambient cuda:0,
    // plus explicit honest classification of inline host-table-constructing stages.
    if r.warm_cuda_graph_capture.len() != REQUIRED_WARM_CAPTURE_SITES.len() {
        return Err(format!(
            "expected {} warm CUDA graph capture probes, observed {}",
            REQUIRED_WARM_CAPTURE_SITES.len(),
            r.warm_cuda_graph_capture.len()
        ));
    }
    for (row, &(expected_site, expect_ok)) in r
        .warm_cuda_graph_capture
        .iter()
        .zip(REQUIRED_WARM_CAPTURE_SITES.iter())
    {
        if row.site != expected_site {
            return Err(format!(
                "warm_cuda_graph_capture site mismatch: expected {expected_site:?}, observed {:?}",
                row.site
            ));
        }
        if row.output_device != "cuda:1" {
            return Err(format!(
                "warm_cuda_graph_capture.{}: expected output_device cuda:1, observed {:?}",
                row.site, row.output_device
            ));
        }
        if row.ambient_after != 0 {
            return Err(format!(
                "warm_cuda_graph_capture.{}: ambient device mutated to {}",
                row.site, row.ambient_after
            ));
        }
        if expect_ok {
            if !row.ok || row.error.is_some() {
                return Err(format!(
                    "warm_cuda_graph_capture.{}: expected capture success, observed ok={}, err={:?}",
                    row.site, row.ok, row.error
                ));
            }
            let eager = row
                .eager_sha256
                .as_deref()
                .ok_or_else(|| format!("warm_cuda_graph_capture.{}: missing eager_sha256", row.site))?;
            let replay = row
                .replay_sha256
                .as_deref()
                .ok_or_else(|| format!("warm_cuda_graph_capture.{}: missing replay_sha256", row.site))?;
            if !is_lower_hex(eager, 64)
                || eager != replay
                || row.mismatches != Some(0)
                || row.max_ulp != Some(0)
                || row.max_abs_diff != Some(0.0)
            {
                return Err(format!(
                    "warm_cuda_graph_capture.{}: replay diverged from eager (eager={eager}, replay={replay}, ulp={:?})",
                    row.site, row.max_ulp
                ));
            }
            if row.site == "composed_scale_align_nsim" && replay != expected_fwd_sha {
                return Err(format!(
                    "composed_scale_align_nsim replay digest {replay} disagrees with fixture forward digest {expected_fwd_sha}"
                ));
            }
        } else {
            if row.ok {
                return Err(format!(
                    "warm_cuda_graph_capture.{}: expected documented unpinned-H2D rejection on 0.9.3, observed ok=true",
                    row.site
                ));
            }
            let err = row.error.as_deref().unwrap_or("");
            if !err.contains("pin_memory") {
                return Err(format!(
                    "warm_cuda_graph_capture.{}: expected unpinned CPU-to-CUDA capture diagnostic, observed {err:?}",
                    row.site
                ));
            }
        }
    }

    Ok(())
}

fn load_pinned_receipt() -> Result<MultiGpuReceipt, String> {
    serde_json::from_slice(PINNED_RECEIPT_BYTES)
        .map_err(|err| format!("parse embedded multigpu receipt: {err}"))
}

#[test]
fn pinned_multigpu_receipt_passes_all_invariants() {
    let receipt = load_pinned_receipt().expect("pinned receipt must parse");
    verify_receipt(&receipt).expect("pinned 0.9.3 L4:2 multigpu receipt must pass all checks");
}

#[test]
fn planted_mistake_negative_controls_fail_closed() {
    let baseline = load_pinned_receipt().expect("pinned receipt must parse");
    verify_receipt(&baseline).expect("baseline receipt must pass");

    gpu_capture::controls(PINNED_RECEIPT_BYTES, |value| {
        verify_receipt(&serde_json::from_value::<MultiGpuReceipt>(value).unwrap())
    });

    type Mutator = Box<dyn Fn(&mut MultiGpuReceipt)>;
    let controls: Vec<(&'static str, Mutator, &'static str)> = vec![
        (
            "composed replay agrees with itself but disagrees with the fixture",
            Box::new(|r| {
                let row = &mut r.warm_cuda_graph_capture[4];
                row.eager_sha256 = Some("a".repeat(64));
                row.replay_sha256 = row.eager_sha256.clone();
            }),
            "disagrees with fixture forward digest",
        ),
        (
            "wrong mixed-device case",
            Box::new(|r| r.mixed_device_checks[0].case.clear()),
            "mixed_device_checks case mismatch",
        ),
        (
            "wrong mixed-device exception",
            Box::new(|r| r.mixed_device_checks[1].error_type = "RuntimeError".into()),
            "unexpected error",
        ),
        (
            "unrelated public graph capture rejection",
            Box::new(|r| r.public_graph_capture_rejections[0].error = "unrelated".into()),
            "failed to reject CUDA graph capture cleanly",
        ),
        (
            "warm capture changes current device",
            Box::new(|r| r.warm_cuda_graph_capture[1].ambient_after = 1),
            "ambient device mutated",
        ),
        (
            "warm capture returns on the wrong device",
            Box::new(|r| r.warm_cuda_graph_capture[1].output_device = "cuda:0".into()),
            "expected output_device cuda:1",
        ),
        (
            "unrelated fused gradient rejection",
            Box::new(|r| r.fixture_witness.cuda_fused_grad_rejection_error.clear()),
            "unexpected cuda_fused grad rejection",
        ),
        (
            "duplicate-gpu-uuid",
            Box::new(|r| {
                r.gpus[1].uuid = r.gpus[0].uuid.clone();
            }),
            "duplicate GPU UUID",
        ),
        (
            "single-gpu-only",
            Box::new(|r| {
                r.gpus.pop();
            }),
            "expected exactly two GPUs",
        ),
        (
            "wrong-wheel-sha256",
            Box::new(|r| {
                r.pins.wheel_sha256 = "0".repeat(64);
            }),
            "wheel_sha256 mismatch",
        ),
        (
            "wrong-version",
            Box::new(|r| {
                r.pins.torchzimtohrli_version = "0.9.2".into();
            }),
            "torchzimtohrli_version mismatch",
        ),
        (
            "unpinned-container-image",
            Box::new(|r| {
                r.pins.container_image = "pytorch/pytorch:latest".into();
            }),
            "container_image mismatch",
        ),
        (
            "ambient-device-mutated-during-cuda1-call",
            Box::new(|r| {
                r.ambient_device_restoration.cuda1_calls_ambient_after[2] = 1;
            }),
            "ambient current_device mutated during cuda:1 calls",
        ),
        (
            "ambient-device-mutated-during-bidirectional-cuda0-call",
            Box::new(|r| {
                r.ambient_device_restoration
                    .bidirectional_cuda0_calls_ambient_after[0] = 0;
            }),
            "ambient current_device mutated during bidirectional cuda:0 calls",
        ),
        (
            "cuda1-cuda-fused-digest-divergence",
            Box::new(|r| {
                r.parity_checks.cuda1_under_ambient0[1].observed_sha256 = "f".repeat(64);
                r.parity_checks.cuda1_under_ambient0[1].mismatches = 1;
                r.parity_checks.cuda1_under_ambient0[1].max_ulp = 1;
            }),
            "non-current device digest divergence",
        ),
        (
            "cuda1-backward-nonzero-ulp",
            Box::new(|r| {
                r.parity_checks.cuda1_under_ambient0[3].max_ulp = 1;
            }),
            "nonzero parity diff",
        ),
        (
            "wrong-output-device-on-cuda1-row",
            Box::new(|r| {
                r.parity_checks.cuda1_under_ambient0[0].output_device = "cuda:0".into();
            }),
            "device mismatch",
        ),
        (
            "merge-state-digest-disagrees-with-3-lane-mean",
            Box::new(|r| {
                let bogus = "a".repeat(64);
                r.parity_checks.zimtohrli_metric_cuda1_under_ambient0[4].reference_sha256 =
                    bogus.clone();
                r.parity_checks.zimtohrli_metric_cuda1_under_ambient0[4].observed_sha256 = bogus;
            }),
            "disagrees with 3-lane mean",
        ),
        (
            "internally-consistent-fabricated-forward-scores",
            Box::new(|r| {
                let fake = [0.05_f32, 0.0_f32, 0.25_f32];
                let fake_bits: Vec<String> = fake.iter().map(|v| format!("{:08x}", v.to_bits())).collect();
                let fake_sha = sha256_f32_le(&fake);
                r.fixture_witness.torch_forward_scores = fake.to_vec();
                r.fixture_witness.torch_forward_bits = fake_bits.clone();
                r.fixture_witness.cuda_fused_forward_scores = fake.to_vec();
                r.fixture_witness.cuda_fused_forward_bits = fake_bits;
                for i in 0..3 {
                    r.parity_checks.cuda1_under_ambient0[i].reference_sha256 = fake_sha.clone();
                    r.parity_checks.cuda1_under_ambient0[i].observed_sha256 = fake_sha.clone();
                }
            }),
            "forward fixture digest mismatch against pinned 0.9.3 anchor",
        ),
        (
            "silent-lane-nonzero-score",
            Box::new(|r| {
                let v = 0.0001_f32;
                r.fixture_witness.torch_forward_scores[1] = v;
                r.fixture_witness.torch_forward_bits[1] = format!("{:08x}", v.to_bits());
            }),
            "identical silence lane 1 must have exact distance 0.0",
        ),
        (
            "mixed-device-launched-cupti-kernel",
            Box::new(|r| {
                r.mixed_device_checks[0].cupti_cuda_kernels_launched = 1;
            }),
            "launched 1 CUPTI CUDA kernels",
        ),
        (
            "mixed-device-dispatched-aten-cuda-op",
            Box::new(|r| {
                r.mixed_device_checks[4].cuda_dispatch_ops_launched = 2;
            }),
            "dispatched 2 CUDA ATen ops",
        ),
        (
            "public-graph-capture-not-rejected",
            Box::new(|r| {
                r.public_graph_capture_rejections[0].rejected = false;
            }),
            "failed to reject CUDA graph capture cleanly",
        ),
        (
            "warm-cuda-graph-replay-diverged",
            Box::new(|r| {
                r.warm_cuda_graph_capture[4].replay_sha256 = Some("b".repeat(64));
                r.warm_cuda_graph_capture[4].max_ulp = Some(1);
            }),
            "replay diverged from eager",
        ),
        (
            "warm-cuda-graph-h2d-site-falsely-marked-ok",
            Box::new(|r| {
                r.warm_cuda_graph_capture[5].ok = true;
            }),
            "expected documented unpinned-H2D rejection on 0.9.3",
        ),
    ];

    for index in [1, 2] {
        let mut altered = baseline.clone();
        let row = &mut altered.parity_checks.zimtohrli_metric_cuda1_under_ambient0[index];
        row.reference_sha256 = "b".repeat(64);
        row.observed_sha256.clone_from(&row.reference_sha256);
        assert!(verify_receipt(&altered).unwrap_err().contains("metric gradient digest"));
    }

    for (name, mutate, expected_substr) in &controls {
        let mut tampered = baseline.clone();
        mutate(&mut tampered);
        match verify_receipt(&tampered) {
            Ok(()) => panic!("planted control {name:?} unexpectedly passed verification"),
            Err(msg) => assert!(
                msg.contains(expected_substr),
                "planted control {name:?} failed with unexpected error: {msg:?} (expected substring {expected_substr:?})"
            ),
        }
    }

    // Round-tripped baseline JSON must parse cleanly; adding an unknown top-level
    // field must fail deserialization via #[serde(deny_unknown_fields)].
    let mut raw: serde_json::Value =
        serde_json::from_slice(PINNED_RECEIPT_BYTES).expect("parse raw JSON");
    let baseline_roundtrip = serde_json::to_vec(&raw).expect("serialize baseline");
    serde_json::from_slice::<MultiGpuReceipt>(&baseline_roundtrip)
        .expect("round-tripped baseline JSON must deserialize cleanly");
    raw.as_object_mut()
        .expect("object")
        .insert("unexpected_extra_field".into(), serde_json::json!(true));
    let raw_bytes = serde_json::to_vec(&raw).expect("serialize tampered");
    let err = serde_json::from_slice::<MultiGpuReceipt>(&raw_bytes)
        .expect_err("unknown JSON field must be rejected by deny_unknown_fields");
    assert!(
        err.to_string().contains("unknown field"),
        "expected 'unknown field' error from deny_unknown_fields, got: {err}"
    );
}
