#![forbid(unsafe_code)]
//! Independent pure-Rust constant-table SHA-256 verifier (`0 ULP` CPU vs CUDA
//! `torch` & `cuda_fused`), analytical Glasberg-Moore ERB audit of `K_FREQ`,
//! and planted-mistake negative controls
//! (<https://github.com/turian/verifyzimtohrli/issues/395>; sibling reference
//! <https://github.com/turian/verify2fmodel/issues/275>).
//!
//! Authority:
//! - Pinned `google/zimtohrli` `bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`
//!   (`cpp/zimt/zimtohrli.{h,cc}`).
//! - Independently captured ephemeral Modal `L4:2` observation receipt
//!   committed at `verification/constant-tables-receipt-0.9.3.json`
//!   (`torchzimtohrli==0.9.3`, wheel
//!   `534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c`, commit
//!   `3bfe4d3f4282052256942e57eb884c85b37d80ca`, Modal
//!   `ap-JTOH1GqK32YjcPHvawWsOf` / `sb-mcAwrwnCLrkHJwtAHSl2YK`, PyTorch
//!   `2.14.1+cu130`, CUDA `13.0`).
//!
//! Verification boundary:
//! - Independent pure-Rust host reconstruction reproduces ALL 19 precomputed
//!   tables (`17` `float32` tables + `2` `float64` scalar tables) bit-for-bit
//!   (`0 ULP` full-table SHA-256) and verifies `0 ULP` parity across
//!   `cpu/torch`, `cuda:0/torch`, `cuda:1/torch` (under ambient `cuda:0`), and
//!   `cuda:0/cuda_fused` (8 direct frontend GPU buffers plus 11 shared Python
//!   pipeline tables copied onto `cuda:0` under the fused pipeline configuration).
//! - Entry-by-entry analytical Glasberg-Moore (1990) ERB-rate audit of all 130
//!   `K_FREQ` entries verifies uniform ERB-rate spacing across `K_FREQ[1..=129]`
//!   (`h ≈ 0.319338` ERB, `|step_i - h| <= 0.0005` ERB) and documents the
//!   lower ghost-entry geometric-extrapolation anomaly at `K_FREQ[0] = 17.858 Hz`
//!   (`0.241381` ERB step, `24.4%` narrower than `h`, matching
//!   `K_FREQ[1]^2 / K_FREQ[2] = 17.85818 Hz` rather than an equal ERB step
//!   `15.797 Hz`, narrowing channel 0's bandwidth from `8.819 Hz` to `7.579 Hz`,
//!   `14.1%` narrower).

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::f64::consts::TAU;
use verifyzimtohrli::releases::{PINNED_RELEASES, PinnedRelease};

const RECEIPT_SCHEMA: &str = "zimtohrli-constant-tables-receipt-v1";
const PINNED_VERSION: &str = "0.9.3";
const PINNED_COMMIT: &str = "3bfe4d3f4282052256942e57eb884c85b37d80ca";
const PINNED_WHEEL_SHA256: &str =
    "534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c";
const VERIFIER_ISSUE: &str = "https://github.com/turian/verifyzimtohrli/issues/395";
const PINNED_RECEIPT_BYTES: &[u8] =
    include_bytes!("../verification/constant-tables-receipt-0.9.3.json");

#[path = "../verification/waveform_boundaries.rs"]
mod waveform_boundaries;

const BLOCK: usize = 564;
const BANDS: usize = 128;

// Pinned 130-entry frequency table from google/zimtohrli@bca3c9cd
// (cpp/zimt/zimtohrli.h:88-106). Freq(i) = K_FREQ_HZ[i + 1] for i in 0..128.
const K_FREQ_HZ: [f64; 130] = [
    17.858, 24.349, 33.199, 42.359, 51.839, 61.651, 71.805, 82.315,
    93.192, 104.449, 116.099, 128.157, 140.636, 153.552, 166.919, 180.754,
    195.072, 209.890, 225.227, 241.099, 257.527, 274.528, 292.124, 310.336,
    329.183, 348.690, 368.879, 389.773, 411.398, 433.778, 456.941, 480.914,
    505.725, 531.403, 557.979, 585.484, 613.950, 643.411, 673.902, 705.459,
    738.119, 771.921, 806.905, 843.111, 880.584, 919.366, 959.503, 1001.04,
    1044.03, 1088.53, 1134.58, 1182.24, 1231.57, 1282.62, 1335.46, 1390.14,
    1446.73, 1505.31, 1565.93, 1628.67, 1693.60, 1760.80, 1830.35, 1902.34,
    1976.84, 2053.94, 2133.74, 2216.33, 2301.81, 2390.27, 2481.83, 2576.58,
    2674.65, 2776.15, 2881.19, 2989.91, 3102.43, 3218.88, 3339.40, 3464.14,
    3593.23, 3726.84, 3865.12, 4008.23, 4156.35, 4309.64, 4468.30, 4632.49,
    4802.43, 4978.31, 5160.34, 5348.72, 5543.70, 5745.49, 5954.34, 6170.48,
    6394.18, 6625.70, 6865.32, 7113.31, 7369.97, 7635.61, 7910.53, 8195.06,
    8489.53, 8794.30, 9109.73, 9436.18, 9774.04, 10123.7, 10485.6, 10860.1,
    11247.8, 11648.9, 12064.2, 12493.9, 12938.7, 13399.0, 13875.3, 14368.4,
    14878.7, 15406.8, 15953.4, 16519.1, 17104.5, 17710.4, 18337.6, 18986.6,
    19658.3, 20352.7,
];

// Pinned 32-tap FIR kernels from google/zimtohrli@bca3c9cd (cpp/zimt/zimtohrli.h:335-368).
const RESO_KERNEL: [f32; 32] = [
    -0.0076247065632976318_f32, 0.0039104155534537069_f32,
    0.0006684663662401936_f32, 0.0071559704794996589_f32,
    -0.0027931528839390098_f32, 0.0001368658992949717_f32,
    -0.0065802540559526824_f32, -0.006574266432654235_f32,
    0.0034740030608061525_f32, 0.0030263702264320012_f32,
    -0.0029378401470635364_f32, 0.0034368516858611412_f32,
    0.0020915727560313845_f32, -0.001541122014895714_f32,
    0.0033152434154573407_f32, 0.0015489639154823477_f32,
    -0.012691890416423556_f32, -0.00027840484849307723_f32,
    -0.0010427818083574192_f32, -0.0087889956707155811_f32,
    -0.0066266333272295289_f32, -0.00080043637110705163_f32,
    -0.0072998536521213225_f32, 0.0036816757141278035_f32,
    -0.00031555808271841742_f32, 0.00099264355318687508_f32,
    -0.0012897138783731826_f32, 0.0013771982014390573_f32,
    0.0070121198631592861_f32, -0.0016488166452599629_f32,
    -0.00727301918260589_f32, 0.010964231292090421_f32,
];

const LINEAR_KERNEL: [f32; 32] = [
    -0.19947158175459692_f32, 0.020092596724127186_f32,
    -0.065549345816240306_f32, 0.059315467827374985_f32,
    0.24679907672434401_f32, -0.14582584331716622_f32,
    -0.083626881941168935_f32, 0.31874018187263292_f32,
    0.22397287387339976_f32, 0.036279108994617872_f32,
    -0.13919343535956649_f32, 0.04950990842192754_f32,
    -0.027271514202057801_f32, -0.00099846257278084238_f32,
    -0.10798654028268029_f32, -0.10489917207275569_f32,
    -0.095906755569884164_f32, -0.21168952706515187_f32,
    0.83249555081867532_f32, 0.58484205043268755_f32,
    -0.21828800943250842_f32, 0.080106893472851701_f32,
    0.93016317182367492_f32, -0.49663918345960828_f32,
    -1.6197347842868257_f32, -0.18383066061195377_f32,
    0.6236802270978099_f32, 1.1976849288800944_f32,
    -0.70212522492743401_f32, 0.90598962344860279_f32,
    -0.0018858573753579057_f32, -0.41452533138089309_f32,
];

const RESO_FEEDBACK: [f32; 2] = [0.97018703367139569_f32, -0.02209312182872265_f32];

// Pinned per-band loudness gain and 32-segment noise-floor slopes from
// google/zimtohrli@bca3c9cd (cpp/zimt/zimtohrli.h).
const PERCEPTUAL_GAIN: [f32; BANDS] = [
    0.69111, 0.68478, 0.68763, 0.68845, 0.68595, 0.68576, 0.68883, 0.68932,
    0.68713, 0.69239, 0.68762, 0.68928, 0.68449, 0.69143, 0.69494, 0.69796,
    0.69697, 0.70122, 0.72878, 0.79911, 0.85713, 0.88063, 0.88563, 0.87561,
    0.81948, 0.70435, 0.63479, 0.58382, 0.52065, 0.48390, 0.46452, 0.47952,
    0.52686, 0.63677, 0.75972, 0.89449, 0.97411, 1.01874, 1.01105, 0.99306,
    0.93613, 0.92825, 0.93149, 0.98687, 1.05782, 1.16461, 1.25028, 1.30768,
    1.31484, 1.28574, 1.23002, 1.15336, 1.08800, 1.01472, 0.94610, 0.91856,
    0.87797, 0.85825, 0.82836, 0.82198, 0.81394, 0.82724, 0.84235, 0.86009,
    0.88276, 0.89349, 0.92543, 0.94822, 0.98526, 0.99730, 1.00532, 1.02506,
    1.03689, 1.04897, 1.05307, 1.05817, 1.05174, 1.04766, 1.03553, 1.03437,
    1.03238, 1.05164, 1.08115, 1.13753, 1.21037, 1.31175, 1.44154, 1.52549,
    1.60840, 1.67304, 1.71593, 1.72853, 1.76630, 1.70865, 1.68923, 1.65506,
    1.57241, 1.51275, 1.37840, 1.28644, 1.23809, 1.21714, 1.30432, 1.30430,
    1.33396, 1.34255, 1.33987, 1.35309, 1.35169, 1.35219, 1.35385, 1.35851,
    1.34995, 1.20201, 1.17218, 1.19284, 1.23571, 1.34281, 1.16209, 0.89999,
    0.89264, 1.08696, 0.78787, 0.78445, 1.12917, 0.65317, 1.02086, 1.11196,
];

const PERCEPTUAL_SLOPE: [f32; 32] = [
    -427.1872751241109_f32, -370.2893289163535_f32, -357.01506023770378_f32,
    -301.28879097655118_f32, -216.78500670398833_f32, -168.07806679629724_f32,
    -168.71805754864141_f32, -159.53956835871321_f32, -268.72445005379404_f32,
    -311.16419962879075_f32, -277.03504398276948_f32, -288.39213525341091_f32,
    -305.32237068568082_f32, -258.6335011904703_f32, -254.78634459132866_f32,
    -181.46038594163568_f32, -93.950223670617163_f32, -88.818104801961908_f32,
    -26.156023442931389_f32, -38.752447643769138_f32, -47.906764099227942_f32,
    -21.676071849485375_f32, 10.884646488419072_f32, 21.595865980708961_f32,
    -52.559415237056015_f32, -57.62886752507012_f32, -80.132855392693315_f32,
    -84.248190048411175_f32, -87.193989053900296_f32, -134.86546270102167_f32,
    -146.23587896776439_f32, -211.30970199319108_f32,
];

const PERCEPTUAL_NOISE_START_F64: f64 = 766068.03396368888_f64;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SourceIssues {
    verifier_claim: String,
    filterbank_window_claim: String,
    frontend_rounding_claim: String,
    sib_reference: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ReceiptPins {
    torchzimtohrli_version: String,
    torchzimtohrli_commit: String,
    wheel_sha256: String,
    torch: String,
    cuda: String,
    cuda_driver: String,
    cuda_bindings: String,
    python: String,
    torchmetrics: String,
    container_image: String,
    modal_app_id: String,
    modal_sandbox_id: String,
    gpu_spec: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct GpuInfo {
    index: usize,
    name: String,
    uuid: String,
    compute_capability: String,
    total_memory_bytes: u64,
    multi_processor_count: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct KFreqExport {
    count: usize,
    values_hz: Vec<f64>,
    f32_bits: Vec<String>,
    sha256_f32: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct TableWitness {
    flat_index: usize,
    bits: String,
    value: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct TableRow {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    numel: usize,
    all_finite: bool,
    min_value: f64,
    max_value: f64,
    cpu_sha256: String,
    cuda0_torch_sha256: String,
    cuda1_torch_sha256: String,
    cuda0_fused_sha256: String,
    cuda_fused_role: String,
    cpu_vs_cuda0_mismatches: u64,
    cpu_vs_cuda0_max_ulp: u64,
    cpu_vs_cuda0_max_abs_diff: f64,
    cpu_vs_cuda1_mismatches: u64,
    cpu_vs_cuda1_max_ulp: u64,
    cpu_vs_cuda1_max_abs_diff: f64,
    cpu_vs_fused_mismatches: u64,
    cpu_vs_fused_max_ulp: u64,
    witnesses: Vec<TableWitness>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ConstantTablesReceipt {
    schema: String,
    source_issues: SourceIssues,
    pins: ReceiptPins,
    gpus: Vec<GpuInfo>,
    k_freq: KFreqExport,
    tables: Vec<TableRow>,
}

enum ExpectedValues {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

struct ExpectedTable {
    name: &'static str,
    shape: &'static [usize],
    dtype: &'static str,
    cuda_fused_role: &'static str,
    values: ExpectedValues,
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
    format!("{:x}", hasher.finalize())
}

fn sha256_f64_le(values: &[f64]) -> String {
    let mut hasher = Sha256::new();
    for &v in values {
        hasher.update(v.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn compute_noise_floor_f32() -> Vec<f32> {
    let mut noise = PERCEPTUAL_NOISE_START_F64 as f32;
    let mut out = Vec::with_capacity(BANDS);
    for &slope in &PERCEPTUAL_SLOPE {
        for _ in 0..4 {
            out.push(noise);
            noise += slope;
        }
    }
    out
}

fn compute_noise_floor_f64_mutant() -> Vec<f32> {
    let mut noise = PERCEPTUAL_NOISE_START_F64;
    let mut out = Vec::with_capacity(BANDS);
    for &slope in &PERCEPTUAL_SLOPE {
        for _ in 0..4 {
            out.push(noise as f32);
            noise += slope as f64;
        }
    }
    out
}

fn build_independent_tables() -> Vec<ExpectedTable> {
    let hz: Vec<f32> = K_FREQ_HZ.iter().map(|&x| x as f32).collect();
    let boundaries: Vec<f32> = (0..129)
        .map(|i| ((hz[i + 1] * hz[i]) as f64).sqrt() as f32)
        .collect();
    let bandwidth: Vec<f32> = (0..BANDS).map(|i| boundaries[i + 1] - boundaries[i]).collect();
    let center: Vec<f32> = hz[1..129].to_vec();

    let decay: Vec<f32> = bandwidth
        .iter()
        .map(|&bw| 0.9996073584827937_f64.powf((bw as f64) * 0.73227703638356523_f64) as f32)
        .collect();

    let gain_scale = (931_912_404_783.44507_f64 / BLOCK as f64).sqrt() as f32;
    let gain: Vec<f32> = (0..BANDS)
        .map(|i| {
            let delta = 1.0_f32 - decay[i];
            let delta3 = (delta * delta) * delta;
            ((gain_scale * delta3) * center[i]) / bandwidth[i]
        })
        .collect();

    let rad_per_hz = (TAU / 48_000.0_f64) as f32;
    let mut cosine = Vec::with_capacity(BANDS);
    let mut negative_sine = Vec::with_capacity(BANDS);
    for &c in &center {
        let angle = (c * rad_per_hz) as f64;
        cosine.push(angle.cos() as f32);
        negative_sine.push(-(angle.sin() as f32));
    }

    let slope_w = 8.0246040186567118_f32;
    let scale_w = (2.0_f64 / BLOCK as f64) as f32;
    let mut weight = Vec::with_capacity(BLOCK);
    let mut complement = Vec::with_capacity(BLOCK);
    for i in 0..BLOCK {
        let pos = i as f32 + 0.5_f32;
        let exponent = slope_w * (scale_w * pos - 1.0_f32);
        let exp_val = (exponent as f64).exp() as f32;
        let w = 1.0_f32 / (1.0_f32 + exp_val);
        weight.push(w);
        complement.push(1.0_f32 - w);
    }

    let mut kernels = Vec::with_capacity(64);
    kernels.extend_from_slice(&RESO_KERNEL);
    kernels.extend_from_slice(&LINEAR_KERNEL);

    let noise_floor = compute_noise_floor_f32();
    let perceptual_scalars = vec![
        (48_000.0_f64 / BLOCK as f64) as f32,
        0.5828284197882053_f32,
        0.6310239126768997_f32,
    ];
    let alignment_scalars = vec![
        0.32264042946823823_f32 as f64,
        0.90394786214451761_f64,
    ];
    let nsim_scalars = vec![
        26.426389124321354_f64,
        1.9522719384622791_f64,
        1.0500187278772866_f64,
        0.6325126087671703_f64,
        0.25808223975919764_f64,
    ];

    vec![
        ExpectedTable {
            name: "_filterbank.FREQUENCIES_HZ",
            shape: &[130],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(hz),
        },
        ExpectedTable {
            name: "_filterbank.boundaries",
            shape: &[129],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(boundaries),
        },
        ExpectedTable {
            name: "_filterbank.bandwidth",
            shape: &[128],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(bandwidth),
        },
        ExpectedTable {
            name: "_filterbank._coefficients.decay",
            shape: &[128],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(decay),
        },
        ExpectedTable {
            name: "_filterbank._coefficients.gain",
            shape: &[128],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(gain),
        },
        ExpectedTable {
            name: "_filterbank._coefficients.cosine",
            shape: &[128],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(cosine),
        },
        ExpectedTable {
            name: "_filterbank._coefficients.negative_sine",
            shape: &[128],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(negative_sine),
        },
        ExpectedTable {
            name: "_filterbank._coefficients.weight",
            shape: &[564],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(weight),
        },
        ExpectedTable {
            name: "_filterbank._coefficients.complement",
            shape: &[564],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(complement),
        },
        ExpectedTable {
            name: "_resonator._RESONATOR",
            shape: &[32],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(RESO_KERNEL.to_vec()),
        },
        ExpectedTable {
            name: "_resonator._LINEAR",
            shape: &[32],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(LINEAR_KERNEL.to_vec()),
        },
        ExpectedTable {
            name: "_resonator.kernels",
            shape: &[2, 32],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(kernels),
        },
        ExpectedTable {
            name: "_resonator.feedback",
            shape: &[2],
            dtype: "float32",
            cuda_fused_role: "direct_frontend_buffer",
            values: ExpectedValues::F32(RESO_FEEDBACK.to_vec()),
        },
        ExpectedTable {
            name: "_perceptual._GAIN",
            shape: &[128],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(PERCEPTUAL_GAIN.to_vec()),
        },
        ExpectedTable {
            name: "_perceptual._SLOPE",
            shape: &[32],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(PERCEPTUAL_SLOPE.to_vec()),
        },
        ExpectedTable {
            name: "_perceptual._NOISE",
            shape: &[128],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(noise_floor),
        },
        ExpectedTable {
            name: "_perceptual.scalars",
            shape: &[3],
            dtype: "float32",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F32(perceptual_scalars),
        },
        ExpectedTable {
            name: "_alignment.scalars",
            shape: &[2],
            dtype: "float64",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F64(alignment_scalars),
        },
        ExpectedTable {
            name: "_nsim.scalars",
            shape: &[5],
            dtype: "float64",
            cuda_fused_role: "shared_pipeline_table",
            values: ExpectedValues::F64(nsim_scalars),
        },
    ]
}

/// Glasberg & Moore (1990) ERB-rate scale: `E(f) = 21.4 * log10(4.37 * f / 1000 + 1)`.
fn glasberg_moore_erb_rate(freq_hz: f64) -> f64 {
    21.4_f64 * (4.37_f64 * freq_hz / 1000.0_f64 + 1.0_f64).log10()
}

/// Exact inverse Glasberg & Moore (1990) ERB-rate: `f(E) = (1000 / 4.37) * (10^(E / 21.4) - 1)`.
fn glasberg_moore_erb_to_hz(erb_rate: f64) -> f64 {
    (1000.0_f64 / 4.37_f64) * (10.0_f64.powf(erb_rate / 21.4_f64) - 1.0_f64)
}

/// Entry-by-entry analytical Glasberg-Moore (1990) ERB audit of `K_FREQ` (130 entries).
///
/// Verifies:
/// 1. Strict positivity, finiteness, and strict monotonicity across all 130 entries.
/// 2. Uniform Glasberg-Moore ERB-rate spacing across all 129 entries `K_FREQ[1..=129]`
///    (all 128 interior channel centers plus the upper ghost edge `K_FREQ[129] = 20352.7 Hz`),
///    anchored at `E(K_FREQ[1])` and `E(K_FREQ[128])` (`h = (E_128 - E_1) / 127 ≈ 0.319338` ERB):
///    every consecutive step `i = 1..=128` stays within `0.0005` ERB (`< 0.16%` of `h`), and
///    every entry `i = 1..=129` stays within `0.01` ERB of the linear ERB-rate grid.
/// 3. Exact characterization of the lower ghost-entry geometric-extrapolation anomaly at
///    `K_FREQ[0] = 17.858 Hz`: its ERB step `E(f[1]) - E(f[0]) ≈ 0.241381` ERB is `24.4%`
///    narrower than `h`, matching `f[1]^2 / f[2] = 17.85818 Hz` within `0.0005 Hz` rather than
///    an equal ERB step below `f[1]` (`15.797 Hz`, `> 2.0 Hz` lower), which narrows channel 0's
///    bandwidth from `8.8192 Hz` to `7.5793 Hz` (`14.06%` / `14.1%` narrower).
fn verify_channel0_bandwidth_narrowing(bw0_pinned: f64, bw0_erb: f64) -> Result<(), String> {
    if !(bw0_pinned > 0.0 && bw0_pinned.is_finite() && bw0_erb > 0.0 && bw0_erb.is_finite()) {
        return Err(format!(
            "channel 0 bandwidths must be positive and finite (pinned={bw0_pinned:?}, erb={bw0_erb:?})"
        ));
    }
    let narrowing = 1.0_f64 - bw0_pinned / bw0_erb;
    if (bw0_pinned - 7.5793_f64).abs() > 1e-3_f64
        || (bw0_erb - 8.8192_f64).abs() > 1e-3_f64
        || (narrowing - 0.1406_f64).abs() > 1e-3_f64
    {
        return Err(format!(
            "channel 0 bandwidth narrowing outside pinned bounds: pinned={bw0_pinned:.4} Hz (expected 7.5793 ± 0.001), erb={bw0_erb:.4} Hz (expected 8.8192 ± 0.001), narrowing={narrowing:.4} (expected 0.1406 ± 0.001)"
        ));
    }
    Ok(())
}

fn verify_k_freq_analytical_erb(freqs: &[f64]) -> Result<(), String> {
    if freqs.len() != 130 {
        return Err(format!("K_FREQ length mismatch: expected 130, observed {}", freqs.len()));
    }
    for (i, &f) in freqs.iter().enumerate() {
        if !(f > 0.0 && f.is_finite()) {
            return Err(format!("K_FREQ[{i}] must be positive and finite, observed {f:?}"));
        }
        if i > 0 && !(f > freqs[i - 1]) {
            return Err(format!(
                "K_FREQ not strictly increasing at index {i}: {} <= {}",
                f,
                freqs[i - 1]
            ));
        }
    }

    let e1 = glasberg_moore_erb_rate(freqs[1]);
    let e128 = glasberg_moore_erb_rate(freqs[128]);
    let h = (e128 - e1) / 127.0_f64;

    if !(0.319 < h && h < 0.320) {
        return Err(format!("unexpected interior Glasberg-Moore ERB step h={h:.6}"));
    }

    // Check uniform Glasberg-Moore ERB-rate spacing across all 128 consecutive intervals
    // spanning K_FREQ[1..=129].
    for i in 1..129 {
        let ei = glasberg_moore_erb_rate(freqs[i]);
        let e_next = glasberg_moore_erb_rate(freqs[i + 1]);
        let step = e_next - ei;
        if (step - h).abs() > 0.0005_f64 {
            return Err(format!(
                "K_FREQ ERB step anomaly at interval [{i}, {}]: step={step:.6} ERB deviates from uniform h={h:.6} ERB by {:.6} > 0.0005",
                i + 1,
                (step - h).abs()
            ));
        }
        let expected_e = e1 + ((i - 1) as f64) * h;
        if (ei - expected_e).abs() > 0.01_f64 {
            return Err(format!(
                "K_FREQ[{i}] ERB-rate {ei:.6} deviates from linear grid {expected_e:.6} by {:.6} > 0.01",
                (ei - expected_e).abs()
            ));
        }
    }
    let e129 = glasberg_moore_erb_rate(freqs[129]);
    let expected_e129 = e1 + 128.0_f64 * h;
    if (e129 - expected_e129).abs() > 0.01_f64 {
        return Err(format!(
            "K_FREQ[129] ERB-rate {e129:.6} deviates from linear grid {expected_e129:.6}"
        ));
    }

    // Verify the documented K_FREQ[0] lower ghost-entry geometric-extrapolation anomaly.
    let step0 = e1 - glasberg_moore_erb_rate(freqs[0]);
    if !(0.240 < step0 && step0 < 0.243) {
        return Err(format!(
            "K_FREQ[0] lower ghost ERB step {step0:.6} outside documented anomaly band (0.240, 0.243)"
        ));
    }
    let geom_f0 = (freqs[1] * freqs[1]) / freqs[2];
    if (freqs[0] - geom_f0).abs() > 0.0005_f64 {
        return Err(format!(
            "K_FREQ[0] ({}) disagrees with geometric extrapolation f[1]^2/f[2] ({geom_f0:.6})",
            freqs[0]
        ));
    }
    let erb_f0 = glasberg_moore_erb_to_hz(e1 - h);
    if !(freqs[0] - erb_f0 > 2.0_f64) {
        return Err(format!(
            "K_FREQ[0] ({}) should exceed equal-ERB backward extrapolation ({erb_f0:.6}) by > 2.0 Hz",
            freqs[0]
        ));
    }

    // Verify exact channel-0 bandwidth narrowing consequence.
    let bw0_pinned = (freqs[1] * freqs[2]).sqrt() - (freqs[0] * freqs[1]).sqrt();
    let bw0_erb = (freqs[1] * freqs[2]).sqrt() - (erb_f0 * freqs[1]).sqrt();
    verify_channel0_bandwidth_narrowing(bw0_pinned, bw0_erb)?;

    Ok(())
}

fn pinned_093_release() -> PinnedRelease {
    *PINNED_RELEASES
        .iter()
        .find(|rel| rel.version == PINNED_VERSION)
        .expect("0.9.3 release must be registered in verifyzimtohrli::releases::PINNED_RELEASES")
}

fn verify_receipt(r: &ConstantTablesReceipt) -> Result<(), String> {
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
    if !r.pins.modal_app_id.starts_with("ap-") || !r.pins.modal_sandbox_id.starts_with("sb-") {
        return Err("missing or malformed Modal provenance ids".into());
    }
    if !r.pins.container_image.contains("@sha256:") {
        return Err("container_image must be digest-pinned".into());
    }

    if r.gpus.len() < 2 {
        return Err(format!("expected >= 2 GPUs, observed {}", r.gpus.len()));
    }
    let mut uuids = BTreeSet::new();
    for (idx, gpu) in r.gpus.iter().enumerate() {
        if gpu.index != idx || !gpu.uuid.starts_with("GPU-") || !uuids.insert(gpu.uuid.as_str()) {
            return Err(format!("invalid or duplicate GPU metadata at index {idx}"));
        }
    }

    // Verify K_FREQ export matches pinned K_FREQ_HZ and analytical Glasberg-Moore ERB audit.
    if r.k_freq.count != 130 || r.k_freq.values_hz.len() != 130 || r.k_freq.f32_bits.len() != 130 {
        return Err(format!("unexpected k_freq export length {}", r.k_freq.count));
    }
    verify_k_freq_analytical_erb(&r.k_freq.values_hz)?;
    for (i, (&obs_f64, &pin_f64)) in r.k_freq.values_hz.iter().zip(K_FREQ_HZ.iter()).enumerate() {
        if obs_f64.to_bits() != pin_f64.to_bits() {
            return Err(format!(
                "k_freq.values_hz[{i}] mismatch: expected {pin_f64:?}, observed {obs_f64:?}"
            ));
        }
        let expected_bits = format!("{:08x}", (pin_f64 as f32).to_bits());
        if r.k_freq.f32_bits[i] != expected_bits {
            return Err(format!(
                "k_freq.f32_bits[{i}] mismatch: expected {expected_bits}, observed {}",
                r.k_freq.f32_bits[i]
            ));
        }
    }

    let expected_tables = build_independent_tables();
    if r.tables.len() != expected_tables.len() {
        return Err(format!(
            "expected {} tables, observed {}",
            expected_tables.len(),
            r.tables.len()
        ));
    }

    for (row, exp) in r.tables.iter().zip(expected_tables.iter()) {
        if row.name != exp.name {
            return Err(format!(
                "table name mismatch: expected {:?}, observed {:?}",
                exp.name, row.name
            ));
        }
        if row.shape.as_slice() != exp.shape {
            return Err(format!(
                "table {}: shape mismatch (expected {:?}, observed {:?})",
                row.name, exp.shape, row.shape
            ));
        }
        if row.dtype != exp.dtype {
            return Err(format!(
                "table {}: dtype mismatch (expected {:?}, observed {:?})",
                row.name, exp.dtype, row.dtype
            ));
        }
        if row.cuda_fused_role != exp.cuda_fused_role {
            return Err(format!(
                "table {}: cuda_fused_role mismatch (expected {:?}, observed {:?})",
                row.name, exp.cuda_fused_role, row.cuda_fused_role
            ));
        }
        if !row.all_finite {
            return Err(format!("table {}: non-finite entries reported", row.name));
        }

        let (exp_numel, exp_sha, exp_min, exp_max) = match &exp.values {
            ExpectedValues::F32(vals) => {
                assert!(vals.iter().all(|v| v.is_finite()));
                let min_v = vals.iter().copied().fold(f32::INFINITY, f32::min) as f64;
                let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                (vals.len(), sha256_f32_le(vals), min_v, max_v)
            }
            ExpectedValues::F64(vals) => {
                assert!(vals.iter().all(|v| v.is_finite()));
                let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (vals.len(), sha256_f64_le(vals), min_v, max_v)
            }
        };

        if row.numel != exp_numel {
            return Err(format!(
                "table {}: numel mismatch (expected {exp_numel}, observed {})",
                row.name, row.numel
            ));
        }
        if row.min_value.to_bits() != exp_min.to_bits()
            || row.max_value.to_bits() != exp_max.to_bits()
        {
            return Err(format!(
                "table {}: min/max mismatch (expected [{exp_min:?}, {exp_max:?}], observed [{:?}, {:?}])",
                row.name, row.min_value, row.max_value
            ));
        }

        // Verify 0-ULP full-table SHA-256 across independent Rust host, CPU, cuda:0, cuda:1, and cuda_fused.
        for (label, digest) in [
            ("cpu_sha256", &row.cpu_sha256),
            ("cuda0_torch_sha256", &row.cuda0_torch_sha256),
            ("cuda1_torch_sha256", &row.cuda1_torch_sha256),
            ("cuda0_fused_sha256", &row.cuda0_fused_sha256),
        ] {
            if !is_lower_hex(digest, 64) {
                return Err(format!("table {}: invalid {label} {digest:?}", row.name));
            }
            if digest != &exp_sha {
                return Err(format!(
                    "table {}: {label} mismatch against independent Rust reconstruction (expected {exp_sha}, observed {digest})",
                    row.name
                ));
            }
        }

        if row.cpu_vs_cuda0_mismatches != 0
            || row.cpu_vs_cuda0_max_ulp != 0
            || row.cpu_vs_cuda0_max_abs_diff != 0.0
            || row.cpu_vs_cuda1_mismatches != 0
            || row.cpu_vs_cuda1_max_ulp != 0
            || row.cpu_vs_cuda1_max_abs_diff != 0.0
            || row.cpu_vs_fused_mismatches != 0
            || row.cpu_vs_fused_max_ulp != 0
        {
            return Err(format!(
                "table {}: nonzero CPU-vs-CUDA diff (c0_ulp={}, c1_ulp={}, fused_ulp={})",
                row.name,
                row.cpu_vs_cuda0_max_ulp,
                row.cpu_vs_cuda1_max_ulp,
                row.cpu_vs_fused_max_ulp
            ));
        }

        if row.witnesses.is_empty() {
            return Err(format!("table {}: missing witness entries", row.name));
        }
        for w in &row.witnesses {
            if w.flat_index >= exp_numel {
                return Err(format!(
                    "table {}: witness index {} out of bounds ({exp_numel})",
                    row.name, w.flat_index
                ));
            }
            match &exp.values {
                ExpectedValues::F32(vals) => {
                    let v = vals[w.flat_index];
                    let exp_bits = format!("{:08x}", v.to_bits());
                    if w.bits != exp_bits || w.value.to_bits() != (v as f64).to_bits() {
                        return Err(format!(
                            "table {}[{}]: witness mismatch (expected bits {exp_bits}, observed bits {} / val {:?})",
                            row.name, w.flat_index, w.bits, w.value
                        ));
                    }
                }
                ExpectedValues::F64(vals) => {
                    let v = vals[w.flat_index];
                    let exp_bits = format!("{:016x}", v.to_bits());
                    if w.bits != exp_bits || w.value.to_bits() != v.to_bits() {
                        return Err(format!(
                            "table {}[{}]: witness mismatch (expected bits {exp_bits}, observed bits {} / val {:?})",
                            row.name, w.flat_index, w.bits, w.value
                        ));
                    }
                }
            }
        }
    }

    if r.k_freq.sha256_f32 != r.tables[0].cpu_sha256 {
        return Err("k_freq.sha256_f32 disagrees with _filterbank.FREQUENCIES_HZ digest".into());
    }

    Ok(())
}

fn load_pinned_receipt() -> Result<ConstantTablesReceipt, String> {
    serde_json::from_slice(PINNED_RECEIPT_BYTES)
        .map_err(|err| format!("parse embedded constant-tables receipt: {err}"))
}

#[test]
fn pinned_constant_tables_receipt_matches_independent_rust_zero_ulp() {
    let receipt = load_pinned_receipt().expect("pinned constant-tables receipt must parse");
    verify_receipt(&receipt).expect("pinned 0.9.3 constant-tables receipt must pass all checks");
}

#[test]
fn noise_floor_f64_accumulation_mutant_diverges_from_f32_reference() {
    let f32_floor = compute_noise_floor_f32();
    let f64_mutant = compute_noise_floor_f64_mutant();
    assert_ne!(
        sha256_f32_le(&f32_floor),
        sha256_f32_le(&f64_mutant),
        "float64 prefix-sum noise floor must diverge from Google's iterative float32 accumulation"
    );
}

#[test]
fn planted_mistake_negative_controls_fail_closed() {
    let baseline = load_pinned_receipt().expect("pinned constant-tables receipt must parse");
    verify_receipt(&baseline).expect("baseline receipt must pass");

    // Direct analytical K_FREQ ERB negative controls (independent of the receipt).
    let mut perturbed_interior = K_FREQ_HZ;
    perturbed_interior[64] += 2.0_f64;
    assert!(
        verify_k_freq_analytical_erb(&perturbed_interior)
            .unwrap_err()
            .contains("ERB step anomaly"),
        "perturbing interior K_FREQ[64] by +2.0 Hz must fail ERB step audit"
    );

    let mut erb_extrapolated_f0 = K_FREQ_HZ;
    let e1 = glasberg_moore_erb_rate(K_FREQ_HZ[1]);
    let h = (glasberg_moore_erb_rate(K_FREQ_HZ[128]) - e1) / 127.0_f64;
    erb_extrapolated_f0[0] = glasberg_moore_erb_to_hz(e1 - h);
    assert!(
        verify_k_freq_analytical_erb(&erb_extrapolated_f0)
            .unwrap_err()
            .contains("lower ghost ERB step"),
        "replacing K_FREQ[0] with equal-ERB backward extrapolation must fail pinned anomaly check"
    );

    let mut swapped_k_freq = K_FREQ_HZ;
    swapped_k_freq.swap(10, 11);
    assert!(
        verify_k_freq_analytical_erb(&swapped_k_freq)
            .unwrap_err()
            .contains("not strictly increasing"),
        "swapping adjacent K_FREQ entries must fail strict monotonicity"
    );

    // Planted negative controls for tight channel-0 bandwidth narrowing bounds
    // (rejects stale miscomputed equal-ERB bandwidth 8.594 Hz or drifted pinned bandwidth).
    assert!(
        verify_channel0_bandwidth_narrowing(7.5793_f64, 8.5940_f64)
            .unwrap_err()
            .contains("channel 0 bandwidth narrowing outside pinned bounds"),
        "wrong equal-ERB channel-0 bandwidth must fail tight narrowing check"
    );
    assert!(
        verify_channel0_bandwidth_narrowing(7.6000_f64, 8.8192_f64)
            .unwrap_err()
            .contains("channel 0 bandwidth narrowing outside pinned bounds"),
        "perturbed pinned channel-0 bandwidth must fail tight narrowing check"
    );

    type Mutator = Box<dyn Fn(&mut ConstantTablesReceipt)>;
    let controls: Vec<(&'static str, Mutator, &'static str)> = vec![
        (
            "missing-table",
            Box::new(|r| {
                r.tables.pop();
            }),
            "expected 19 tables, observed 18",
        ),
        (
            "wrong-wheel-sha256",
            Box::new(|r| {
                r.pins.wheel_sha256 = "0".repeat(64);
            }),
            "wheel_sha256 mismatch",
        ),
        (
            "tampered-decay-cpu-sha256",
            Box::new(|r| {
                r.tables[3].cpu_sha256 = "a".repeat(64);
            }),
            "cpu_sha256 mismatch against independent Rust reconstruction",
        ),
        (
            "cuda0-expf-weight-digest-drift",
            Box::new(|r| {
                r.tables[7].cuda0_torch_sha256 = "b".repeat(64);
                r.tables[7].cpu_vs_cuda0_mismatches = 1;
                r.tables[7].cpu_vs_cuda0_max_ulp = 2;
            }),
            "cuda0_torch_sha256 mismatch",
        ),
        (
            "cuda1-non-current-table-drift",
            Box::new(|r| {
                r.tables[5].cuda1_torch_sha256 = "c".repeat(64);
                r.tables[5].cpu_vs_cuda1_max_ulp = 1;
            }),
            "cuda1_torch_sha256 mismatch",
        ),
        (
            "cuda-fused-buffer-digest-drift",
            Box::new(|r| {
                r.tables[11].cuda0_fused_sha256 = "d".repeat(64);
                r.tables[11].cpu_vs_fused_max_ulp = 1;
            }),
            "cuda0_fused_sha256 mismatch",
        ),
        (
            "nonzero-ulp-flag-even-with-matching-digests",
            Box::new(|r| {
                r.tables[4].cpu_vs_cuda0_max_ulp = 1;
            }),
            "nonzero CPU-vs-CUDA diff",
        ),
        (
            "non-finite-table-flag",
            Box::new(|r| {
                r.tables[6].all_finite = false;
            }),
            "non-finite entries reported",
        ),
        (
            "wrong-table-shape",
            Box::new(|r| {
                r.tables[11].shape = vec![64];
            }),
            "shape mismatch",
        ),
        (
            "wrong-table-dtype",
            Box::new(|r| {
                r.tables[17].dtype = "float32".into();
            }),
            "dtype mismatch",
        ),
        (
            "weight-offset119-witness-tamper",
            Box::new(|r| {
                // Historical NVIDIA L4 CUDA expf drift shifted weight[119] from
                // 0x3f7d8330 to 0x3f7d832e (2 ULP) before binary64 exp rounding.
                r.tables[7].witnesses[1].bits = "3f7d832e".into();
            }),
            "witness mismatch",
        ),
        (
            "f64-noise-floor-mutant-digest",
            Box::new(|r| {
                let mutant_sha = sha256_f32_le(&compute_noise_floor_f64_mutant());
                r.tables[15].cpu_sha256 = mutant_sha.clone();
                r.tables[15].cuda0_torch_sha256 = mutant_sha.clone();
                r.tables[15].cuda1_torch_sha256 = mutant_sha.clone();
                r.tables[15].cuda0_fused_sha256 = mutant_sha;
            }),
            "cpu_sha256 mismatch against independent Rust reconstruction",
        ),
        (
            "perturbed-k-freq-in-receipt",
            Box::new(|r| {
                r.k_freq.values_hz[64] += 2.0;
            }),
            "ERB step anomaly",
        ),
    ];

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
    serde_json::from_slice::<ConstantTablesReceipt>(&baseline_roundtrip)
        .expect("round-tripped baseline JSON must deserialize cleanly");
    raw.as_object_mut()
        .expect("object")
        .insert("unexpected_extra_field".into(), serde_json::json!(true));
    let raw_bytes = serde_json::to_vec(&raw).expect("serialize tampered");
    let err = serde_json::from_slice::<ConstantTablesReceipt>(&raw_bytes)
        .expect_err("unknown JSON field must be rejected by deny_unknown_fields");
    assert!(
        err.to_string().contains("unknown field"),
        "expected 'unknown field' error from deny_unknown_fields, got: {err}"
    );
}
