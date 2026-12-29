//! Filterbank overlap window coefficient claim and planted-mistake control.
//!
//! Authority: pinned `google/zimtohrli` (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`,
//! `cpp/zimt/zimtohrli.h:274-278` and `cpp/zimt/zimtohrli.cc:149`), built in the
//! pinned reference image (`adapters/reference/pins.json`: `gcc:14.2.0-bookworm`,
//! glibc 2.36, `-O3 -march=x86-64 -ffp-contract=off`).
//!
//! Companion claim for https://github.com/turian/torchzimtohrli/issues/295 and
//! https://github.com/turian/torchzimtohrli/pull/297.

use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;

const BLOCK: usize = 564;
const SLOPE: f32 = 8.0246040186567118_f32;
const SCALE: f32 = 2.0_f32 / BLOCK as f32;

// SHA-256 of the 564 little-endian IEEE-754 binary32 words from the pinned
// Google bca3c9cd reference build (-O3 -march=x86-64 -ffp-contract=off).
const PINNED_WEIGHT_SHA256: &str =
    "fa41277f6ff4940e18a30a8894c370b0d9dbcc81bc112d3dc4806ac65349c944";
const PINNED_COMPLEMENT_SHA256: &str =
    "a3c3581391cd494a94a4fdf2d896c05a4719faa10c1b0c4093bf43b75bffbeea";

const WITNESS_OFFSET: usize = 119;
const WITNESS_EXPONENT_BITS: u32 = 0xc093_f8af;
const WITNESS_EXP_BITS: u32 = 0x3c20_c440;
const WITNESS_WEIGHT_BITS: u32 = 0x3f7d_8330;
const WITNESS_COMPLEMENT_BITS: u32 = 0x3c1f_3400;

fn window_exponents() -> [f32; BLOCK] {
    std::array::from_fn(|i| {
        let position = i as f32 + 0.5_f32;
        SLOPE * (SCALE * position - 1.0_f32)
    })
}

fn window_from_exp(exp_values: &[f32; BLOCK]) -> ([f32; BLOCK], [f32; BLOCK]) {
    let mut weight = [0.0_f32; BLOCK];
    let mut complement = [0.0_f32; BLOCK];
    for i in 0..BLOCK {
        let w = 1.0_f32 / (1.0_f32 + exp_values[i]);
        weight[i] = w;
        complement[i] = 1.0_f32 - w;
    }
    (weight, complement)
}

fn sha256_f32_le(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &value in values {
        hasher.update(value.to_le_bytes());
    }
    to_hex(hasher.finalize())
}

fn verify_window_digests(weight: &[f32; BLOCK], complement: &[f32; BLOCK]) -> Result<(), String> {
    let weight_digest = sha256_f32_le(weight);
    let complement_digest = sha256_f32_le(complement);
    if weight_digest != PINNED_WEIGHT_SHA256 {
        return Err(format!(
            "weight sha256 mismatch: expected {PINNED_WEIGHT_SHA256}, observed {weight_digest}"
        ));
    }
    if complement_digest != PINNED_COMPLEMENT_SHA256 {
        return Err(format!(
            "complement sha256 mismatch: expected {PINNED_COMPLEMENT_SHA256}, observed {complement_digest}"
        ));
    }
    Ok(())
}

#[test]
fn binary64_rounded_exp_matches_pinned_google_window_and_rejects_one_ulp_exp_drift() {
    let exponents = window_exponents();
    assert_eq!(exponents[WITNESS_OFFSET].to_bits(), WITNESS_EXPONENT_BITS);

    // At these 564 exponents, binary64 exp rounded to binary32 matches
    // Google's pinned glibc std::exp(float) build at every offset.
    let exp_values: [f32; BLOCK] = exponents.map(|x| (x as f64).exp() as f32);
    assert_eq!(exp_values[WITNESS_OFFSET].to_bits(), WITNESS_EXP_BITS);

    let (weight, complement) = window_from_exp(&exp_values);
    assert_eq!(weight[WITNESS_OFFSET].to_bits(), WITNESS_WEIGHT_BITS);
    assert_eq!(complement[WITNESS_OFFSET].to_bits(), WITNESS_COMPLEMENT_BITS);
    assert_eq!(verify_window_digests(&weight, &complement), Ok(()));

    // Planted-mistake negative control: perturb exp[119] up by 1 ULP
    // (0x3c20c440 -> 0x3c20c441, matching NVIDIA L4 CUDA expf).
    // Subtraction cancellation in 1 - weight magnifies the 2-ULP weight shift
    // into an exact 128-ULP complement shift and breaks both pinned digests.
    let mut perturbed_exp = exp_values;
    perturbed_exp[WITNESS_OFFSET] = f32::from_bits(WITNESS_EXP_BITS + 1);
    assert_eq!(perturbed_exp[WITNESS_OFFSET].to_bits(), 0x3c20_c441);

    let (perturbed_weight, perturbed_complement) = window_from_exp(&perturbed_exp);
    assert_eq!(perturbed_weight[WITNESS_OFFSET].to_bits(), 0x3f7d_832e);
    assert_eq!(
        WITNESS_WEIGHT_BITS - perturbed_weight[WITNESS_OFFSET].to_bits(),
        2
    );
    assert_eq!(perturbed_complement[WITNESS_OFFSET].to_bits(), 0x3c1f_3480);
    assert_eq!(
        perturbed_complement[WITNESS_OFFSET].to_bits() - WITNESS_COMPLEMENT_BITS,
        128
    );

    assert_ne!(sha256_f32_le(&perturbed_weight), PINNED_WEIGHT_SHA256);
    assert_ne!(
        sha256_f32_le(&perturbed_complement),
        PINNED_COMPLEMENT_SHA256
    );
    assert!(verify_window_digests(&perturbed_weight, &perturbed_complement).is_err());
    assert!(verify_window_digests(&weight, &perturbed_complement).is_err());

    // Restoring exp[119] recovers both pinned reference digests.
    perturbed_exp[WITNESS_OFFSET] = f32::from_bits(WITNESS_EXP_BITS);
    let (restored_weight, restored_complement) = window_from_exp(&perturbed_exp);
    assert_eq!(
        verify_window_digests(&restored_weight, &restored_complement),
        Ok(())
    );
}
