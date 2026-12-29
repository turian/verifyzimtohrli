//! Reconstruct the observed operands in docs/budgets.md from frozen inputs
//! and frame energies. These checks never launch Torch or native code.
use super::super::{BANDS, PERCEPTUAL_GAIN, compute_noise_floor_f32, sha256_f32_le};
use super::{FIR_CASES, Pair, evidence, trace};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;

#[derive(Deserialize)]
pub(super) struct Receipt {
    cases: [Case; 3],
    fir: [Fused; 5],
    tail: [Tail; 2],
    pub(super) stereo: [[usize; 2]; 2],
}
#[derive(Deserialize)]
struct Case {
    name: String,
    input: String,
    direct: [String; 4],
    score: [f32; 4],
    cpu: [String; 5],
    cuda: [String; 5],
}
#[derive(Deserialize)]
struct Fused {
    name: String,
    lanes: [String; 2],
}
#[derive(Deserialize)]
struct Tail {
    index: usize,
    input: String,
    prefix6: [String; 3],
    score: [f32; 3],
    drive: [[u32; 2]; 2],
}

pub(super) fn receipt() -> Receipt {
    let bytes = include_bytes!("frontend-operands.json");
    assert_eq!(
        to_hex(Sha256::digest(bytes)),
        "5c8932607d8ba7d6046bbb2e96ba0abab04e1da5a87871afd47e2ea75912f48e"
    );
    serde_json::from_slice(bytes).unwrap()
}

pub(super) fn check_last_read(base: &Pair, noise: &[f32], lead: &[f32], first_unread: usize) {
    let before = trace(lead, false);
    for (i, obs) in receipt().tail.into_iter().enumerate() {
        assert_eq!(obs.index, first_unread - 1 + i);
        let mut x = lead.to_vec();
        assert_ne!(x[obs.index], 0.0);
        x[obs.index] = 0.0;
        assert_eq!(sha256_f32_le(&[noise, &x].concat()), obs.input);
        assert_eq!(base.prefix6.as_ref().unwrap(), &obs.prefix6);
        assert_eq!(base.score, obs.score);
        let after = trace(&x, false);
        let at = first_unread - 32;
        assert_eq!(
            before.iter().zip(&after).position(|(a, b)| a[4] != b[4]),
            Some(at + i)
        );
        let drive = [after[at][4].to_bits(), after[at + 1][4].to_bits()];
        assert_eq!(obs.drive, [drive; 2]);
    }
}

#[test]
fn fused_fir_tracks_both_lanes_without_the_eager_observer() {
    let (_, samples) = evidence();
    let mut rest = &samples[..];
    for ((name, n), obs) in FIR_CASES.into_iter().zip(receipt().fir) {
        assert_eq!(name, obs.name);
        let (x, tail) = rest.split_at(n);
        rest = tail;
        let mut lane = x.to_vec();
        for digest in obs.lanes {
            let prediction = |native| {
                let rows = trace(&lane, native);
                let triples = rows
                    .iter()
                    .flat_map(|r| [r[0], r[1], r[4]])
                    .collect::<Vec<_>>();
                sha256_f32_le(&triples)
            };
            assert_eq!(prediction(false), digest, "{name}");
            assert_ne!(
                prediction(true),
                digest,
                "four-lane mutant survived on {name}"
            );
            lane.reverse();
        }
    }
}

// The two-frame prefix window has a fixed divisor even along both edges.
fn window_mean(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(2 * BANDS);
    for t in 0..2 {
        let mut prefix = [0.0f32; BANDS + 1];
        for b in 0..BANDS {
            let sum = if t == 0 { x[b] } else { x[b] + x[BANDS + b] };
            prefix[b + 1] = prefix[b] + sum;
            out.push((prefix[b + 1] - prefix[(b + 1).saturating_sub(5)]) * 0.1);
        }
    }
    out
}

// Stage-major ordering matches the acquisition receipt. We supply the
// measured energy and independently reconstruct the remaining five stages.
fn downstream(energy: &[f32], native_log: bool) -> [Vec<f32>; 6] {
    assert_eq!(energy.len(), 2 * BANDS);
    assert!(energy.iter().all(|v| v.is_finite() && *v >= 0.0));
    let noise = compute_noise_floor_f32();
    let spec: Vec<_> = energy
        .iter()
        .enumerate()
        .map(|(i, &e)| {
            let k = i % BANDS;
            let power = e + noise[k];
            let rounded = f64::from(power).ln() as f32;
            // One measured C++ logf exception in this finite set. Never
            // substitute the host libm's logf for the observed glibc word.
            let log = if native_log && power.to_bits() == 0x4c04_8f6d {
                assert_eq!(i, 236);
                assert_eq!(e.to_bits(), 0x4c01_b606);
                assert_eq!(rounded.to_bits(), 0x418a_e8d5);
                f32::from_bits(0x418a_e8d4)
            } else {
                rounded
            };
            log * PERCEPTUAL_GAIN[k]
        })
        .collect();
    let mean = window_mean(&spec);
    let squares: Vec<_> = spec
        .iter()
        .zip(&mean)
        .map(|(v, m)| (v - m) * (v - m))
        .collect();
    let var = window_mean(&squares);
    let c3 = 1.9522719384622791_f32;
    let base: Vec<_> = var
        .iter()
        .map(|&v| (v + c3) / (v.sqrt() * v.sqrt() + c3))
        .collect();
    let structure = base
        .iter()
        .map(|&v| {
            // All measured bases are in the unclipped neighborhood of one.
            assert!((0x3f7f_fffd..=0x3f80_0001).contains(&v.to_bits()));
            f64::from(v).powf(f64::from(0.25808223975919764_f32)) as f32
        })
        .collect();
    [energy.to_vec(), spec, mean, var, base, structure]
}

fn fir_stages(x: &[f32], native: bool) -> [Vec<f32>; 3] {
    let rows = trace(x, native);
    [0, 1, 4].map(|i| rows.iter().map(|row| row[i]).collect())
}

fn count(rows: &[Vec<f32>; 6]) -> usize {
    let cells = &rows[5];
    assert!(
        cells
            .iter()
            .all(|x| matches!(x.to_bits(), 0x3f7f_ffff | 0x3f80_0000))
    );
    cells.iter().filter(|&&x| x < 1.0).count()
}

#[test]
fn matching_three_frontend_choices_restores_every_structure_cell() {
    let data = include_bytes!("../fixtures/filter/frontend-operands.f32le");
    assert_eq!(
        to_hex(Sha256::digest(data)),
        "0398fa378531734c15e775c8fad7b57077343567232f332d07fc047701e23717"
    );
    let values = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let names = ["t2_L25", "coord_fused_N1128", "coord_torch_N1128"];
    assert_eq!(values.len(), names.len() * (1128 + 4 * 256));
    for ((name, obs), chunk) in names
        .into_iter()
        .zip(receipt().cases)
        .zip(values.chunks_exact(1128 + 4 * 256))
    {
        let (x, bank) = chunk.split_at(1128);
        assert_eq!(name, obs.name);
        assert!(x.iter().all(|v| v.abs() <= 1.0));
        assert_eq!(obs.input, sha256_f32_le(x));
        assert_eq!(obs.score.map(f32::to_bits), [0; 4]);
        let first = name == "t2_L25";
        let native = fir_stages(x, true);
        let torch = fir_stages(x, false);
        assert_eq!(native[0][0], torch[0][0]);
        let initial = [native[1][0], torch[1][0], native[2][0], torch[2][0]];
        assert_eq!(
            initial.map(f32::to_bits),
            if first {
                [0xbeca_be18, 0xbeca_be14, 0xbec6_8b7f, 0xbec6_8b7b]
            } else {
                [0xbe4b_0a8a, 0xbe4b_0a8c, 0xbe46_5057, 0xbe46_5059]
            }
        );
        let energy = |i: usize| &bank[i * 256..(i + 1) * 256];
        let reference = downstream(energy(0), true);
        let measured = downstream(energy(1), false);
        let stream = |fir: &[Vec<f32>; 3], tail: &[Vec<f32>; 6]| {
            sha256_f32_le(&[fir.concat(), tail.concat()].concat())
        };
        assert_eq!(stream(&native, &reference), obs.direct[0]);
        for digest in &obs.direct[1..] {
            assert_eq!(&stream(&torch, &measured), digest, "{name}");
        }
        // Feed SSE2 drive, unfuse the bank, then match the three trig
        // coefficients. The last intervention must reproduce SSE2 energy.
        let drive = downstream(energy(2), false);
        let separate = downstream(energy(3), false);
        let matched = downstream(energy(0), false);
        let expected = [
            sha256_f32_le(&drive.concat()),
            sha256_f32_le(&separate.concat()),
            sha256_f32_le(&matched.concat()),
            sha256_f32_le(&matched.concat()), // direct injection of reference energy
            sha256_f32_le(&reference[1..].concat()), // reference spectrogram
        ];
        assert_eq!(obs.cpu, expected);
        assert_eq!(obs.cuda, expected);
        let counts = [&reference, &measured, &drive, &separate, &matched].map(count);
        assert_eq!(
            counts,
            if first {
                [47, 55, 44, 47, 47]
            } else {
                [33, 47, 41, 35, 33]
            }
        );
        // Matching the count alone can miss a pair of flipped cells.
        assert_eq!(
            reference[5]
                .iter()
                .zip(&separate[5])
                .filter(|(a, b)| a != b)
                .count(),
            2
        );
        assert_eq!(reference[2..], matched[2..]);
        if first {
            assert_eq!(reference[1][236].to_bits(), 0x41bb_c338);
            assert_eq!(matched[1][236].to_bits(), 0x41bb_c339);
            // Planted mistake: use a rounded binary64 log in the SSE2 trace.
            assert_ne!(stream(&native, &matched), obs.direct[0]);
            let mut corrected = matched[1].clone();
            corrected[236] = reference[1][236];
            assert_eq!(corrected, reference[1]);
        } else {
            assert_eq!(reference[1], matched[1]);
        }
    }
}
