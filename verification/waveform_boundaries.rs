//! Frozen numerical observations. We replay the FIR and check recorded full scores.
//! See docs/scientific-findings.md for the acquisition and byte layout.
use super::{BLOCK, LINEAR_KERNEL, RESO_FEEDBACK, RESO_KERNEL, sha256_f32_le};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use verifyzimtohrli::{alignment::valid_path, gradient::conditioning};

#[path = "frontend_operands.rs"]
mod frontend_operands;

const RECEIPT: &[u8] = include_bytes!("waveform-boundaries.json");
const SAMPLES: &[u8] = include_bytes!("../fixtures/filter/waveform-boundaries.f32le");
const FIR_CASES: [(&str, usize); 5] = [
    ("two_term_cross_group", 64),
    ("dense_broadband", 96),
    ("alternating_sign_cancelling", 96),
    ("near_cancelling_final_reduction", 96),
    ("chunk_crossing", 2112),
];

#[derive(Deserialize)]
struct Evidence {
    stereo: [[f32; 3]; 2],
    fir: [Fir; 5],
    pairs: [Pair; 28],
}
#[derive(Deserialize)]
struct Fir {
    name: String,
    input: String,
    native: String,
    cpu: [String; 3],
    cuda: [String; 3],
}
#[derive(Deserialize, Clone)]
struct Pair {
    name: String,
    input: String,
    frames: usize,
    path: Vec<(usize, usize)>,
    score: [f32; 3],
    fixed: Option<[f32; 3]>,
    peaks: Option<[(usize, f32); 3]>,
    prefix6: Option<[String; 3]>,
    prefix7: Option<[String; 3]>,
    overlap: Option<[[f64; 2]; 3]>,
}

fn evidence() -> (Evidence, Vec<f32>) {
    assert_eq!(
        format!("{:x}", Sha256::digest(RECEIPT)),
        "e44c0e13c251e6b03b1ba12ae813c0a21a79dde1966ab357a69d0927491b1101"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(SAMPLES)),
        "c8b1991641e2ce5aa96acedf5daf98a2fe9e723dc14f03589f74c5ddeca9aff3"
    );
    let samples: Vec<_> = SAMPLES
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert!(samples.iter().all(|v| v.abs() <= 1.0));
    (serde_json::from_slice(RECEIPT).unwrap(), samples)
}

// Static SSE2 accumulates four lanes then reverses four and two lanes.
// The eager Torch tree folds four groups of eight, then halves the lane count.
fn trace(samples: &[f32], native: bool) -> Vec<[f32; 5]> {
    let [a, b] = RESO_FEEDBACK;
    let (mut x, mut y) = (0.0f32, 0.0f32);
    (0..samples.len())
        .map(|i| {
            let dot = |taps: [f32; 32]| {
                let mut sums = [0.0f32; 8];
                let width = if native { 4 } else { 8 };
                for (j, h) in taps.into_iter().enumerate() {
                    sums[j % width] += samples.get(i + j).copied().unwrap_or(0.0) * h;
                }
                let [a, b, c, d, e, f, g, h] = sums;
                if native {
                    (a + d) + (b + c)
                } else {
                    ((a + e) + (c + g)) + ((b + f) + (d + h))
                }
            };
            let u = dot(RESO_KERNEL);
            let v = dot(LINEAR_KERNEL);
            x = (a * x + b * y) + u;
            y += x;
            [u, v, x, y, x + v]
        })
        .collect()
}

fn digest(rows: &[[f32; 5]]) -> String {
    assert!(rows.as_flattened().iter().all(|v| v.is_finite()));
    sha256_f32_le(rows.as_flattened())
}

#[test]
fn two_reduction_trees_explain_dense_fir_disagreements() {
    let (record, samples) = evidence();
    let mut rest = &samples[..];
    for ((name, n), observed) in FIR_CASES.into_iter().zip(record.fir) {
        let (wave, tail) = rest.split_at(n);
        rest = tail;
        assert_eq!(observed.name, name);
        assert_eq!(sha256_f32_le(wave), observed.input);
        let native = trace(wave, true);
        let torch = trace(wave, false);
        assert_eq!(digest(&native), observed.native, "{name}");
        for schedule in observed.cpu.iter().chain(&observed.cuda) {
            assert_eq!(&digest(&torch), schedule, "{name}");
            assert_ne!(
                &observed.native, schedule,
                "wrong reduction tree survived on {name}"
            );
        }
        // Check the first disagreeing FIR operand independently of the drive.
        let first = native
            .iter()
            .zip(&torch)
            .position(|(a, b)| a[..2] != b[..2]);
        assert_eq!(
            first,
            Some(if name == "two_term_cross_group" { 9 } else { 0 })
        );
        if name == "near_cancelling_final_reduction" {
            assert_eq!(
                (native[0][1].to_bits(), torch[0][1].to_bits()),
                (0xb8d14000, 0xb8d10000)
            );
        }
        if name == "chunk_crossing" {
            let mut reset = trace(&wave[..2048], false);
            reset.extend(trace(&wave[2048..], false));
            assert_ne!(reset[2017][..2], torch[2017][..2]);
            assert_ne!(digest(&reset), observed.cpu[1]);
        }
    }
}

fn check_pair(r: &Pair, name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(r.name, name);
    assert_eq!(a.len(), b.len());
    assert_eq!(sha256_f32_le(&[a, b].concat()), r.input, "{name}");
    assert_eq!(r.frames, a.len().div_ceil(BLOCK));
    assert!(valid_path(r.frames, r.frames, &r.path));
    for s in r.score {
        assert!((0.0..=1.0).contains(&s));
        assert!((r.score[0] - s).abs() <= 2f32.powi(-24));
    }
}

fn cancels(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x + y == 0.0)
}

#[test]
fn sign_reversal_closes_the_downmix_but_preserves_both_channel_scores() {
    let (record, _) = evidence();
    let s: Vec<_> = (0..1128)
        .map(|i| ((37 * i % 257) - 128) as f32 / 256.0)
        .collect();
    let neg: Vec<_> = s.iter().map(|x| -x).collect();
    let quiet: Vec<_> = neg.iter().map(|x| x / 2.0).collect();
    let silence: Vec<_> = s.iter().map(|x| 0.0 * x).collect();
    let downmix: Vec<_> = s.iter().zip(&neg).map(|(x, y)| (x + y) * 0.5).collect();
    assert_eq!(silence, downmix);
    let negative_zeros = |x: &[f32]| x.iter().filter(|v| v.to_bits() == 0x8000_0000).count();
    let signs = [negative_zeros(&silence), negative_zeros(&downmix)];
    assert_eq!(signs, [565, 0]);
    assert_eq!(frontend_operands::receipt().stereo, [signs; 2]);
    assert!(cancels(&s, &neg));
    assert!(!cancels(&s, &quiet));
    for (index, [score, downmix_peak, mono_score]) in record.stereo.into_iter().enumerate() {
        assert_eq!(score, 0.0);
        assert_eq!(downmix_peak, 0.0);
        assert_eq!(mono_score, record.pairs[8].score[index + 1]);
    }
    for (i, (name, b)) in [
        ("left", &s),
        ("right", &neg),
        ("mono", &silence),
        ("attenuate", &quiet),
    ]
    .into_iter()
    .enumerate()
    {
        let r = &record.pairs[i + 6];
        check_pair(r, name, &s, b);
        for score in r.score {
            if i < 2 {
                assert_eq!(score.to_bits(), 0);
            } else {
                assert!(score > 0.0);
            }
        }
    }
}

// We count a zero-based frame as reached only if the walk actually visits it.
fn last_estimate(r: &Pair) -> usize {
    r.path.last().unwrap().1
}
fn isolation(before: &Pair, after: &Pair) -> bool {
    before.peaks.is_some()
        && before.peaks == after.peaks
        && before.prefix6.is_some()
        && before.prefix6 == after.prefix6
        && last_estimate(before) == 5
        && last_estimate(after) == 6
        && before.path[..before.path.len() - 1] == after.path[..after.path.len() - 1]
        && before.score.iter().zip(after.score).all(|(a, b)| *a != b)
}

#[test]
fn perturbations_outside_the_baseline_walk_separate_scale_from_route() {
    let (record, samples) = evidence();
    let first_unread = 6 * BLOCK - 2 + 31 + 1;
    assert_eq!(first_unread, 3414);
    let tail = &samples[FIR_CASES.iter().map(|c| c.1).sum::<usize>()..];
    let (noise, tail) = tail.split_at(4096);
    let (lead, tail) = tail.split_at(4096);
    let (burst, tail) = tail.split_at(4096 - first_unread - BLOCK);
    let (tone, tail) = tail.split_at(4096);
    let (shift, end) = tail.split_at(4096);
    let mut loud = lead.to_vec();
    loud[first_unread + BLOCK..].copy_from_slice(burst);
    let mut silent = lead.to_vec();
    silent[first_unread..].fill(0.0);
    let mut read = lead.to_vec();
    read[first_unread - BLOCK..first_unread].fill(0.0);
    let mut aligned = shift.to_vec();
    aligned[first_unread..].copy_from_slice(end);
    let [base, scale, zero, control, before, after, ..] = &record.pairs;
    check_pair(base, "base", noise, lead);
    frontend_operands::check_last_read(base, noise, lead, first_unread);
    check_pair(scale, "scale", noise, &loud);
    check_pair(zero, "zero", noise, &silent);
    check_pair(control, "read", noise, &read);
    check_pair(before, "before", tone, shift);
    check_pair(after, "after", tone, &aligned);
    assert_eq!(last_estimate(base), 5);
    assert_eq!(base.path, zero.path);
    assert_eq!(base.score, zero.score);
    assert_eq!(base.prefix6, zero.prefix6);
    assert_eq!(base.peaks, zero.peaks);
    assert_ne!(base.prefix6, control.prefix6);
    assert_eq!(base.prefix7, scale.prefix7);
    assert!(base.prefix7.is_some());
    assert!(last_estimate(scale) < 7);
    assert_eq!(base.fixed.unwrap(), base.score);
    for k in 0..3 {
        assert_ne!(base.score[k], control.score[k]);
        assert!(base.peaks.unwrap()[k].0 < 6 * 128 && scale.peaks.unwrap()[k].0 >= 7 * 128);
        assert!(scale.peaks.unwrap()[k].1 > base.peaks.unwrap()[k].1);
        assert_ne!(scale.fixed.unwrap()[k], base.score[k]);
        assert_ne!(scale.fixed.unwrap()[k], scale.score[k]);
    }
    assert!(isolation(before, after));
    let mut wrong = after.clone();
    wrong.peaks = scale.peaks;
    assert!(!isolation(before, &wrong));
    wrong = after.clone();
    wrong.path = before.path.clone();
    assert!(!isolation(before, &wrong));
}

fn common_padding(rows: &[Pair]) -> bool {
    let [a, b, c] = rows else {
        return false;
    };
    a.frames == b.frames
        && b.frames + 1 == c.frames
        && b.overlap.is_some()
        && b.overlap == c.overlap
        && (0..3).all(|i| a.score[i] != b.score[i] && b.score[i] != c.score[i])
}

#[test]
fn one_more_zero_releases_the_same_overlap_into_a_new_frame() {
    let (record, _) = evidence();
    let mut runs = record.pairs[10..].chunks_exact(3);
    for k in [1, 2, 4] {
        for shift in [48, 282] {
            let triplet = runs.next().unwrap();
            let stop = k * BLOCK;
            for (r, n) in triplet.iter().zip(stop - 1..=stop + 1) {
                let mut b = vec![0.0; n];
                b[0] = 0.25;
                let mut a = b.clone();
                a[stop - shift] = 0.875;
                check_pair(r, &format!("pad{k}_{shift}_{n}"), &a, &b);
                let overlap = r.overlap.unwrap();
                for pair in overlap {
                    for (actual, expected) in pair.into_iter().zip(overlap[0]) {
                        assert!(
                            actual.is_finite()
                                && actual > 0.0
                                && (actual / expected - 1.0).abs() < 1e-6
                        );
                    }
                }
                let expected: Vec<_> = if n == 2256 && shift == 48 {
                    vec![(0, 0), (1, 1), (1, 2), (2, 2), (2, 3)]
                } else {
                    (0..r.frames).map(|i| (i, i)).collect()
                };
                assert_eq!(r.path, expected);
            }
            assert!(common_padding(triplet));
            let mut lost = triplet.to_vec();
            lost[2].overlap = Some([[0.0; 2]; 3]);
            assert!(!common_padding(&lost));
            if shift == 48 {
                for (old, new) in triplet[1].score.into_iter().zip(triplet[2].score) {
                    assert!(new - old > 0.01);
                }
            }
        }
    }
}

#[test]
fn a_nan_must_not_disappear_inside_a_maximum() {
    let bad = [0.0f32, f32::NAN, 1.0];
    let blind = bad.iter().map(|&v| f64::from(v).abs()).fold(0.0, f64::max);
    assert_eq!(blind, 1.0);
    let report = conditioning(&bad).unwrap();
    assert_eq!(report.nonfinite, 1);
    assert!(report.norms.is_none());
    assert_eq!(
        conditioning(&[0.0, 0.0, 1.0]).unwrap().norms,
        Some((1.0, 1.0))
    );
}
