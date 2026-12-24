//! Frozen Google bca3c9cd, static SSE2, GCC 14.2, contraction disabled.
//! https://github.com/turian/torchzimtohrli/issues/404
use super::{Blocked, Check, Failed, Value, digest};
use serde::Deserialize;
use std::io::Write;

pub(super) const OBSERVER: &str = "64b39be4e0af24901d1b30958e19329c2e04783b";
const SOURCE: &str = "8f79e14ef4c159f766e136368240fc2cbb11bb10fbc129248fd44c8b8cb6bf08";
const INPUT: &str = "cf2a3c21dd4761305d9ba3b532a318a62046dd083a266b1308fc54b749e289b2";
const GOOGLE: [f64; 3] = [0.013409435749053955, 0.028046607971191406, 0.01617377996444702];
const LIMIT: f64 = 1.0 / 16_777_216.0;

fn waves() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(3 * 2 * 48_000 * 4);
    for hz in [1000., 15000., 23000.] {
        let omega = std::f64::consts::TAU * hz;
        for added in [false, true] {
            for i in 0..48_000 {
                let tone = (omega * (i as f64 / 48_000.)).sin() as f32;
                let quiet = 1e-6 * tone;
                let sample = if added { quiet + 0.5 * tone } else { quiet };
                bytes.extend(sample.to_le_bytes());
            }
        }
    }
    bytes
}

pub(super) fn emit() -> Check<()> {
    let bytes = waves();
    if digest(&bytes) != INPUT {
        return Err(Blocked("quiet-band waveform generation drifted".into()));
    }
    std::io::stdout()
        .lock()
        .write_all(&bytes)
        .map_err(|e| Blocked(format!("writing quiet-band inputs: {e}")))
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Distances {
    single: [f64; 12],
    reversed_batch: [f64; 12],
    channels: [[f64; 1]; 12],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    observer_sha256: String,
    input_sha256: String,
    cpu: Distances,
    cuda: Distances,
    auto: Distances,
    fused: Distances,
}

pub(super) fn check(raw: Value, sku: &str) -> Check<()> {
    let r: Record = verifyzimtohrli::json::record_from_value(raw)
        .map_err(|e| Blocked(format!("{sku} quiet-band record: {e}")))?;
    if r.observer_sha256 != SOURCE || r.input_sha256 != INPUT {
        return Err(Blocked(format!("{sku} quiet-band observer or inputs changed")));
    }
    for (backend, scores) in [("cpu", r.cpu), ("cuda", r.cuda), ("auto", r.auto), ("fused", r.fused)] {
        check_rows(sku, backend, &scores)?;
    }
    Ok(())
}

/// Compare one backend's twelve pairs with Google, in every order and layout.
pub(super) fn check_rows(sku: &str, backend: &str, scores: &Distances) -> Check<()> {
    for (i, actual) in scores.single.into_iter().enumerate() {
        let j = 11 - i;
        let identity = matches!(i % 4, 0 | 3);
        let expected = if identity { 0. } else { GOOGLE[i / 4] };
        let tolerance = if identity { 0. } else { LIMIT };
        let batch = scores.reversed_batch[j];
        let [channel] = scores.channels[j];
        // An identical pair must give the exact zero word.
        if (actual - expected).abs() > tolerance
            || (identity && actual.to_bits() != 0)
            || batch.to_bits() != actual.to_bits()
            || channel.to_bits() != actual.to_bits()
        {
            let hz = [1000, 15000, 23000][i / 4];
            return Err(Failed(format!(
                "{sku} {backend} {hz} Hz pair {}: expected {expected} ± {tolerance}, single {actual}, batch {batch}, channel {channel}",
                i % 4
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn fixture() -> Value {
    use serde_json::json;
    let scores: Vec<_> = GOOGLE.into_iter().flat_map(|x| [0., x, x, 0.]).collect();
    let reversed: Vec<_> = scores.iter().rev().copied().collect();
    let channels: Vec<_> = reversed.iter().map(|&x| [x]).collect();
    let rows = json!({"single": scores, "reversed_batch": reversed, "channels": channels});
    json!({"observer_sha256": SOURCE, "input_sha256": INPUT,
           "cpu": rows, "cuda": rows, "auto": rows, "fused": rows})
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // One 48,000-sample binary32 waveform each, in generation order:
    // quiet then added, at 1, 15 and 23 kHz.
    const WAVES: [&str; 6] = [
        "5edb25202ad42f9757e621fc5857fc05f088210f2997b58b5198c18e0d1382df",
        "58c129ecd8c1763c132672915d7a9d3b5bbdfe808b2fcf70de2d576c197851fa",
        "362884ff290e717a7278687de349366945fb8a273a95a6cfbe7e20ed7277f6cc",
        "88e99584f64b1a3fc50cdacd6b3e4ac4a1a7fc79c5b1100c35d384abdc6e549d",
        "776bd6854c1656a0bf88eacded1e92064c18793e9739d390a17bf7231d3336bf",
        "f47a74056206ed2c559fc91e65db087766a9a4bb9be2c3b8d5350edda1ab55f5",
    ];

    #[test]
    fn exact_inputs_and_inclusive_limit() {
        let bytes = waves();
        assert_eq!(digest(&bytes), INPUT);
        assert_eq!(bytes.chunks(48_000 * 4).map(digest).collect::<Vec<_>>(), WAVES);
        for (delta, ok) in [(LIMIT, true), (-LIMIT, true), (2. * LIMIT, false)] {
            let mut raw = fixture();
            let value = json!(GOOGLE[1] + delta);
            raw["cuda"]["single"][5] = value.clone();
            raw["cuda"]["reversed_batch"][6] = value.clone();
            raw["cuda"]["channels"][6][0] = value;
            let result = check(raw, "test");
            if ok {
                result.unwrap();
            } else {
                assert!(matches!(result, Err(Failed(_))));
            }
        }
        // One identity, moved consistently in all three readings, is refused
        // on the zero requirement alone.
        let mut raw = fixture();
        raw["cpu"]["single"][4] = json!(LIMIT);
        raw["cpu"]["reversed_batch"][7] = json!(LIMIT);
        raw["cpu"]["channels"][7][0] = json!(LIMIT);
        assert!(matches!(check(raw, "test"), Err(Failed(_))));
        for negated in [&["single"][..], &["reversed_batch"], &["single", "reversed_batch", "channels"]] {
            let mut raw = fixture();
            for &field in negated {
                let value = &mut raw["cpu"][field][if field == "single" { 0_usize } else { 11 }];
                *value = if field == "channels" { json!([-0.0]) } else { json!(-0.0) };
            }
            assert!(matches!(check(raw, "test"), Err(Failed(_))), "{negated:?}");
        }
    }
}
