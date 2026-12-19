//! Bind private Torch call observations to an already authenticated ODAQ stage.
use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, path::Path};
use verifyzimtohrli::{
    json::parse_unique_value,
    odaq::{Manifest, Pair, VERSION, valid_distance, validate_manifest},
};

// Derived structs also accept positional arrays. Require named fields and
// preserve duplicate keys for the derived deserializers to reject.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Fields<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Fields<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }
        d.deserialize_map(Fields(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    fs: u32,
    dtype: String,
    preds: Vec<String>,
    target: Vec<String>,
    distances: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Predictions {
    version: String,
    manifest_sha256: String,
    profile: String,
    device: String,
    rows: Vec<Object<Row>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    distances: [f64; 2],
}

/// Independently project a validated ODAQ manifest to its canonical blind bytes:
/// opaque first-seen trial IDs, sequential row IDs, zero MOS placeholders,
/// constant 42 ratings, and canonical compact JSON with no extra fields.
pub fn project_blind_manifest(study: &Manifest) -> Result<Vec<u8>, &'static str> {
    validate_manifest(study).map_err(|_| "invalid ODAQ manifest")?;
    let mut trials = HashMap::new();
    let mut rows = Vec::with_capacity(study.pairs.len());
    for (i, pair) in study.pairs.iter().enumerate() {
        let (trial, _) = pair.id.split_once('/').ok_or("invalid ODAQ manifest")?;
        let next = trials.len();
        let group = *trials.entry(trial).or_insert(next);
        rows.push(json!({
            "id": format!("trial{group}/row{i}.wav"),
            "reference_sha256": pair.reference_sha256,
            "estimate_sha256": pair.estimate_sha256,
            "channels": pair.channels,
            "samples_per_channel": pair.samples_per_channel,
            "ratings": 42,
            "mos": 0
        }));
    }
    serde_json::to_vec(&json!({
        "version": study.version,
        "sample_rate": study.sample_rate,
        "pairs": rows
    }))
    .map_err(|_| "invalid ODAQ manifest")
}

// Use the same join when staging the predictions and when checking them.
// The installed observer attests only to the blind bytes.
pub fn restore(
    root: &Path,
    pin: &str,
    blind_pin: &str,
    wheel: &str,
    device: &str,
) -> Result<(Vec<u8>, Vec<u8>), Box<dyn std::error::Error>> {
    let sha = |raw: &[u8]| format!("{:x}", Sha256::digest(raw));
    let read = |name: &str| fs::read(root.join(name)).map_err(|_| "missing private ODAQ evidence");
    let manifest = read("odaq/manifest.json")?;
    let blind = read("blind-input/manifest.json")?;
    if sha(&manifest) != pin || sha(&blind) != blind_pin {
        return Err("changed ODAQ manifest".into());
    }
    let study: Manifest =
        serde_json::from_slice(&manifest).map_err(|_| "invalid ODAQ manifest")?;
    let expected_blind = project_blind_manifest(&study)?;
    if blind != expected_blind {
        return Err("non-canonical blind ODAQ manifest".into());
    }
    let calls = read("torch.pending.calls.json")?;
    let raw = read("torch.pending")?;
    verify(&blind, &raw, &calls)?;
    let receipt = read("torch.pending.installed.json")?;
    let installed: Value = parse_unique_value(&receipt)?;
    let mut scores: Value = parse_unique_value(&raw)?;
    if wheel.len() != 64
        || !wheel.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        || !matches!(device, "cpu" | "cuda")
        || scores["device"] != device
        || installed != json!({
            "schema":"installed-odaq-v1", "qualification":"UNMEASURED",
            "manifest_sha256":blind_pin, "wheel_sha256":wheel, "device":device,
            "channels":420, "predictions_sha256":sha(&raw)
        })
    {
        return Err("installed blind replay mismatch".into());
    }

    // Restore only identity fields, then recheck every channel bit and call.
    scores["manifest_sha256"] = json!(pin);
    let rows = scores["rows"].as_array_mut().ok_or("missing rows")?;
    for (row, pair) in rows.iter_mut().zip(&study.pairs) {
        row["id"] = json!(pair.id);
    }
    let joined = serde_json::to_vec(&scores)?;
    verify(&manifest, &joined, &calls)?;
    let record = serde_json::to_vec(&json!({
        "schema": "blind-odaq-join-v1", "manifest_sha256": pin,
        "blind_manifest_sha256": blind_pin, "installed_sha256": sha(&receipt),
        "calls_sha256": sha(&calls), "joined_sha256": sha(&joined)
    }))?;
    Ok((joined, record))
}

fn verify(raw: &[u8], scores: &[u8], calls: &[u8]) -> Result<(), &'static str> {
    let manifest: Manifest = serde_json::from_slice(raw).map_err(|_| "invalid ODAQ manifest")?;
    validate_manifest(&manifest).map_err(|_| "invalid ODAQ manifest")?;
    let Object(scores): Object<Predictions> =
        serde_json::from_slice(scores).map_err(|_| "invalid ODAQ predictions")?;
    if scores.version != VERSION
        || scores.manifest_sha256 != format!("{:x}", Sha256::digest(raw))
        || scores.profile != "torch"
        || !matches!(scores.device.as_str(), "cpu" | "cuda")
        || scores.rows.len() != manifest.pairs.len()
    {
        return Err("wrong ODAQ prediction metadata or count");
    }

    // Keep both first-seen duration order and the manifest order within each duration.
    let mut groups: Vec<Vec<&Pair>> = Vec::new();
    let mut index = HashMap::new();
    for pair in &manifest.pairs {
        let i = index.entry(pair.samples_per_channel).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[*i].push(pair);
    }

    let calls: Vec<Object<Call>> =
        serde_json::from_slice(calls).map_err(|_| "invalid ODAQ calls")?;
    let mut calls = calls.into_iter();
    let mut returned = HashMap::new();
    for batch in groups.iter().flat_map(|group| group.chunks(14)) {
        let Object(call) = calls.next().ok_or("missing ODAQ call")?;
        if call.fs != manifest.sample_rate
            || call.dtype != "torch.float32"
            || call.preds.len() != batch.len()
            || call.target.len() != batch.len()
            || call.distances.len() != batch.len()
        {
            return Err("wrong ODAQ rate, dtype or batch size");
        }
        for (i, pair) in batch.iter().enumerate() {
            // The stage pins channel-major little-endian binary32 stereo bytes.
            if call.preds[i] != pair.estimate_sha256 || call.target[i] != pair.reference_sha256 {
                return Err("wrong ODAQ waveform or role");
            }
            let channels = call.distances[i];
            if !channels.into_iter().all(|d| valid_distance(d, false)) {
                return Err("invalid ODAQ return");
            }
            returned.insert(pair.id.as_str(), channels.map(f64::to_bits));
        }
    }
    if calls.next().is_some() {
        return Err("unexpected ODAQ call");
    }

    // The scorer restores manifest order after batching. Preserve even signed zero.
    for (pair, Object(row)) in manifest.pairs.iter().zip(scores.rows) {
        if row.id != pair.id
            || returned.remove(row.id.as_str()) != Some(row.distances.map(f64::to_bits))
        {
            return Err("wrong ODAQ output ID, order or channel value");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json, to_vec};

    #[test]
    fn interleaved_trials_and_substitutions() {
        let stereo = |n: usize, samples: usize, swap: bool| {
            let mut channels = [n as f32 / 512.0, -0.5];
            if swap {
                channels.reverse();
            }
            let mut hash = Sha256::new();
            for value in channels {
                hash.update(value.to_le_bytes().repeat(samples));
            }
            format!("{:x}", hash.finalize())
        };
        let pairs: Vec<_> = (0..210)
            .map(|i| {
                let n = if (7..14).contains(&i) { 1 } else { 2 };
                json!({
                    "id": format!("canary{}/{}.wav", i / 7, i),
                    "reference_sha256": stereo(i / 7, n, false),
                    "estimate_sha256": stereo(100 + i, n, false),
                    "channels": 2, "samples_per_channel": n, "mos": 50, "ratings": 42
                })
            })
            .collect();
        let raw = to_vec(&json!({
            "version": VERSION, "sample_rate": 48000, "pairs": pairs
        }))
        .unwrap();
        let rows: Vec<_> = pairs
            .iter()
            .enumerate()
            .map(|(i, pair)| {
                json!({
                    "id": pair["id"], "distances": [i as f64 / 256.0, 1.0]
                })
            })
            .collect();
        let scores = json!({
            "version": VERSION, "manifest_sha256": format!("{:x}", Sha256::digest(&raw)),
            "profile": "torch", "device": "cpu", "rows": rows
        });
        // First duration has 203 rows (14 full calls and a tail), second has seven.
        let order: Vec<usize> = (0..7).chain(14..210).collect();
        let tail = [7, 8, 9, 10, 11, 12, 13];
        let calls: Vec<_> = order.chunks(14).chain([tail.as_slice()])
            .map(|batch| json!({
                "fs": 48000, "dtype": "torch.float32",
                "preds": batch.iter().map(|&i| &pairs[i]["estimate_sha256"]).collect::<Vec<_>>(),
                "target": batch.iter().map(|&i| &pairs[i]["reference_sha256"]).collect::<Vec<_>>(),
                "distances": batch.iter().map(|&i| &rows[i]["distances"]).collect::<Vec<_>>()
            })).collect();
        let run = |scores: &Value, calls: &[Value]| {
            verify(&raw, &to_vec(scores).unwrap(), &to_vec(calls).unwrap())
        };
        assert_eq!(run(&scores, &calls), Ok(()));
        assert!(run(&scores, &calls[..15]).is_err());
        let mut reordered = calls.clone();
        reordered.swap(14, 15);
        assert!(run(&scores, &reordered).is_err());

        let first = &calls[0];
        for (field, replacement) in [
            ("fs", json!(44100)),
            ("dtype", json!("torch.float64")),
            ("preds", first["target"].clone()),
            ("target", first["preds"].clone()),
            ("distances", json!([])),
        ] {
            let mut bad = calls.clone();
            bad[0][field] = replacement;
            assert!(run(&scores, &bad).is_err());
        }
        let mut bad = calls.clone();
        bad[0]["preds"][0] = json!(stereo(100, 2, true));
        assert!(run(&scores, &bad).is_err());
        bad[0]["preds"] = first["preds"].clone();
        bad[0]["preds"].as_array_mut().unwrap().swap(0, 1);
        assert!(run(&scores, &bad).is_err());
        bad[0]["preds"][1] = first["preds"][1].clone();
        assert!(run(&scores, &bad).is_err());

        for distances in [json!([1, 0]), json!([-0.0, 1]), json!([0.5, 1])] {
            let mut changed = scores.clone();
            changed["rows"][0]["distances"] = distances;
            assert!(run(&changed, &calls).is_err());
        }
        let mut invalid = calls.clone();
        invalid[0]["distances"][0] = json!([0.1, 1]);
        let mut changed = scores.clone();
        changed["rows"][0]["distances"] = json!([0.1, 1]);
        assert_eq!(run(&changed, &invalid), Err("invalid ODAQ return"));
        let mut changed = scores.clone();
        changed["rows"][0]["id"] = rows[1]["id"].clone();
        assert_eq!(
            run(&changed, &calls),
            Err("wrong ODAQ output ID, order or channel value")
        );
        assert_eq!(run(&scores, &calls), Ok(()));
    }

    #[test]
    fn blind_projection_emits_only_the_frozen_observer_fields() {
        // Interleave seven passes over thirty trials, with private names in
        // reverse order so sorting them cannot reproduce first-seen IDs.
        let study = Manifest {
            version: "odaq-v1-bsu".into(),
            sample_rate: 48_000,
            pairs: (0..210u64)
                .map(|i| Pair {
                    id: format!("private{:02}/file{i}.wav", 29 - i % 30),
                    reference_sha256: format!("{:064x}", 1000 + i % 30),
                    estimate_sha256: format!("{:064x}", 2000 + i),
                    channels: 2,
                    samples_per_channel: 1 + i % 30,
                    mos: 97.125,
                    ratings: 42,
                })
                .collect(),
        };
        let bytes = project_blind_manifest(&study).unwrap();
        let mut actual = parse_unique_value(&bytes).unwrap();
        assert_eq!(bytes, to_vec(&actual).unwrap());
        let rows = actual["pairs"].take();
        assert_eq!(
            actual,
            json!({"version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": null})
        );
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 210);
        for (i, row) in rows.iter().enumerate() {
            let trial = i % 30;
            let expected = json!({
                "id": format!("trial{trial}/row{i}.wav"),
                "reference_sha256": format!("{:064x}", 1000 + trial),
                "estimate_sha256": format!("{:064x}", 2000 + i),
                "channels": 2, "samples_per_channel": 1 + trial, "mos": 0, "ratings": 42
            });
            assert_eq!(row, &expected, "blind row {i}");
        }
    }

    #[test]
    fn restore_requires_exact_canonical_blind_projection_from_authenticated_manifest() {
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct TempRoot(PathBuf);
        impl TempRoot {
            fn new() -> Self {
                static NEXT: AtomicUsize = AtomicUsize::new(0);
                loop {
                    let n = NEXT.fetch_add(1, Ordering::Relaxed);
                    let dir = std::env::temp_dir()
                        .join(format!("verifyzimtohrli-odaq-calls-{}-{n}", std::process::id()));
                    match fs::create_dir(&dir) {
                        Ok(()) => return Self(dir),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                        Err(e) => panic!("cannot create temp dir: {e}"),
                    }
                }
            }
        }
        impl Drop for TempRoot {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let dir = TempRoot::new();
        let root = &dir.0;
        fs::create_dir(root.join("odaq")).unwrap();
        fs::create_dir(root.join("blind-input")).unwrap();

        let pairs: Vec<_> = (0..210)
            .map(|i| {
                json!({
                    "id": format!("private{}/file{i}.wav", i % 30),
                    "reference_sha256": format!("{:064x}", 1000 + i % 30),
                    "estimate_sha256": format!("{:064x}", 2000 + i),
                    "channels": 2,
                    "samples_per_channel": 1,
                    "mos": 97.125,
                    "ratings": 42,
                    "extra": "private"
                })
            })
            .collect();
        let raw_manifest = to_vec(&json!({
            "version": VERSION,
            "sample_rate": 48000,
            "pairs": pairs,
            "answers": "private"
        }))
        .unwrap();
        let pin = format!("{:x}", Sha256::digest(&raw_manifest));
        fs::write(root.join("odaq/manifest.json"), &raw_manifest).unwrap();

        let study: Manifest = serde_json::from_slice(&raw_manifest).unwrap();
        let canonical_blind = project_blind_manifest(&study).unwrap();
        let wheel = "a".repeat(64);

        // Stage consistently bound blind artifacts for any candidate blind-input/manifest.json
        // so that only the independent blind-manifest projection check can reject tampering.
        let run_restore = |blind_bytes: &[u8]| {
            let blind_pin = format!("{:x}", Sha256::digest(blind_bytes));
            fs::write(root.join("blind-input/manifest.json"), blind_bytes).unwrap();
            let parsed: Value = serde_json::from_slice(blind_bytes).unwrap();
            let blind_pairs = parsed["pairs"].as_array().unwrap();
            let rows: Vec<_> = blind_pairs
                .iter()
                .enumerate()
                .map(|(i, p)| json!({"id": p["id"], "distances": [i as f64 / 256.0, 0.5]}))
                .collect();
            let pending = to_vec(&json!({
                "version": VERSION,
                "manifest_sha256": blind_pin,
                "profile": "torch",
                "device": "cpu",
                "rows": rows
            }))
            .unwrap();
            let calls: Vec<_> = blind_pairs
                .chunks(14)
                .zip(rows.chunks(14))
                .map(|(batch, scores)| {
                    json!({
                        "fs": 48000,
                        "dtype": "torch.float32",
                        "preds": batch.iter().map(|p| &p["estimate_sha256"]).collect::<Vec<_>>(),
                        "target": batch.iter().map(|p| &p["reference_sha256"]).collect::<Vec<_>>(),
                        "distances": scores.iter().map(|r| &r["distances"]).collect::<Vec<_>>()
                    })
                })
                .collect();
            let installed = to_vec(&json!({
                "schema": "installed-odaq-v1",
                "qualification": "UNMEASURED",
                "manifest_sha256": blind_pin,
                "wheel_sha256": wheel,
                "device": "cpu",
                "channels": 420,
                "predictions_sha256": format!("{:x}", Sha256::digest(&pending))
            }))
            .unwrap();
            fs::write(root.join("torch.pending"), &pending).unwrap();
            fs::write(root.join("torch.pending.calls.json"), to_vec(&calls).unwrap()).unwrap();
            fs::write(root.join("torch.pending.installed.json"), &installed).unwrap();
            restore(root, &pin, &blind_pin, &wheel, "cpu")
        };

        // Positive control: canonical blind manifest passes and restores all original IDs.
        let (joined, _) = run_restore(&canonical_blind).unwrap();
        let joined_val: Value = serde_json::from_slice(&joined).unwrap();
        assert_eq!(joined_val["manifest_sha256"], pin);
        assert_eq!(joined_val["rows"][0]["id"], "private0/file0.wav");

        let canonical_val: Value = serde_json::from_slice(&canonical_blind).unwrap();

        // Planted mistake 1: extra top-level JSON field.
        let mut extra_top = canonical_val.clone();
        extra_top["leak"] = json!("private");
        assert_eq!(
            run_restore(&to_vec(&extra_top).unwrap()).unwrap_err().to_string(),
            "non-canonical blind ODAQ manifest"
        );

        // Planted mistake 2: extra per-pair JSON field.
        let mut extra_pair = canonical_val.clone();
        extra_pair["pairs"][0]["extra"] = json!("private");
        assert_eq!(
            run_restore(&to_vec(&extra_pair).unwrap()).unwrap_err().to_string(),
            "non-canonical blind ODAQ manifest"
        );

        // Planted mistake 3: leaked original trial identifier across a whole valid trial.
        let mut leaked_trial = canonical_val.clone();
        for i in (0..210).step_by(30) {
            leaked_trial["pairs"][i]["id"] = json!(format!("private0/row{i}.wav"));
        }
        assert_eq!(
            run_restore(&to_vec(&leaked_trial).unwrap()).unwrap_err().to_string(),
            "non-canonical blind ODAQ manifest"
        );

        // Planted mistake 4: reordered trial groups (swap trial0 and trial1 labels).
        let mut reordered_trials = canonical_val.clone();
        for i in (0..210).step_by(30) {
            reordered_trials["pairs"][i]["id"] = json!(format!("trial1/row{i}.wav"));
            reordered_trials["pairs"][i + 1]["id"] = json!(format!("trial0/row{}.wav", i + 1));
        }
        assert_eq!(
            run_restore(&to_vec(&reordered_trials).unwrap()).unwrap_err().to_string(),
            "non-canonical blind ODAQ manifest"
        );

        // Planted mistake 5: reordered pair rows within a trial.
        let mut reordered_rows = canonical_val.clone();
        reordered_rows["pairs"].as_array_mut().unwrap().swap(0, 30);
        assert_eq!(
            run_restore(&to_vec(&reordered_rows).unwrap()).unwrap_err().to_string(),
            "non-canonical blind ODAQ manifest"
        );

        // Planted mistake 6: non-placeholder MOS ratings (real MOS and non-canonical 0.0).
        for bad_mos in [json!(97.125), json!(50), json!(0.0)] {
            let mut leaked_mos = canonical_val.clone();
            leaked_mos["pairs"][0]["mos"] = bad_mos;
            assert_eq!(
                run_restore(&to_vec(&leaked_mos).unwrap()).unwrap_err().to_string(),
                "non-canonical blind ODAQ manifest"
            );
        }

        // Planted mistake 7: unblinded authenticated manifest passed directly as blind input.
        assert_eq!(
            run_restore(&raw_manifest).unwrap_err().to_string(),
            "non-canonical blind ODAQ manifest"
        );

        // Planted mistake 8: non-canonical trailing whitespace.
        let mut padded = canonical_blind.clone();
        padded.push(b'\n');
        assert_eq!(
            run_restore(&padded).unwrap_err().to_string(),
            "non-canonical blind ODAQ manifest"
        );

        // Restoring canonical blind bytes succeeds cleanly.
        assert!(run_restore(&canonical_blind).is_ok());
    }
}
