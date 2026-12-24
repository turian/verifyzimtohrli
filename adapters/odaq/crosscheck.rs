//! Independently rejoin the private ODAQ rows and check both summaries against SciPy.
use serde::{Deserialize, de::DeserializeOwned};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use verifyzimtohrli::json::parse_record;

const PAIRS: usize = 210;
const GOOGLE_SCALE: f64 = (1 << 24) as f64;
const PRIVATE_FAILURE: &str = "Private ODAQ cross-check failed";

#[derive(Deserialize)]
struct Manifest {
    pairs: Vec<Pair>,
}

#[derive(Deserialize)]
struct Pair {
    id: String,
    mos: f64,
}

#[derive(Deserialize)]
struct Scores {
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Row {
    id: String,
    distances: [f64; 2],
}

#[derive(Deserialize)]
struct Summary {
    profile: String,
    pairs: usize,
    spearman_signed: f64,
    spearman_abs: f64,
}

fn read<T: DeserializeOwned>(path: &Path) -> Option<T> {
    parse_record(&fs::read(path).ok()?).ok()
}

// Check the raw channel distance domain locally to stay independent of the library crate.
fn valid_distance(d: f64, google: bool) -> bool {
    (0.0..=1.0).contains(&d)
        && f64::from(d as f32) == d
        && (!google || (d * GOOGLE_SCALE).fract() == 0.0)
}

fn predictions(pairs: &[Pair], scores: Scores, google: bool) -> Option<Vec<f64>> {
    if pairs.len() != PAIRS
        || scores.rows.len() != PAIRS
        || !pairs
            .iter()
            .all(|p| (0.0..=100.0).contains(&p.mos) && !p.mos.is_sign_negative())
    {
        return None;
    }
    let mut by_id = HashMap::new();
    for row in scores.rows {
        if !row.distances.into_iter().all(|d| valid_distance(d, google)) {
            return None;
        }
        let rms = (row.distances.iter().map(|d| d * d).sum::<f64>() / 2.0).sqrt();
        if !rms.is_finite() || by_id.insert(row.id, rms).is_some() {
            return None;
        }
    }
    pairs.iter().map(|p| by_id.remove(&p.id)).collect()
}

fn observe(root: &Path, python: &Path, observer: &Path) -> Option<[f64; 2]> {
    let Manifest { pairs } = read(&root.join("odaq/manifest.json"))?;
    let mos = pairs.iter().map(|p| p.mos).collect::<Vec<_>>();
    let google = predictions(&pairs, read(&root.join("zimt/odaq.json"))?, true)?;
    let torch = predictions(&pairs, read(&root.join("torch.json"))?, false)?;
    let input = serde_json::to_vec(&[mos, google, torch]).ok()?;

    // Neither trial IDs nor summaries go to the observer. Keep diagnostics private.
    let mut child = Command::new(python)
        .arg("-IB")
        .arg(observer)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let sent = child.stdin.take()?.write_all(&input);
    let output = child.wait_with_output().ok()?;
    if sent.is_err() || !output.status.success() {
        return None;
    }
    parse_record(&output.stdout).ok()
}

fn agrees(summary: &Summary, profile: &str, rho: f64) -> bool {
    summary.profile == profile
        && summary.pairs == PAIRS
        && (rho - summary.spearman_signed).abs() <= 1e-12
        && (rho.abs() - summary.spearman_abs).abs() <= 1e-12
}

pub fn check(root: &Path, python: &Path, observer: &Path) -> Result<(), &'static str> {
    let ranks = observe(root, python, observer).ok_or(PRIVATE_FAILURE)?;
    for (profile, rho) in ["google", "torch"].into_iter().zip(ranks) {
        let summary = read(&root.join(format!("{profile}-summary.json"))).ok_or(PRIVATE_FAILURE)?;
        if !agrees(&summary, profile, rho) {
            return Err(match profile {
                "google" => "google study disagrees with the independent rank calculation",
                _ => "torch study disagrees with the independent rank calculation",
            });
        }
    }
    for profile in ["google", "torch"] {
        println!("{profile} 210 complete stereo rows, signed and absolute rank checks passed");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_only_named_fields_and_unique_keys() {
        let path = std::env::temp_dir().join(format!(
            "crosscheck-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let summary = |text: &str| {
            fs::write(&path, text).unwrap();
            read::<Summary>(&path)
        };
        let good = r#"{"profile":"torch","pairs":210,"spearman_signed":-0.5,"spearman_abs":0.5}"#;
        assert!(agrees(&summary(good).unwrap(), "torch", -0.5));
        for bad in [
            // Without names, nothing shows which correlation is signed.
            r#"["torch",210,-0.5,0.5]"#.to_owned(),
            good.replacen('{', r#"{"device":"cuda","device":"cpu","#, 1),
        ] {
            // Serde alone accepts each of these.
            assert!(agrees(&serde_json::from_str(&bad).unwrap(), "torch", -0.5));
            assert!(summary(&bad).is_none(), "{bad}");
        }
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn reorders_stereo_rows_and_rejects_duplicate_ids() {
        let mut pairs: Vec<_> = (0..PAIRS)
            .map(|i| Pair {
                id: i.to_string(),
                mos: 1.0,
            })
            .collect();
        let scores = || Scores {
            rows: (0..PAIRS)
                .rev()
                .map(|i| Row {
                    id: i.to_string(),
                    distances: [0.0, i as f64 / 256.0],
                })
                .collect(),
        };
        let values = predictions(&pairs, scores(), true).unwrap();
        assert_eq!(values[1], 0.5_f64.sqrt() / 256.0);
        let mut duplicate = scores();
        duplicate.rows[0].id = "0".into();
        assert!(predictions(&pairs, duplicate, true).is_none());
        pairs[1].id = "0".into();
        assert!(predictions(&pairs, scores(), true).is_none());
    }

    #[test]
    fn rejects_invalid_channel_distances_and_nonfinite_mos() {
        let pairs = || {
            (0..PAIRS)
                .map(|i| Pair {
                    id: i.to_string(),
                    mos: 50.0,
                })
                .collect::<Vec<_>>()
        };
        let scores = || Scores {
            rows: (0..PAIRS)
                .map(|i| Row {
                    id: i.to_string(),
                    distances: [0.25, 0.5],
                })
                .collect(),
        };
        let base_pairs = pairs();
        assert!(predictions(&base_pairs, scores(), true).is_some());
        assert!(predictions(&base_pairs, scores(), false).is_some());

        // Negating both channels preserves RMS but violates the distance domain.
        let mut negated = scores();
        negated.rows[0].distances = [-0.25, -0.5];
        assert!(predictions(&base_pairs, negated, true).is_none());
        let mut negated_torch = scores();
        negated_torch.rows[0].distances = [-0.25, -0.5];
        assert!(predictions(&base_pairs, negated_torch, false).is_none());

        for bad in [
            -0.25,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from(1.0_f32.next_up()),
            0.5_f64.next_up(),
            2.0,
        ] {
            for google in [true, false] {
                for channel in 0..2 {
                    let mut altered = scores();
                    altered.rows[0].distances[channel] = bad;
                    assert!(
                        predictions(&base_pairs, altered, google).is_none(),
                        "google={google}, channel={channel}, bad={bad}"
                    );
                }
            }
        }

        let off_lattice = 2.0_f64.powi(-25);
        let mut google_bad = scores();
        google_bad.rows[0].distances[0] = off_lattice;
        assert!(predictions(&base_pairs, google_bad, true).is_none());
        let mut torch_ok = scores();
        torch_ok.rows[0].distances[0] = off_lattice;
        assert!(predictions(&base_pairs, torch_ok, false).is_some());

        // A row for no known pair would not change the correlation. Reject it anyway.
        let mut unknown = scores();
        unknown.rows.push(Row {
            id: "unknown".into(),
            distances: [0.25, 0.5],
        });
        assert!(predictions(&base_pairs, unknown, true).is_none());

        for bad_mos in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.0, 101.0] {
            let mut bad_pairs = pairs();
            bad_pairs[0].mos = bad_mos;
            assert!(
                predictions(&bad_pairs, scores(), true).is_none(),
                "mos={bad_mos}"
            );
        }
        assert!(predictions(&base_pairs, scores(), true).is_some());
    }

    // The production copy stays independent of the crate. Only this test links them.
    #[test]
    fn local_distance_domain_matches_the_library() {
        let step = 2.0_f64.powi(-24);
        for d in [
            -1.0,
            -step,
            -0.0,
            0.0,
            step / 2.0,
            step,
            0.25,
            0.5_f64.next_up(),
            1.0 - step,
            1.0,
            f64::from(1.0_f32.next_up()),
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            for google in [false, true] {
                assert_eq!(
                    valid_distance(d, google),
                    verifyzimtohrli::odaq::valid_distance(d, google),
                    "d={d}, google={google}"
                );
            }
        }
    }

    #[test]
    fn checks_profile_count_sign_and_magnitude_separately() {
        let mut summary = Summary {
            profile: "torch".into(),
            pairs: PAIRS,
            spearman_signed: -0.5,
            spearman_abs: 0.5,
        };
        assert!(agrees(&summary, "torch", -0.5 + 1e-13));
        assert!(!agrees(&summary, "torch", -0.5 + 2e-12));
        assert!(!agrees(&summary, "google", -0.5));
        assert!(!agrees(&summary, "torch", 0.5));
        summary.spearman_abs = -0.5;
        assert!(!agrees(&summary, "torch", -0.5));
        summary.spearman_abs = 0.5;
        summary.pairs -= 1;
        assert!(!agrees(&summary, "torch", -0.5));
    }
}
