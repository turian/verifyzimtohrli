//! Independently rejoin the private ODAQ rows and check both summaries against SciPy.
use serde::{Deserialize, de::DeserializeOwned};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

const PAIRS: usize = 210;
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
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn predictions(pairs: &[Pair], scores: Scores) -> Option<Vec<f64>> {
    if pairs.len() != PAIRS || scores.rows.len() != PAIRS {
        return None;
    }
    let mut by_id = HashMap::new();
    for row in scores.rows {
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
    let google = predictions(&pairs, read(&root.join("zimt/odaq.json"))?)?;
    let torch = predictions(&pairs, read(&root.join("torch.json"))?)?;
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
    serde_json::from_slice(&output.stdout).ok()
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
    use crate::support::Scratch;

    #[test]
    fn missing_paths_and_pair_ids_stay_private() {
        let dir = Scratch::new();
        let root = &dir.0;
        let failure = || assert_eq!(check(root, root, root), Err(PRIVATE_FAILURE));
        failure();
        fs::create_dir(root.join("odaq")).unwrap();
        fs::create_dir(root.join("zimt")).unwrap();
        fs::write(
            root.join("odaq/manifest.json"),
            r#"{"pairs":[{"id":"private","mos":1}]}"#,
        )
        .unwrap();
        fs::write(root.join("zimt/odaq.json"), r#"{"rows":[]}"#).unwrap();
        failure();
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
                    distances: [0.0, i as f64],
                })
                .collect(),
        };
        let values = predictions(&pairs, scores()).unwrap();
        assert_eq!(values[1], 0.5_f64.sqrt());
        let mut duplicate = scores();
        duplicate.rows[0].id = "0".into();
        assert!(predictions(&pairs, duplicate).is_none());
        pairs[1].id = "0".into();
        assert!(predictions(&pairs, scores()).is_none());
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
