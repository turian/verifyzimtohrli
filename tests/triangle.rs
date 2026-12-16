//! Per-channel Distance on mono waveforms. <https://github.com/turian/verifyzimtohrli/issues/212>
use serde_json::{Value, json};
use std::fs::{self, File};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use verifyzimtohrli::schema::Array;

// Fixed before replay. Flag large differences separately from any strict failure.
// This reporting threshold is not an error bound for the ideal real-valued score.
const MARGIN: f64 = 1e-5;
const SAMPLES: usize = 16 * 564;
const GRID: [(usize, f32); 7] = [
    (15, 0.25),
    (15, 0.0), // Known zero-distance pair.
    (14, 0.25),
    (14, 0.5),
    (14, -0.25),
    (15, 0.125),
    (15, 0.5),
];

fn triangle_excess(xy: f64, yz: f64, xz: f64) -> f64 {
    // The ordered triangle inequality is d(x,z) <= d(x,y) + d(y,z).
    xz - (xy + yz)
}

#[test]
fn triangle_controls() {
    assert_eq!(triangle_excess(0.25, 0.5, 0.75), 0.0);
    assert!(triangle_excess(0.25, 0.5, 0.625) < 0.0);
    assert!(triangle_excess(0.0, 0.25, 0.5) > MARGIN);
    assert!(triangle_excess(0.0, 0.5, 0.25) < 0.0);
}

// Reuse the staged observer with a separate inventory. The worker sees only inputs.
fn observe() -> Vec<Vec<f64>> {
    let temp = PathBuf::from(std::env::var_os("RUNNER_TEMP").unwrap());
    let dir = temp.join("triangles");
    fs::create_dir(&dir).unwrap();
    let owner = dir.metadata().unwrap();
    let inputs = dir.join("inputs");
    fs::create_dir(&inputs).unwrap();
    let waves = GRID.map(|(block, amplitude)| {
        let mut samples = vec![0.0; SAMPLES];
        samples[31] = 1.0;
        samples[block * 564 + 31] = amplitude;
        Array::waveform(1, &samples).unwrap()
    });
    let mut inventory = vec![];
    for (i, a) in waves.iter().enumerate() {
        for (j, b) in waves.iter().enumerate() {
            let id = format!("{i}-{j}");
            let file = File::create_new(inputs.join(format!("{id}.json"))).unwrap();
            serde_json::to_writer(
                file,
                &json!({"sample_rate":48000,"units":"normalized",
                "reference":a,"estimate":b}),
            )
            .unwrap();
            inventory.push(json!({"id":id,"shape":a.shape,
                "reference_sha256":a.sha256,"estimate_sha256":b.sha256}));
        }
    }
    let manifest = dir.join("inventory.json");
    serde_json::to_writer(File::create_new(&manifest).unwrap(), &inventory).unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../adapters/reference/pins.json")).unwrap();
    let result = Command::new("docker")
        .args([
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--cap-drop=ALL",
            "--user",
            &format!("{}:{}", owner.uid(), owner.gid()),
            "-e",
            "HOME=/tmp",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=1",
            "-v",
            &format!(
                "{}/adapters/reference:/adapter:ro",
                env!("CARGO_MANIFEST_DIR")
            ),
            "-v",
            &format!("{}/zimt:/stage:ro", temp.display()),
            "-v",
            &format!("{}:/inventory.json:ro", manifest.display()),
            "-v",
            &format!("{}:/fixtures:ro", inputs.display()),
            "-w",
            "/stage",
            pins["image"].as_str().unwrap(),
            "/stage/python/bin/python3.13",
            "-I",
            "-B",
            "/adapter/observe.py",
            "--worker",
            "google_latest",
            "/fixtures",
        ])
        .stderr(Stdio::inherit())
        .output()
        .unwrap();
    assert!(result.status.success());
    let evidence: Value = serde_json::from_slice(&result.stdout).unwrap();
    let rows = evidence["rows"].as_array().unwrap();
    assert_eq!(rows.len(), inventory.len());
    let mut distances = vec![];
    for (row, expected) in rows.iter().zip(inventory) {
        for field in ["id", "reference_sha256", "estimate_sha256"] {
            assert_eq!(row[field], expected[field]);
        }
        assert_eq!(row["channel"], 0);
        assert_eq!(row["samples"], SAMPLES);
        let d = row["distance"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&d));
        distances.push(d);
    }
    distances
        .chunks_exact(waves.len())
        .map(<[f64]>::to_vec)
        .collect()
}

#[test]
#[ignore = "requires the staged Google scorer in the native reference job"]
fn waveform_triangles() {
    let d = observe();
    let mut failures = 0;
    let mut large = 0;
    let mut reverse = 0;
    let mut asymmetric = 0;
    for (x, row) in d.iter().enumerate() {
        println!("{x} {:?} {row:?}", GRID[x]);
        for (y, other) in d.iter().enumerate() {
            if x < y && row[y] != other[x] {
                asymmetric += 1;
            }
            for z in 0..d.len() {
                let excess = triangle_excess(row[y], other[z], row[z]);
                if excess > 0.0 {
                    failures += 1;
                }
                if excess > MARGIN {
                    if large == 0 {
                        println!("First large failure {x} {y} {z} excess {excess}");
                    }
                    large += 1;
                }
                if (row[z] - other[z]).abs() > row[y] {
                    reverse += 1;
                }
            }
        }
    }
    println!(
        "{failures} strict failures, {large} over {MARGIN}, {reverse} reverse bound failures, {asymmetric} asymmetric pairs"
    );
    // Replay the observations from the frozen grid, including the unexpected
    // second zero. A pseudometric permits distinct inputs at distance zero,
    // but two zero legs force the third to be zero too.
    assert_eq!(d[0][1], 0.0);
    assert_eq!(d[1][2], 0.0);
    assert_eq!((d[3][1], d[1][5]), (0.0, 0.0));
    assert!(triangle_excess(d[3][1], d[1][5], d[3][5]) > MARGIN);
    assert!(d.iter().enumerate().all(|(i, row)| row[i] == 0.0));
    assert_eq!((failures, large, reverse, asymmetric), (42, 42, 84, 0));
}
