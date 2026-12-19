//! Per-channel Distance on mono waveforms. <https://github.com/turian/verifyzimtohrli/issues/212>
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};
use verifyzimtohrli::schema::Array;

#[path = "../adapters/reference/bubblewrap.rs"]
mod bubblewrap;

// Fixed before replay. Flag large differences separately from any strict failure.
// This reporting threshold is not an error bound for the ideal real-valued score.
const MARGIN: f64 = 1e-5;
const SAMPLES: usize = 16 * 564;
const WORKER_RLIMIT_AS_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const WORKER_TIMEOUT_SECS: u64 = 120;
const HOST_WORKER_TIMEOUT: Duration = Duration::from_secs(180);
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

fn worker_docker_args(
    uid: u32,
    gid: u32,
    manifest_dir: &str,
    temp: &Path,
    manifest: &Path,
    inputs: &Path,
    image: &str,
) -> Vec<String> {
    let mut args = vec![
        "run".to_owned(),
        "--rm".to_owned(),
        format!("--cidfile={}", manifest.with_extension("cid").display()),
        "--pull=never".to_owned(),
        "--network=none".to_owned(),
        "--cap-drop=ALL".to_owned(),
        "--user".to_owned(),
        format!("{uid}:{gid}"),
        "-e".to_owned(),
        "HOME=/tmp".to_owned(),
        "-e".to_owned(),
        "OPENBLAS_NUM_THREADS=1".to_owned(),
        "-e".to_owned(),
        "OMP_NUM_THREADS=1".to_owned(),
        "-v".to_owned(),
        format!("{manifest_dir}/adapters/reference:/adapter:ro"),
        "-v".to_owned(),
        format!("{}/zimt:/stage:ro", temp.display()),
        "-v".to_owned(),
        format!("{}:/inventory.json:ro", manifest.display()),
        "-v".to_owned(),
        format!("{}:/fixtures:ro", inputs.display()),
        "-w".to_owned(),
        "/stage".to_owned(),
        image.to_owned(),
    ];
    args.extend(worker_args());
    args
}

fn worker_args() -> Vec<String> {
    vec![
        "timeout".to_owned(),
        "--kill-after=5s".to_owned(),
        format!("{WORKER_TIMEOUT_SECS}s"),
        "prlimit".to_owned(),
        format!("--as={WORKER_RLIMIT_AS_BYTES}"),
        "--".to_owned(),
        "/stage/python/bin/python3.13".to_owned(),
        "-I".to_owned(),
        "-B".to_owned(),
        "/adapter/observe.py".to_owned(),
        "--worker".to_owned(),
        "google_latest".to_owned(),
        "/fixtures".to_owned(),
    ]
}

#[test]
fn worker_docker_command_enforces_timeout_and_rlimit_as() {
    let args = worker_docker_args(
        1000,
        1000,
        "/repo",
        Path::new("/tmp/runner"),
        Path::new("/tmp/runner/inv.json"),
        Path::new("/tmp/runner/inputs"),
        "example@sha256:0000",
    );
    let tail = &args[args.len() - 13..];
    assert_eq!(args[2], "--cidfile=/tmp/runner/inv.cid");
    assert_eq!(
        tail,
        [
            "timeout",
            "--kill-after=5s",
            &format!("{WORKER_TIMEOUT_SECS}s"),
            "prlimit",
            &format!("--as={WORKER_RLIMIT_AS_BYTES}"),
            "--",
            "/stage/python/bin/python3.13",
            "-I",
            "-B",
            "/adapter/observe.py",
            "--worker",
            "google_latest",
            "/fixtures",
        ]
    );
}

// Killing the Docker client alone can leave the daemon's worker running.
// Read its exact ID from the fresh host-side inventory directory.
fn stop_container(cidfile: &Path) -> Result<(), String> {
    let cid = fs::read_to_string(cidfile).map_err(|e| format!("read worker ID: {e}"))?;
    let cid = cid.trim();
    if cid.len() != 64 || !cid.bytes().all(|x| x.is_ascii_hexdigit()) {
        return Err("invalid worker ID".into());
    }
    for args in [["stop", "--time=3", cid], ["rm", "--force", cid]] {
        if Command::new("timeout")
            .args(["--kill-after=2s", "10s", "docker"])
            .args(args)
            .status()
            .is_ok_and(|status| status.success())
        {
            return Ok(());
        }
    }
    Err("could not stop or remove timed-out Docker worker".into())
}

fn wait_for_worker(
    child: &mut Child,
    docker_cidfile: Option<&Path>,
    timeout: Duration,
) -> Result<ExitStatus, String> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            return Ok(status);
        }
        if Instant::now() >= deadline {
            // Bubblewrap uses --die-with-parent in its own PID namespace.
            // Only the Docker client leaves work with a separate daemon.
            let cleanup = docker_cidfile.map(stop_container).transpose();
            let _ = child.kill();
            let _ = child.wait();
            cleanup?;
            return Err(format!("native worker timed out after {}s", timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn timeout_without_a_container_reaps_only_the_worker() {
    let mut child = Command::new("/bin/sleep").arg("10").spawn().unwrap();
    let err = wait_for_worker(&mut child, None, Duration::ZERO).unwrap_err();
    assert!(err.contains("timed out"), "{err}");
    assert!(child.try_wait().unwrap().is_some());
}

#[test]
#[ignore = "requires the staged native worker in the reference job"]
fn host_timeout_stops_the_native_worker() {
    let temp = PathBuf::from(std::env::var_os("RUNNER_TEMP").unwrap());
    if let Some(binary) = std::env::var_os("NATIVE_DEVBOX_BWRAP") {
        let mut child = bubblewrap::sandbox(Path::new(&binary), &temp.join("zimt"), false)
            .args(["--chdir", "/stage", "--", "sleep", "60"])
            .spawn()
            .unwrap();
        let err = wait_for_worker(&mut child, None, Duration::from_millis(500)).unwrap_err();
        assert!(err.contains("timed out"), "{err}");
        assert!(child.try_wait().unwrap().is_some());
        return;
    }
    let cidfile = temp.join("triangle-timeout.cid");
    let pins: Value = serde_json::from_str(include_str!("../adapters/reference/pins.json")).unwrap();
    let mut child = Command::new("docker")
        .args(["run", "--rm", "--pull=never", "--network=none", "--cap-drop=ALL"])
        .arg("--cidfile")
        .arg(&cidfile)
        .args([pins["image"].as_str().unwrap(), "sleep", "60"])
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    let cid = loop {
        if let Ok(id) = fs::read_to_string(&cidfile)
            && id.trim().len() == 64
        {
            break id.trim().to_owned();
        }
        assert!(Instant::now() < deadline && child.try_wait().unwrap().is_none());
        std::thread::sleep(Duration::from_millis(20));
    };
    let running = || {
        let out = Command::new("docker")
            .args(["ps", "--quiet", "--no-trunc", "--filter", &format!("id={cid}")])
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap().trim() == cid
    };
    while !running() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(50));
    }
    let err = wait_for_worker(&mut child, Some(&cidfile), Duration::ZERO).unwrap_err();
    assert!(err.contains("timed out"), "{err}");
    assert!(!running());
}

// Reuse the staged observer with a separate inventory. The worker sees only inputs.
fn observe(name: &str, waves: &[Array]) -> Vec<Vec<f64>> {
    let temp = PathBuf::from(std::env::var_os("RUNNER_TEMP").unwrap());
    let dir = temp.join(name);
    fs::create_dir(&dir).unwrap();
    let owner = dir.metadata().unwrap();
    let inputs = dir.join("inputs");
    fs::create_dir(&inputs).unwrap();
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
    let (mut worker, docker_cidfile) = if let Some(binary) = std::env::var_os("NATIVE_DEVBOX_BWRAP") {
        let mut cmd = bubblewrap::sandbox(Path::new(&binary), &temp.join("zimt"), false);
        cmd.arg("--ro-bind")
            .arg(&manifest)
            .arg("/inventory.json")
            .arg("--ro-bind")
            .arg(&inputs)
            .arg("/fixtures")
            .args(["--chdir", "/stage", "--"])
            .args(worker_args());
        (cmd, None)
    } else {
        let pins: Value =
            serde_json::from_str(include_str!("../adapters/reference/pins.json")).unwrap();
        let mut cmd = Command::new("docker");
        cmd.args(worker_docker_args(
            owner.uid(),
            owner.gid(),
            env!("CARGO_MANIFEST_DIR"),
            &temp,
            &manifest,
            &inputs,
            pins["image"].as_str().unwrap(),
        ));
        (cmd, Some(manifest.with_extension("cid")))
    };
    let mut child = worker
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let mut child_stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        child_stdout.read_to_end(&mut buf).map(|_| buf)
    });
    let status = wait_for_worker(&mut child, docker_cidfile.as_deref(), HOST_WORKER_TIMEOUT)
        .unwrap_or_else(|err| panic!("{name}: {err}"));
    let stdout = reader.join().unwrap().unwrap();
    assert!(status.success(), "native worker failed with {status}");
    let evidence: Value = serde_json::from_slice(&stdout).unwrap();
    let rows = evidence["rows"].as_array().unwrap();
    assert_eq!(rows.len(), inventory.len());
    let mut distances = vec![];
    for (row, expected) in rows.iter().zip(inventory) {
        for field in ["id", "reference_sha256", "estimate_sha256"] {
            assert_eq!(row[field], expected[field]);
        }
        assert_eq!(row["channel"], 0);
        assert_eq!(row["samples"], expected["shape"][1]);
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
    let waves = GRID.map(|(block, amplitude)| {
        let mut samples = vec![0.0; SAMPLES];
        samples[31] = 1.0;
        samples[block * 564 + 31] = amplitude;
        Array::waveform(1, &samples).unwrap()
    });
    let d = observe("triangles", &waves);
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

    // https://github.com/turian/verifyzimtohrli/issues/219
    // The mutual zero pair 0,2 reverses the order of two other clips.
    // We checked symmetry above, so the reversal holds in either slot.
    assert_eq!(d[0][2], 0.0);
    for i in [0, 2] {
        for j in [3, 5] {
            assert!(d[i][j] > 0.0 && d[i][j] < 1.0);
        }
    }
    assert!(d[0][3] < d[0][5] && d[2][3] > d[2][5]);

    // With v = (1,-2,1) on clips (6,0,5), vᵀDv is strictly positive.
    // Squared Hilbert distances would give -2 times a squared norm.
    let (a, b, c) = (d[6][0], d[0][5], d[6][5]);
    assert!(a > 0.0 && b > 0.0 && c > 2.0 * (a + b));
}

// https://github.com/turian/verifyzimtohrli/issues/239
#[test]
#[ignore = "requires the staged Google scorer in the native reference job"]
fn adjacent_peaks_fail_zero_substitution() {
    let mut a = vec![0.0; 13004];
    a[7927] = 1.0;
    for i in [9055, 9619, 10183, 13003] {
        a[i] = 0.25;
    }
    let mut b = vec![0.0; a.len()];
    b[1128] = 2.0_f32.powi(-21);
    b[7927] = 1.0_f32.next_down();
    let mut c = b.clone();
    c[7927] = 1.0;
    let waves = [a, b, c].map(|x| Array::waveform(1, &x).unwrap());
    let d = observe("adjacent-peaks", &waves);
    println!("adjacent peak distances {d:?}");
    // A pseudometric must allow either member of a zero pair in either role.
    assert_eq!(d[1][2], 0.0);
    assert_eq!(d[2][1], 0.0);
    assert!(triangle_excess(d[0][2], d[2][1], d[0][1]) > MARGIN);
    assert!(triangle_excess(d[1][2], d[2][0], d[1][0]) > MARGIN);
}

#[test]
#[ignore = "requires the staged Google scorer in the native reference job"]
fn common_zero_padding_changes_a_mutual_zero() {
    let x = [3158.0 / 32768.0, 27247.0 / 32768.0, 0.0];
    for n in [2, 3] {
        let waves = [&x[..n], &[0.0; 3][..n]].map(|v| Array::waveform(1, v).unwrap());
        let d = observe(&format!("common-padding-{n}"), &waves);
        println!("{n} samples {d:?}");
        for score in [d[0][1], d[1][0]] {
            if n == 2 {
                assert_eq!(score, 0.0);
            } else {
                assert!(score > MARGIN);
            }
        }
    }
}

// https://github.com/turian/verifyzimtohrli/issues/220
#[test]
#[ignore = "requires the staged Google scorer in the native reference job"]
fn preference_cycle() {
    for (name, quiet) in [("cycle", 1.0 / 2097152.0), ("control", 0.0)] {
        let waves =
            [(564, 13, 0.001), (1128, 13, 0.0625), (0, 5, 0.5)].map(|(marker, first, gain)| {
                let mut x = vec![0.0; 20 * 564];
                if marker != 0 {
                    x[marker] = quiet;
                }
                x[first * 564 + 31] = 1.0;
                for i in first + 1..20 {
                    x[i * 564 + 31] = gain;
                }
                Array::waveform(1, &x).unwrap()
            });
        let d = observe(name, &waves);
        println!("{name} {d:?}");
        // No symmetric ranking can have AB < AC < BC < AB.
        let cycle = d[0][1] < d[0][2] && d[1][2] < d[1][0] && d[2][0] < d[2][1];
        assert_eq!(cycle, quiet > 0.0);
        if quiet == 0.0 {
            for i in 0..3 {
                for j in 0..i {
                    assert_eq!(d[i][j], d[j][i]);
                }
            }
        }
    }
}

// https://github.com/turian/verifyzimtohrli/issues/236
#[test]
#[ignore = "requires the staged Google scorer in the native reference job"]
fn single_frame_gains() {
    // Each 96-sample clip has one frame, so the alignment has no choices.
    let waves = [16448, 16464, 16480, 17424, 17024, 256].map(|gain| {
        let mut block = [0.0; 12];
        block[0] = gain as f32 / 32768.0;
        block[1] = -block[0];
        Array::waveform(1, &block.repeat(8)).unwrap()
    });
    let d = observe("single-frame-gains", &waves);
    println!("single-frame gain distances {d:?}");
    for (i, row) in d.iter().enumerate() {
        assert_eq!(row[i], 0.0);
    }
    // These are statements about the rounded outputs of the pinned build.
    for (a, b, c) in [(0, 1, 2), (2, 1, 0)] {
        assert_eq!(d[a][b], 0.0);
        assert_eq!(d[b][c], 0.0);
        assert!(d[a][c] > 0.0);
    }
    assert_eq!(d[3][4], 0.0);
    assert_eq!(d[4][3], 0.0);
    assert!(d[3][5] - d[4][5] > MARGIN);
    assert!(d[5][3] - d[5][4] > MARGIN);
}

// https://github.com/turian/verifyzimtohrli/issues/221
#[test]
#[ignore = "requires the staged Google scorer in the native reference job"]
fn halving_orthogonal_error() {
    // The two pulse pairs have disjoint support. Only the error changes.
    let waves = [0.0, 0.9375, 0.46875, 0.5, 0.25].map(|e| {
        let block = [0.5, -0.5, 0., 0., 0., 0., e, -e, 0., 0., 0., 0.];
        Array::waveform(1, &block.repeat(4000)).unwrap()
    });
    let d = observe("half-error", &waves);
    println!("distance to reference {:?}", d[0]);
    assert_eq!(d[0][0], 0.0);
    assert!(d[0][2] > d[0][1]);
    assert!(d[0][4] < d[0][3]);
}
