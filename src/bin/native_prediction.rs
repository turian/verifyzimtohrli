//! Freeze the completed SSE2 study. Keep the receipt pin outside the private stage.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::{env, fs};
use verifyzimtohrli::holdout::read_pinned;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const EXT: &str = "_pyohrli.cpython-313-x86_64-linux-gnu.so";
const PINS: &[u8] = include_bytes!("../../adapters/reference/pins.json");

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

// The native and study adapters check the linked object, source, decoder and PCM.
// Retain the exact receipts and recheck the files that identify the scorer.
fn receipt(root: &Path, manifest: &str, scores: &[u8]) -> Result<Vec<u8>> {
    let stage = root.join("zimt");
    let build = fs::read(stage.join("built.json"))?;
    let dispatch = fs::read(stage.join("dispatch.json"))?;
    let decoder = fs::read(root.join("odaq/decoder.json"))?;
    let b: Value = serde_json::from_slice(&build)?;
    let d: Value = serde_json::from_slice(&dispatch)?;
    let r: Value = serde_json::from_slice(&decoder)?;
    let predictions: Value = serde_json::from_slice(scores)?;
    let extension = sha(&fs::read(stage.join("google_latest").join(EXT))?);
    let probe = sha(&fs::read(stage.join("native"))?);
    let wrapper = sha(&fs::read(stage.join("google_latest/pyohrli.py"))?);
    if b["inputs"] != serde_json::from_slice::<Value>(PINS)?
        || b["google_dispatch"] != "Highway static SSE2"
        || d["version"] != "highway-dispatch-v1"
        || d["extension"] != "SSE2"
        || d["probe"] != "SSE2"
        || b["files"]["google_latest"][EXT] != extension
        || b["files"]["google_latest"]["pyohrli.py"] != wrapper
        || d["sha256"][EXT] != extension
        || b["native"] != probe
        || d["sha256"]["native"] != probe
    {
        return Err("wrong native build or dispatch".into());
    }
    read_pinned(&root.join("odaq/manifest.json"), manifest)?;
    let decoder_pin = fs::read_to_string(root.join("decoder.sha256"))?;
    // The importer hashes sorted, two-space indented JSON with a final LF.
    let decoder_json = serde_json::to_string_pretty(&r["decoder"])?;
    let decoder_hash = sha(format!("{decoder_json}\n").as_bytes());
    if r["version"] != "odaq-receipt-v1"
        || r["decoder"]["version"] != "odaq-decoder-v1"
        || decoder_hash != decoder_pin.trim_end()
        || r["manifest_sha256"] != manifest
        || predictions["manifest_sha256"] != manifest
        || predictions["profile"] != "google"
        || predictions["version"] != verifyzimtohrli::odaq::VERSION
    {
        return Err("wrong decoder, manifest or study".into());
    }
    Ok(serde_json::to_vec(&json!({
        "schema": "native-odaq-v1", "qualification": "UNMEASURED",
        "profile": "google_latest", "dispatch": "SSE2",
        "pins_sha256": sha(PINS), "build_sha256": sha(&build),
        "dispatch_sha256": sha(&dispatch), "decoder_receipt_sha256": sha(&decoder),
        "manifest_sha256": manifest, "predictions_sha256": sha(scores),
    }))?)
}

// The adapter's diagnostic comparison reopens the native file. For the bound
// report, feed the authenticated buffer straight to the same Rust reader.
fn compare(root: &Path, manifest: &str, scores: &[u8]) -> Result<()> {
    let archive: Value = serde_json::from_slice(&fs::read(root.join("match.json"))?)?;
    let installed = root.join("torch.pending.installed.json");
    let mut child = Command::new(env::current_exe()?.with_file_name("odaq"))
        .arg("compare")
        .arg(root.join("odaq/manifest.json"))
        .arg(manifest)
        .arg("/dev/stdin")
        .arg(root.join("torch.json"))
        .arg(root.join("bound-worst.json"))
        .arg("--installed")
        .arg(&installed)
        .arg(sha(&fs::read(&installed)?))
        .arg(archive["wheel_sha256"].as_str().ok_or("missing wheel")?)
        .arg("cpu")
        .stdin(Stdio::piped())
        .spawn()?;
    let sent = child.stdin.take().unwrap().write_all(scores);
    if !child.wait()?.success() || sent.is_err() {
        return Err("bound comparison failed".into());
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let root = env::var_os("RUNNER_TEMP").ok_or("missing stage")?;
    let root = Path::new(&root);
    let path = root.join("native-odaq.json");
    let pin = fs::read_to_string(root.join("manifest.sha256"))?;
    let manifest = pin.trim_end();
    let scores = fs::read(root.join("zimt/odaq.json"))?;
    let raw = receipt(root, manifest, &scores)?;
    match args.as_slice() {
        [mode] if mode == "seal" => {
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)?
                .write_all(&raw)?;
            println!("sha256={}", sha(&raw));
        }
        [mode, expected] if mode == "check" || mode == "compare" => {
            if read_pinned(&path, expected)? != raw {
                return Err("native evidence changed".into());
            }
            if mode == "compare" {
                compare(root, manifest, &scores)?;
            }
        }
        _ => return Err("expected seal or check|compare RECEIPT_SHA256".into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    if run().is_err() {
        eprintln!("BLOCKED private native ODAQ evidence or comparison");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}
