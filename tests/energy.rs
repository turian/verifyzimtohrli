mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf, process::Command};
use support::Scratch;
use verifyzimtohrli::hex::to_hex;

#[test]
#[ignore = "requires private native and installed CPU observations on the same worker"]
fn recount_private_exports_and_restore() {
    let root = PathBuf::from(env::var_os("RUNNER_TEMP").unwrap());
    let stage = root.join("zimt");
    let original = fs::read(root.join("energy.json")).unwrap();
    let receipt = fs::read_to_string(root.join("resonator-observation.txt")).unwrap();
    let trace: Value =
        serde_json::from_slice(&fs::read(stage.join("v07-v08.json")).unwrap()).unwrap();
    let scratch = Scratch::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&scratch.0, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let words = scratch.0.join("private-words");
    let summary = scratch.0.join("private-receipt");
    let run = |raw: &[u8], text: &str| {
        fs::write(&words, raw).unwrap();
        fs::write(&summary, text).unwrap();
        Command::new(env!("CARGO_BIN_EXE_energy"))
            .args([&stage, &summary, &words])
            .output()
            .unwrap()
    };
    let baseline = run(&original, &receipt);
    assert!(baseline.status.success() && baseline.stderr.is_empty());
    let report: Value = serde_json::from_slice(&baseline.stdout).unwrap();
    assert_eq!(report["energy"]["frames"], 1280);
    assert_eq!(report["energy"]["carry"], 640);
    assert_eq!(report["qualification"], "UNMEASURED");
    let reject = |raw: &[u8], text: &str, reason: &str| {
        let out = run(raw, text);
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert!(out.stderr.as_slice() == format!("BLOCKED {reason}\n").as_bytes());
        let restored = run(&original, &receipt);
        assert!(restored.status.success() && restored.stderr.is_empty());
        assert!(restored.stdout == baseline.stdout);
    };
    let rebind = |raw: &[u8]| {
        let prefix = receipt.split_once("CPU_ENERGY_SHA256 ").unwrap().0;
        format!("{prefix}CPU_ENERGY_SHA256 {}\n", to_hex(Sha256::digest(raw)))
    };
    // Toggle equality at the last band of the last case, even if Torch and
    // native already differ there. Rehashing must not bypass the recount.
    for (operand, observed) in [
        ("frames/1/127", "observed_energy/1/127"),
        ("carry/127", "observed_carry/127"),
    ] {
        let mut altered: Value = serde_json::from_slice(&original).unwrap();
        let target = trace.pointer(&format!("/cases/4/{observed}")).unwrap();
        let word = altered.pointer_mut(&format!("/cases/4/{operand}")).unwrap();
        *word = if *word != *target {
            target.clone()
        } else if target == "00000000" {
            json!("80000000")
        } else {
            json!("00000000")
        };
        let raw = serde_json::to_vec(&altered).unwrap();
        reject(&raw, &receipt, "probe receipt");
        reject(&raw, &rebind(&raw), "energy recount disagrees");
    }

    let mut malformed: Value = serde_json::from_slice(&original).unwrap();
    for (path, fault, reason) in [
        ("/filter_sha256", json!("private"), "filter provenance"),
        ("/cases/0/id", json!("private"), "energy case inventory"),
        ("/cases/0/frames/0", json!([]), "energy band count"),
        ("/cases/0/carry/0", json!("private"), "energy word format"),
        ("/cases/0/carry/0", json!("7fc00000"), "energy domain"),
    ] {
        let saved = std::mem::replace(malformed.pointer_mut(path).unwrap(), fault);
        let raw = serde_json::to_vec(&malformed).unwrap();
        reject(&raw, &rebind(&raw), reason);
        *malformed.pointer_mut(path).unwrap() = saved;
    }
    let mut wrong = report["energy"].clone();
    for key in ["frames_max_abs", "carry_max_abs"] {
        let saved = wrong[key].take();
        wrong[key] = if saved.as_f64() == Some(0.0) { json!(1.0) } else { json!(0.0) };
        let false_summary = format!(
            "{}\nCPU_FRAME_ENERGY {wrong}\nCPU_ENERGY_SHA256 {}\n",
            receipt.lines().next().unwrap(),
            to_hex(Sha256::digest(&original)),
        );
        reject(&original, &false_summary, "energy recount disagrees");
        wrong[key] = saved;
    }
    reject(&original, &format!("{receipt}\nprivate"), "probe record count");
}
