//! Recheck an independently reviewed decision against the retained private files.
//! The external digest authenticates the review, including run IDs and conclusions.
//! We do not infer those conclusions from raw scores or treat this as publication approval.
use super::{Blocked, Error, Fail, Pass, Read, Result, Status, sha};
use serde_json::Value;
use std::path::Path;
use verifyzimtohrli::{budgets, holdout::read_pinned};

fn missing(name: &str) -> Error {
    eprintln!("Missing or inconsistent V20 evidence for {name}");
    Read("V20")
}

pub(super) fn check(
    [dir, wheel, pin]: [&str; 3],
    revision: &str,
    pushes: &[String],
) -> Result<Status> {
    let root = Path::new(dir);
    let read = |name: &str, digest: &str| {
        let path = root.join(name);
        if !path
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            return Err(missing(name));
        }
        read_pinned(&path, digest).map_err(|_| missing(name))
    };
    let raw = read("review.json", pin)?;
    let review: Value = serde_json::from_slice(&raw).map_err(|_| missing("review"))?;
    let hash = |name: &str| review["files"][name].as_str().ok_or_else(|| missing(name));
    let file = |name: &str| read(name, hash(name)?);
    let json = |name: &str| -> Result<Value> {
        serde_json::from_slice(&file(name)?).map_err(|_| missing(name))
    };
    let report = json("odaq-private.json")?;
    let pins = &report["pins"];
    if raw.strip_suffix(b"\n").unwrap_or(&raw) != review.to_string().as_bytes()
        || review["schema"] != "v20-review-v1"
        || review["ref"] != revision
        || pushes.len() < 2
        || review["ci"] != pushes[0]
        || review["native"] != pushes[1]
        || !["verifier", "observer", "product"]
            .iter()
            .all(|k| pins[k].as_str().is_some_and(sha))
        || pins["wheel"] != wheel
        || pins["distribution"] != hash("manifest.json")?
    {
        return Err(missing("review identity"));
    }
    let manifest = json("manifest.json")?;
    let archives = &manifest["artifacts"];
    let identity = &report["archive"];
    if manifest["commit"] != pins["product"]
        || identity["identity"] != "MATCH"
        || identity["manifest_sha256"] != pins["distribution"]
        || identity["commit"] != pins["product"]
        || identity["wheel_sha256"] != wheel
        || identity["sdist_sha256"] != archives[0]["sha256"]
        || manifest["schema"] != "torchzimtohrli-distributions-v1"
        || !archives.as_array().is_some_and(|a| a.len() == 2)
    {
        return Err(missing("freeze"));
    }
    let version = env!("CARGO_PKG_VERSION");
    for (i, suffix) in [".tar.gz", "-py3-none-any.whl"].iter().enumerate() {
        let name = format!("torchzimtohrli-{version}{suffix}");
        let name = name.as_str();
        file(name)?;
        if archives[i]["filename"] != name
            || archives[i]["sha256"] != hash(name)?
            || (i == 1 && hash(name)? != wheel)
        {
            return Err(missing(name));
        }
    }
    let reg = pins["registration"]
        .as_str()
        .ok_or_else(|| missing("registration"))?;
    let policy = budgets::check(&root.join("budgets"), reg).map_err(Read)?;
    if pins["manifest"] != policy.manifest_sha256 {
        return Err(missing("ODAQ manifest"));
    }
    let mut result = Pass;
    let mut seen = std::collections::HashSet::new();
    for (device, expected) in [("cpu", policy.cpu), ("cuda", policy.cuda)] {
        let run = &report["devices"][device];
        let Some([first, second]) = run["captures"].as_array().map(Vec::as_slice) else {
            return Err(missing(device));
        };
        let env = &run["runtime"];
        if env["count"] != usize::from(device == "cuda")
            || !["python", "torch"]
                .iter()
                .all(|key| env[key].as_str().is_some_and(|s| !s.is_empty()))
            || !run["sandbox"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty())
            || !first["pid"].is_u64()
            || !second["pid"].is_u64()
            || first["pid"] == second["pid"]
        {
            return Err(missing(device));
        }
        for (i, capture) in [first, second].iter().enumerate() {
            let check = &capture["comparison"];
            let scale = &capture["scaling"];
            let audit = format!("{device}/{}/audit.tgz", i + 1);
            let digest = capture["reader"]["audit_sha256"]
                .as_str()
                .ok_or_else(|| missing(&audit))?;
            if !seen.insert(digest) {
                return Err(missing(&audit));
            }
            read(&audit, digest)?;
            if check["device"] != device
                || check["registration_sha256"] != reg
                || check["policy_sha256"] != expected.sha256
                || check["channels"] != 420
                || check["pairs"] != 210
                || scale["device"] != device
                || scale["channels"] != 420
                || scale["peaks"] != 840
            {
                return Err(missing(device));
            }
            if capture["reader"]["exit"] != 0
                || capture["rank_changes"]
                    != serde_json::json!({"reversals":0,"new_ties":0,"split_ties":0,"changed_midranks":0})
                || [
                    "changed_branches",
                    "changed_guards",
                    "changed_peak_indices",
                    "changed_shape_pairs",
                ]
                .iter()
                .any(|k| scale[k] != 0)
            {
                eprintln!("Failed {audit}");
                result = Fail;
            }
        }
        if [
            "torch.pending",
            "torch.pending.paths",
            "torch.pending.calls.json",
            "torch.pending.installed.json",
            "independent",
            "dispatch",
        ]
        .iter()
        .any(|k| run["repeat"][k] != true)
        {
            eprintln!("Failed {device} repeat");
            result = Fail;
        }
    }
    // Each role names a separate, hash-bound attachment reviewed offline.
    for role in [
        "inventory",
        "reference",
        "controls",
        "gradients",
        "application",
        "cpu-timing",
        "cuda-timing",
    ] {
        let item = &review["checks"][role];
        if !item["run"].as_str().is_some_and(|s| !s.trim().is_empty()) {
            return Err(missing(role));
        }
        file(role)?;
        match item["verdict"].as_str() {
            Some("PASS") => (),
            Some("FAIL") => {
                eprintln!("Failed {role}");
                result = Fail;
            }
            _ => return Err(missing(role)),
        }
    }
    match review["verdict"].as_str() {
        Some("PASS") => Ok(result),
        Some("FAIL") => Ok(Fail),
        _ => Ok(Blocked),
    }
}
