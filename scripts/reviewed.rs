//! Recheck an independently reviewed decision against the retained private files.
//! The external digest authenticates the review, including run IDs and conclusions.
//! We do not infer those conclusions from raw scores or treat this as publication approval.
use super::{Blocked, Error, Fail, Pass, Read, Result, Status, sha};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use std::path::Path;
use verifyzimtohrli::{budgets, holdout::read_pinned};

// serde_json's normal Value decoder keeps the last value for a repeated key.
// Reject duplicates at every depth when reading pinned review JSON.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Json;
        impl<'de> Visitor<'de> for Json {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON with unique keys")
            }
            fn visit_unit<E>(self) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_bool<E>(self, v: bool) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut items = Vec::new();
                while let Some(Unique(item)) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Unique(Value::Array(items)))
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut fields = serde_json::Map::new();
                while let Some((key, Unique(value))) = map.next_entry::<String, Unique>()? {
                    if fields.insert(key, value).is_some() {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                }
                Ok(Unique(Value::Object(fields)))
            }
        }
        d.deserialize_any(Json)
    }
}

fn parse_unique(bytes: &[u8], name: &str) -> Result<Value> {
    serde_json::from_slice::<Unique>(bytes)
        .map(|Unique(value)| value)
        .map_err(|_| missing(name))
}

fn missing(name: &str) -> Error {
    eprintln!("Missing or inconsistent exact-wheel qualification evidence for {name}");
    Read("exact-wheel")
}

pub(super) enum SuiteEvidence<'a> {
    Hosted(&'a [String]),
    Devbox(&'a str),
}

pub(super) fn check(
    [dir, wheel, pin]: [&str; 3],
    revision: &str,
    suite: SuiteEvidence<'_>,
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
    let review = parse_unique(&raw, "review")?;
    let hash = |name: &str| review["files"][name].as_str().ok_or_else(|| missing(name));
    let file = |name: &str| read(name, hash(name)?);
    let json = |name: &str| -> Result<Value> { parse_unique(&file(name)?, name) };
    let report = json("odaq-private.json")?;
    let pins = &report["pins"];
    let suite_ok = match suite {
        SuiteEvidence::Hosted(pushes) => {
            (2..=3).contains(&pushes.len())
                && review["ci"] == pushes[0]
                && review["native"] == pushes[1]
                && (pushes.len() < 3 || review["extraction"] == pushes[2])
        }
        SuiteEvidence::Devbox(receipt_sha256) => {
            review["devbox_receipt_sha256"] == receipt_sha256
        }
    };
    if raw.strip_suffix(b"\n").unwrap_or(&raw) != review.to_string().as_bytes()
        || review["schema"] != "v20-review-v2"
        || review["ref"] != revision
        || !suite_ok
        || !["verifier", "observer", "product"]
            .iter()
            .all(|k| pins[k].as_str().is_some_and(sha))
        || pins["verifier"] != revision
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
        let bytes = file(name)?;
        super::archive_requirements::check(&bytes, i == 1).map_err(missing)?;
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
    if review["gpu_loader_observer"] != super::gpu_loader::OBSERVER {
        return Err(missing("GPU loader observer revision"));
    }
    let mut result = super::gpu_loader::verify(json("gpu-loader.json")?, wheel)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;

    const REF: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const OTHER: &str = "cccccccccccccccccccccccccccccccccccccccc";
    const SOURCE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[test]
    fn reject_mismatched_verifier_pin_duplicate_json_keys_and_unbound_extraction() {
        use super::super::registration::{fixture, hash, write};
        let tmp = super::super::support::Scratch::new();
        let dir = &tmp.0;
        let budget = dir.join("budgets");
        fs::create_dir(&budget).unwrap();
        let (policy, _, _, _) = fixture(&budget);
        let reg = write(&budget, "registration.json", &policy);
        let url = |id| {
            format!("https://github.com/turian/verifyzimtohrli/actions/runs/{id}/attempts/1")
        };
        let pushes = vec![url(11), url(12)];
        let mut review = json!({
            "schema": "v20-review-v2", "ref": REF, "ci": pushes[0], "native": pushes[1],
            "verdict": "PASS", "files": {}, "checks": {}
        });
        let mut manifest = json!({
            "schema": "torchzimtohrli-distributions-v1", "commit": SOURCE, "artifacts": []
        });
        for suffix in [".tar.gz", "-py3-none-any.whl"] {
            let name = format!("torchzimtohrli-{}{suffix}", env!("CARGO_PKG_VERSION"));
            let digest = crate::candidate_archives::write(dir, &name, |_, _| {});
            review["files"][&name] = json!(digest);
            manifest["artifacts"]
                .as_array_mut()
                .unwrap()
                .push(json!({"filename": name, "sha256": digest}));
        }
        let wheel = manifest["artifacts"][1]["sha256"]
            .as_str()
            .unwrap()
            .to_owned();
        review["gpu_loader_observer"] = json!(crate::gpu_loader::OBSERVER);
        review["files"]["gpu-loader.json"] = json!(write(
            dir, "gpu-loader.json", &crate::gpu_loader::fixture(&wheel),
        ));
        let dist = write(dir, "manifest.json", &manifest);
        review["files"]["manifest.json"] = json!(dist);
        for role in [
            "inventory",
            "reference",
            "controls",
            "gradients",
            "cpu-timing",
            "cuda-timing",
        ] {
            review["files"][role] = json!(write(dir, role, &json!(role)));
            review["checks"][role] = json!({"run": "fixture", "verdict": "PASS"});
        }
        let mut report = json!({
            "archive": {
                "identity": "MATCH", "commit": SOURCE, "manifest_sha256": dist,
                "sdist_sha256": manifest["artifacts"][0]["sha256"], "wheel_sha256": wheel
            },
            "pins": {
                "product": SOURCE, "verifier": REF, "observer": SOURCE, "wheel": wheel,
                "distribution": dist, "registration": reg, "manifest": policy["manifest_sha256"]
            },
            "devices": {}
        });
        for device in ["cpu", "cuda"] {
            let mut captures = vec![];
            for pid in [1, 2] {
                let path = dir.join(device).join(pid.to_string());
                fs::create_dir_all(&path).unwrap();
                let audit = write(&path, "audit.tgz", &json!([device, pid]));
                captures.push(json!({
                    "pid": pid, "reader": {"exit": 0, "audit_sha256": audit},
                    "comparison": {
                        "channels": 420, "pairs": 210, "registration_sha256": reg,
                        "device": device,
                        "policy_sha256": policy[format!("{device}_vs_google")]["policy_sha256"]
                    },
                    "scaling": {
                        "device": device, "channels": 420, "peaks": 840,
                        "changed_shape_pairs": 0, "changed_guards": 0,
                        "changed_peak_indices": 0, "changed_branches": 0
                    },
                    "rank_changes": {
                        "reversals": 0, "new_ties": 0, "split_ties": 0, "changed_midranks": 0
                    }
                }));
            }
            report["devices"][device] = json!({
                "runtime": {"python": "3", "torch": "2", "count": usize::from(device == "cuda")},
                "sandbox": device, "captures": captures,
                "repeat": {
                    "torch.pending": true, "torch.pending.paths": true,
                    "torch.pending.calls.json": true, "torch.pending.installed.json": true,
                    "independent": true, "dispatch": true
                }
            });
        }
        let run = |review: &Value, pushes: &[String]| {
            let pin = write(dir, "review.json", review);
            check(
                [dir.to_str().unwrap(), &wheel, &pin],
                REF,
                SuiteEvidence::Hosted(pushes),
            )
        };
        let write_raw = |file: &str, bytes: &[u8]| {
            fs::write(dir.join(file), bytes).unwrap();
            hash(bytes)
        };
        review["files"]["odaq-private.json"] = json!(write(dir, "odaq-private.json", &report));
        assert_eq!(run(&review, &pushes).unwrap(), Pass);

        // A valid 40-char SHA for pins["verifier"] that differs from --ref must fail.
        let mut wrong_verifier = report.clone();
        wrong_verifier["pins"]["verifier"] = json!(OTHER);
        let mut rev = review.clone();
        rev["files"]["odaq-private.json"] = json!(write(dir, "odaq-private.json", &wrong_verifier));
        assert!(matches!(run(&rev, &pushes), Err(Read("exact-wheel"))));

        // Duplicate keys in odaq-private.json where the last key is valid must still fail.
        let dup_report = report.to_string().replacen(
            &format!(r#""verifier":"{REF}""#),
            &format!(r#""verifier":"{OTHER}","verifier":"{REF}""#),
            1,
        );
        assert_ne!(dup_report, report.to_string());
        rev = review.clone();
        rev["files"]["odaq-private.json"] =
            json!(write_raw("odaq-private.json", dup_report.as_bytes()));
        assert!(matches!(run(&rev, &pushes), Err(Read("exact-wheel"))));

        // Duplicate keys in manifest.json where the last key is valid must still fail.
        let dup_manifest = manifest.to_string().replacen(
            &format!(r#""commit":"{SOURCE}""#),
            &format!(r#""commit":"{OTHER}","commit":"{SOURCE}""#),
            1,
        );
        assert_ne!(dup_manifest, manifest.to_string());
        let dup_dist = write_raw("manifest.json", dup_manifest.as_bytes());
        let mut pinned_dup = report.clone();
        pinned_dup["pins"]["distribution"] = json!(dup_dist);
        pinned_dup["archive"]["manifest_sha256"] = json!(dup_dist);
        rev = review.clone();
        rev["files"]["manifest.json"] = json!(dup_dist);
        rev["files"]["odaq-private.json"] = json!(write(dir, "odaq-private.json", &pinned_dup));
        assert!(matches!(run(&rev, &pushes), Err(Read("exact-wheel"))));

        // Restore clean files and verify that three pushes bind review["extraction"].
        assert_eq!(write(dir, "manifest.json", &manifest), dist);
        let report_pin = write(dir, "odaq-private.json", &report);
        review["files"]["odaq-private.json"] = json!(report_pin);
        assert_eq!(run(&review, &pushes).unwrap(), Pass);

        let three = vec![url(11), url(12), url(13)];
        assert!(matches!(run(&review, &three), Err(Read("exact-wheel"))));
        let mut with_extraction = review.clone();
        with_extraction["extraction"] = json!(url(99));
        assert!(matches!(run(&with_extraction, &three), Err(Read("exact-wheel"))));
        with_extraction["extraction"] = json!(url(13));
        assert_eq!(run(&with_extraction, &three).unwrap(), Pass);

        // Devbox receipt path binds review["devbox_receipt_sha256"] instead of GitHub URLs.
        let devbox_sha = "d".repeat(64);
        let wrong_sha = "e".repeat(64);
        let pin = write(dir, "review.json", &review);
        assert!(matches!(
            check(
                [dir.to_str().unwrap(), &wheel, &pin],
                REF,
                SuiteEvidence::Devbox(&devbox_sha),
            ),
            Err(Read("exact-wheel"))
        ));
        let mut with_devbox = review.clone();
        with_devbox["devbox_receipt_sha256"] = json!(wrong_sha);
        let pin = write(dir, "review.json", &with_devbox);
        assert!(matches!(
            check(
                [dir.to_str().unwrap(), &wheel, &pin],
                REF,
                SuiteEvidence::Devbox(&devbox_sha),
            ),
            Err(Read("exact-wheel"))
        ));
        with_devbox["devbox_receipt_sha256"] = json!(devbox_sha);
        let pin = write(dir, "review.json", &with_devbox);
        assert_eq!(
            check(
                [dir.to_str().unwrap(), &wheel, &pin],
                REF,
                SuiteEvidence::Devbox(&devbox_sha),
            )
            .unwrap(),
            Pass
        );
    }
}
