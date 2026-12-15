//! Compare two native synthetic replays against one trusted, sealed stage.
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::process::ExitCode;
use verifyzimtohrli::odaq::valid_distance;

type Check<T> = Result<T, Box<dyn std::error::Error>>;
const HERE: &str = "adapters/reference";
const INVENTORY: &str = "fixtures/synthetic/v1.json";
pub(crate) const INVENTORY_SHA256: &str =
    "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee";
const SCORE_VERSION: &str = "synthetic-scores-v1";
// Native observations from https://github.com/turian/verifyzimtohrli/issues/18
const BASELINE_REVISION: &str = "217f45e2ec3a92c26873258f1630d1dab09da94d";
pub(crate) const BASELINE_PINS: &str =
    "7f12c0fd3b9bf14eaaae0ff978efc3b729d3a170fb9456ca1970e4314c42cc9e";
const PROFILES: [&str; 2] = ["challenge_era", "google_latest"];
pub(crate) const UNSUPPORTED: &str = "cannot ensure eight frames";

pub(crate) fn baseline_scores() -> Value {
    json!({
        "challenge_era":"1e9758ebb25c78dbb0564ee24d1f876c93a8ec5201ea6ab5288542c63a9cbb24",
        "google_latest":"570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be"
    })
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn require(condition: bool, label: &str) -> Check<()> {
    if !condition {
        return Err(label.to_owned().into());
    }
    Ok(())
}

// serde_json's normal object decoder keeps the last value for a repeated key.
// Reject duplicates at every depth while decoding the exact bytes we hash.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Json;
        impl<'de> Visitor<'de> for Json {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON with unique keys")
            }
            fn visit_unit<E>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_bool<E>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Unique, A::Error> {
                let mut items = Vec::new();
                while let Some(Unique(item)) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Unique(Value::Array(items)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Unique, A::Error> {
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

pub(crate) fn load_hashed(path: impl AsRef<Path>) -> Check<(Value, String)> {
    let bytes = fs::read(path)?;
    let hash = sha(&bytes);
    let Unique(value) = serde_json::from_slice(&bytes)?;
    Ok((value, hash))
}

pub(crate) fn inventory(path: impl AsRef<Path>) -> Check<Vec<Value>> {
    let raw = fs::read(path)?;
    require(
        sha(&raw) == INVENTORY_SHA256,
        "synthetic-v1 inventory SHA-256",
    )?;
    Ok(serde_json::from_slice(&raw)?)
}

fn take(object: &mut Value, key: &str) -> Check<Value> {
    object
        .as_object_mut()
        .and_then(|v| v.remove(key))
        .ok_or_else(|| "missing JSON field".into())
}

pub(crate) fn input_channels(case: &Value, mut fixture: Value) -> Check<Vec<Value>> {
    let name = case["id"].as_str().ok_or("case id")?;
    let [channels, n]: [usize; 2] = serde_json::from_value(case["shape"].clone())?;
    let reference = take(&mut fixture, "reference")?;
    let estimate = take(&mut fixture, "estimate")?;
    require(
        fixture
            == json!({"recipe":format!("synthetic-v1/{name}"),"sample_rate":48000,"units":"normalized"}),
        &format!("{name} input metadata"),
    )?;
    let mut rows: Vec<_> = (0..channels)
        .map(|i| json!({"id":name,"channel":i,"samples":n}))
        .collect();
    for (role, mut array) in [("reference", reference), ("estimate", estimate)] {
        let key = format!("{role}_sha256");
        let words = take(&mut array, "words")?;
        require(
            array
                == json!({"shape":case["shape"],"valid":case["shape"],"axes":["channel","sample"],
            "origin":[0,0],"dtype":"f32","sha256":case[&key]}),
            &format!("{name} {role} layout or digest"),
        )?;
        let reason = format!("{name} {role} words");
        let words = words
            .as_array()
            .filter(|a| a.len() == channels * n)
            .ok_or_else(|| reason.clone())?;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            let text = w
                .as_str()
                .filter(|s| s.len() == 8 && s.bytes().all(|b| matches!(b,b'0'..=b'9'|b'a'..=b'f')))
                .ok_or_else(|| reason.clone())?;
            bytes.extend_from_slice(&u32::from_str_radix(text, 16)?.to_le_bytes());
        }
        require(case[&key] == sha(&bytes), &format!("{name} {role} bytes"))?;
        for (i, row) in rows.iter_mut().enumerate() {
            row[&key] = json!(sha(&bytes[4 * n * i..4 * n * (i + 1)]));
        }
    }
    Ok(rows)
}

fn inputs(directory: &Path) -> Check<Vec<Value>> {
    let cases = inventory(INVENTORY)?;
    let names: HashSet<_> = cases
        .iter()
        .map(|c| format!("{}.json", c["id"].as_str().unwrap()))
        .collect();
    require(
        cases.len() == 129 && names.len() == 129,
        "synthetic-v1 pair count",
    )?;
    let actual = fs::read_dir(directory)?
        .map(|e| {
            Ok(e?
                .file_name()
                .into_string()
                .map_err(|_| "synthetic-v1 files")?)
        })
        .collect::<Check<HashSet<_>>>()?;
    require(actual == names, "synthetic-v1 files")?;
    let mut rows = Vec::new();
    for case in cases {
        let path = directory.join(format!("{}.json", case["id"].as_str().unwrap()));
        rows.extend(input_channels(&case, load_hashed(path)?.0)?);
    }
    require(rows.len() == 154, "synthetic-v1 channel count")?;
    Ok(rows)
}

// JSON equality here includes zero signs and the distinction between integer and float.
fn exact(actual: &Value, expected: &Value, label: &str) -> Check<()> {
    require(actual.to_string() == expected.to_string(), label)
}

fn check_clip_boundaries(observed: &Value) -> Check<()> {
    exact(
        observed,
        &json!({
            "shapes":{"0":[0,128],"1":[1,128],"564":[1,128],"565":[2,128]},
            "distances":{"0,0":1.0,"0,1":1.0,"1,0":1.0,"1,1":0.0}
        }),
        "Google empty-clip control",
    )
}

fn profiles(value: &Value) -> bool {
    value
        .as_object()
        .is_some_and(|m| m.len() == 2 && PROFILES.iter().all(|p| m.contains_key(*p)))
}

fn metadata(stage: &Path) -> Check<(Value, String)> {
    let here = Path::new(HERE);
    let (mut smoke, _) = load_hashed(stage.join("smoke.json"))?;
    let (built, _) = load_hashed(stage.join("built.json"))?;
    let (pins, pin) = load_hashed(here.join("pins.json"))?;
    exact(&built["inputs"], &pins, "build inputs")?;
    require(
        built["native"] == sha(&fs::read(stage.join("native"))?),
        "native binary",
    )?;
    require(
        built["google_dispatch"] == "Highway static SSE2",
        "Google dispatch",
    )?;
    require(
        built["challenge_dispatch"] == "UNMEASURED",
        "challenge dispatch",
    )?;
    require(
        built["compiler"]
            .as_str()
            .is_some_and(|s| s.contains("14.2.0")),
        "compiler",
    )?;
    exact(
        &smoke["negative_controls"],
        &json!({"corrupt":"google: SHA-256","missing":"challenge_era: missing","swapped":"google_latest: SHA-256"}),
        "negative controls",
    )?;
    exact(&smoke["build"], &built, "smoke build")?;
    for (key, path, label) in [
        ("adapter_sha256", here.join("observe.py"), "observer"),
        ("v09_sha256", stage.join("v09.jsonl"), "alignment trace"),
        ("filter_sha256", stage.join("v07-v08.json"), "filter trace"),
        ("dispatch_sha256", stage.join("dispatch.json"), "dispatch"),
    ] {
        require(smoke[key] == sha(&fs::read(path)?), label)?;
    }
    require(
        smoke["schema"] == "native-smoke-v1"
            && smoke["dtype"] == "f32le"
            && smoke["sample_rate"] == 48000
            && smoke["abi"] == "cpython-313-x86_64-linux-gnu"
            && smoke["python"]
                .as_str()
                .is_some_and(|s| s.starts_with("3.13.9 "))
            && ["cpu_model", "os"]
                .iter()
                .all(|k| smoke[*k].as_str().is_some_and(|s| !s.is_empty()))
            && smoke["alignment"]["supplied_path"] == json!([[0, 0], [1, 1], [1, 2]]),
        "smoke metadata",
    )?;
    let files = &built["files"];
    require(
        profiles(files) && profiles(&smoke["profiles"]),
        "profile set",
    )?;
    let (source, _) = load_hashed("provenance/source.json")?;
    exact(
        &files["challenge_era"],
        &source["challenge"]["wheel"]["files"],
        "wheel files",
    )?;
    exact(
        &files["google_latest"]["pyohrli.py"],
        &source["google"]["files"]["cpp/zimt/pyohrli.py"],
        "Google wrapper",
    )?;
    for profile in PROFILES {
        let wrapper = if profile == "google_latest" {
            "pyohrli.py"
        } else {
            "zimtohrli.py"
        };
        let record = &mut smoke["profiles"][profile];
        let mut loaded = json!({});
        require(
            files[profile].as_object().is_some_and(|m| m.len() == 2),
            &format!("{profile} file names"),
        )?;
        for name in ["_pyohrli.cpython-313-x86_64-linux-gnu.so", wrapper] {
            let digest = &files[profile][name];
            require(digest.is_string(), &format!("{profile} file names"))?;
            require(
                *digest == sha(&fs::read(stage.join(profile).join(name))?),
                &format!("{profile} staged hash"),
            )?;
            loaded[format!("/stage/{profile}/{name}")] = digest.clone();
        }
        exact(
            &record["loaded"],
            &loaded,
            &format!("{profile} loaded files"),
        )?;
        require(record["numpy"] == "2.5.5", &format!("{profile} numpy"))?;
        require(record["exit_status"] == 0, &format!("{profile} exit"))?;
        take(record, "rows")?;
    }
    let boundaries = take(&mut smoke["profiles"]["google_latest"], "clip_boundaries")?;
    println!("Google empty-clip control {boundaries}");
    check_clip_boundaries(&boundaries)?;
    Ok((smoke, pin))
}

fn word(value: &Value, label: &str, google: bool) -> Check<u32> {
    let x = value
        .as_f64()
        .filter(|x| value.is_f64() && x.is_finite())
        .ok_or_else(|| format!("{label} nonfinite or wrong type"))?;
    require(valid_distance(x, google), &format!("{label} invalid distance"))?;
    Ok((x as f32).to_bits())
}

fn rank(bits: u32) -> i64 {
    let magnitude = i64::from(bits & 0x7fff_ffff);
    if bits >> 31 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

pub(crate) fn compare(
    first: &Value,
    second: &Value,
    expected: &Value,
    rows: &[Value],
) -> Check<Value> {
    for (index, report) in [first, second].into_iter().enumerate() {
        let label = format!("run {} metadata", index + 1);
        require(profiles(&report["profiles"]), &label)?;
        let mut header = report.clone();
        for profile in PROFILES {
            take(&mut header["profiles"][profile], "rows")?;
        }
        exact(&header, expected, &label)?;
    }
    let mut result = json!({"schema":"native-repeat-v1","profiles":{},"first_difference":null,"channel_scores":{}});
    for profile in PROFILES {
        let mut runs = Vec::new();
        for report in [first, second] {
            runs.push(
                report["profiles"][profile]["rows"]
                    .as_array()
                    .filter(|v| v.len() == rows.len())
                    .ok_or_else(|| format!("{profile} channel count"))?,
            );
        }
        let mut observations = Vec::new();
        let mut changes = Vec::new();
        let mut scored = 0usize;
        let mut stats = json!({"max_abs":0,"max_ulp":0});
        for (i, target) in rows.iter().enumerate() {
            let name = target["id"].as_str().ok_or("case id")?;
            let channel = &target["channel"];
            let label = format!("{profile} {name} channel {channel}");
            let (mut a, mut b) = (runs[0][i].clone(), runs[1][i].clone());
            if profile == "challenge_era" && target["samples"].as_u64().ok_or("samples")? <= 3948 {
                let mut row = target.clone();
                row["unsupported"] = json!(UNSUPPORTED);
                require(a == row && b == row, &label)?;
                observations.push(json!([name, channel, "unsupported", UNSUPPORTED]));
                continue;
            }
            let google = profile == "google_latest";
            let x = word(&take(&mut a, "distance")?, &label, google)?;
            let y = word(&take(&mut b, "distance")?, &label, google)?;
            require(a == *target && b == *target, &label)?;
            scored += 1;
            observations.push(json!([name, channel, "scored", format!("{x:08x}")]));
            if x == y {
                continue;
            }
            if result["first_difference"].is_null() {
                result["first_difference"] = json!([label, format!("{x:08x}"), format!("{y:08x}")]);
            }
            let abs = (f64::from(f32::from_bits(x)) - f64::from(f32::from_bits(y))).abs();
            let ulp = rank(x).abs_diff(rank(y));
            changes.push(json!({"row":i,"second_word":format!("{y:08x}"),"abs":abs,"ulp":ulp}));
            if abs > stats["max_abs"].as_f64().unwrap() {
                stats["max_abs"] = json!(abs);
                stats["max_abs_at"] = json!(label);
            }
            if ulp > stats["max_ulp"].as_u64().unwrap() {
                stats["max_ulp"] = json!(ulp);
                stats["max_ulp_at"] = json!(label);
            }
        }
        stats["scored"] = json!(scored);
        stats["unsupported"] = json!(rows.len() - scored);
        stats["changed"] = json!(changes.len());
        result["profiles"][profile] = stats;
        // Substitution indices include excluded rows and preserve signed zero.
        result["channel_scores"][profile] = json!({
            "first":[SCORE_VERSION,INVENTORY_SHA256,profile,observations],"changes":changes
        });
    }
    Ok(result)
}

fn check_coverage(stats: &Value) -> Check<()> {
    require(
        profiles(stats)
            && stats["challenge_era"]["scored"] == 88
            && stats["challenge_era"]["unsupported"] == 66
            && stats["google_latest"]["scored"] == 154
            && stats["google_latest"]["unsupported"] == 0,
        "synthetic-v1 scored/unsupported counts",
    )
}

fn baseline_scope(os: &str, runner: &Value, pins: &str) -> bool {
    runner["GITHUB_ACTIONS"] == "true"
        && runner["RUNNER_OS"] == "Linux"
        && runner["RUNNER_ARCH"] == "X64"
        && os.starts_with("Linux-")
        && pins == BASELINE_PINS
}

fn cross_run(observed: &Value, supported: bool, expected: &Value) -> Check<Value> {
    require(
        profiles(observed) && profiles(expected),
        "cross-run profiles",
    )?;
    if !supported {
        return Ok(json!({"status":"UNSUPPORTED","reason":"outside baseline configuration"}));
    }
    let changed: Vec<_> = PROFILES
        .into_iter()
        .filter(|p| observed[*p] != expected[*p])
        .collect();
    Ok(
        json!({"status":if changed.is_empty() {"MATCH"} else {"MISMATCH"},"changed_profiles":changed}),
    )
}

fn scores(result: &Value) -> Value {
    let mut hashes = json!({});
    for profile in PROFILES {
        let payload = &result["channel_scores"][profile]["first"];
        hashes[profile] = json!(sha(payload.to_string().as_bytes()));
    }
    hashes
}

pub(crate) fn finish(
    mut result: Value,
    receipts: [&str; 2],
    pins: &str,
    supported: bool,
) -> Check<Value> {
    check_coverage(&result["profiles"])?;
    result["receipt_sha256"] = json!(receipts);
    result["pins_sha256"] = json!(pins);
    result["inventory_sha256"] = json!(INVENTORY_SHA256);
    result["baseline_revision"] = json!(BASELINE_REVISION);
    if result["first_difference"].is_null() {
        result["score_version"] = json!(SCORE_VERSION);
        let observed = scores(&result);
        for p in PROFILES {
            result["profiles"][p]["score_sha256"] = observed[p].clone();
        }
        result["cross_run"] = cross_run(&observed, supported, &baseline_scores())?;
    } else {
        result["cross_run"] = json!({"status":"SKIPPED","reason":"fresh processes differed"});
    }
    result["result"] = json!(match result["cross_run"]["status"].as_str() {
        Some("MATCH") => "PASS",
        Some("MISMATCH") => "BLOCKED",
        Some("UNSUPPORTED") => "UNSUPPORTED",
        Some("SKIPPED") => "FAIL",
        _ => return Err("cross-run status".into()),
    });
    Ok(result)
}

fn write_result(stage: &Path, result: &Value, mut log: impl Write) -> Check<u8> {
    let mut raw = serde_json::to_vec_pretty(result)?;
    raw.push(b'\n');
    let path = stage.join("repeat.json");
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)?
        .write_all(&raw)?;
    writeln!(log, "repeat.json SHA-256 {}", sha(&fs::read(path)?))?;
    for p in PROFILES {
        let s = &result["profiles"][p];
        writeln!(
            log,
            "{p} {} scored, {} unsupported, {} different",
            s["scored"], s["unsupported"], s["changed"]
        )?;
        if let Some(hash) = s["score_sha256"].as_str() {
            writeln!(log, "{SCORE_VERSION} {p} SHA-256 {hash}")?;
        }
    }
    if let Some(label) = result["first_difference"][0].as_str() {
        writeln!(log, "First changed channel {label}")?;
    }
    let cross = &result["cross_run"];
    write!(
        log,
        "Native baseline comparison {}",
        cross["status"].as_str().ok_or("status")?
    )?;
    if let Some(changed) = cross["changed_profiles"].as_array() {
        for p in changed {
            write!(log, " {}", p.as_str().ok_or("profile")?)?;
        }
    }
    writeln!(log)?;
    Ok(match result["result"].as_str() {
        Some("PASS") => 0,
        Some("FAIL") => 1,
        _ => 2,
    })
}

fn run(stage: &Path, directory: &Path) -> Check<u8> {
    match fs::remove_file(stage.join("repeat.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => (),
    }
    let paths = [stage.join("first.json"), stage.join("fixtures.json")];
    let a = paths[0].metadata()?;
    let b = paths[1].metadata()?;
    require(
        (a.dev(), a.ino()) != (b.dev(), b.ino()),
        "same receipt file",
    )?;
    let (first, x) = load_hashed(&paths[0])?;
    let (second, y) = load_hashed(&paths[1])?;
    let (expected, pins) = metadata(stage)?;
    let result = compare(&first, &second, &expected, &inputs(directory)?)?;
    let runner = json!({"GITHUB_ACTIONS":std::env::var("GITHUB_ACTIONS").ok(),
        "RUNNER_OS":std::env::var("RUNNER_OS").ok(),"RUNNER_ARCH":std::env::var("RUNNER_ARCH").ok()});
    let supported = baseline_scope(
        first["os"].as_str().ok_or("smoke metadata")?,
        &runner,
        &pins,
    );
    write_result(
        stage,
        &finish(result, [&x, &y], &pins, supported)?,
        std::io::stdout(),
    )
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [stage, directory] = args.as_slice() else {
        eprintln!("usage: native_repeat STAGE EXPORTED_FIXTURES");
        return ExitCode::FAILURE;
    };
    match run(Path::new(stage), Path::new(directory)) {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            let detail = if error.is::<std::io::Error>() {
                "OSError".into()
            } else if error.is::<serde_json::Error>() {
                "JSONDecodeError".into()
            } else {
                error.to_string()
            };
            eprintln!("Invalid repeatability evidence ({detail})");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[path = "repeat_tests.rs"]
mod repeat_tests;
