//! Replay the four installed-wheel Compute Sanitizer measurements or run the
//! independently pinned torchzimtohrli worker on a provisioned CUDA machine.
#![forbid(unsafe_code)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, process::Command};
use verifyzimtohrli::json::parse_unique_str;

const WHEEL: &str = "3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1";
const WORKER: &str = "2d3a730053abbe67bf869bd262dcd8e0acd663fa1e50efe54abd8b57dd325cde";
const TOOLS: [(&str, &str, &str); 4] = [
    ("memcheck", "invalid __global__ read", "planted_oob.cu:"),
    (
        "initcheck",
        "uninitialized __global__ memory read",
        "planted_uninit_global.cu:",
    ),
    ("racecheck", "hazard", "planted_race.cu:"),
    (
        "synccheck",
        "barrier error detected",
        "planted_synccheck.cu:",
    ),
];

fn lines(row: &Value) -> Result<Vec<&str>, String> {
    row["summary_lines"]
        .as_array()
        .ok_or("missing summary lines")?
        .iter()
        .map(|v| v.as_str().ok_or_else(|| "non-text diagnostic".to_owned()))
        .collect()
}

fn check_control(row: &Value, marker: &str, location: &str) -> Result<(), String> {
    let output = lines(row)?.join("\n").to_ascii_lowercase();
    if row["caught"] != true
        || row["returncode"] != 42
        || row["marker_hit"] != true
        || row["lineinfo_hit"] != true
        || !output.contains(marker)
        || !output.contains(location)
        || output.contains("summary: 0 ")
    {
        return Err("missing diagnostic or control failure at the expected source".into());
    }
    Ok(())
}

fn check_workload(row: &Value, tool: &str, arch: &str) -> Result<Value, String> {
    let output = lines(row)?;
    if row["clean"] != true || row["returncode"] != 0 || row["lineinfo_verified"] != true {
        return Err("workload did not complete cleanly".into());
    }
    let coverage: Vec<_> = output
        .iter()
        .filter_map(|line| line.strip_prefix("LINEINFO_VERIFIED "))
        .collect();
    let [raw] = coverage.as_slice() else {
        return Err("expected one coverage record".into());
    };
    let input = parse_unique_str(raw).map_err(|e| e.to_string())?;
    let flag = json!([
        format!("--gpu-architecture={arch}"),
        "--fmad=false",
        "-lineinfo"
    ]);
    let (lengths, walks) = if tool == "memcheck" {
        (
            json!([1, 31, 32, 33, 563, 564, 565, 1128, 4096, 4097, 48000]),
            json!([2, 31, 32, 33, 257]),
        )
    } else {
        (
            json!([1, 32, 33, 563, 564, 565, 4096, 4097]),
            json!([2, 31, 32, 33]),
        )
    };
    if input["flags"] != json!([flag, flag])
        || input["non_default"] != true
        || input["lengths"] != lengths
        || input["walk_frames"] != walks
        || input["chunks"] != json!([14, 14])
        || input["chunk_frames"] != 6
    {
        return Err("wrong workload or compilation flags".into());
    }
    let expected = if tool == "racecheck" {
        "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
    } else {
        "========= ERROR SUMMARY: 0 errors"
    };
    if output.len() != 2 || !output.contains(&expected) {
        return Err("missing or conflicting zero-error summary".into());
    }
    Ok(input)
}

const LOG: &str = include_str!("../../verification/cuda-sanitizer-0.9.4.log");
const LOG_SHA256: &str = "40f8a78328780353a161e940a475e03c028fa5ac296c5e5e5ef35a8143faaf8a";
const CONTROLS: &str = "planted_sanitizer_controls";
const WORKLOADS: &str = "sanitizer_workloads";
const SCHEMA: &str = "verifyzimtohrli/cuda-sanitizer-v1";

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn version(row: &Value) -> Result<(u64, u64), String> {
    match row.as_array().map(|a| a.as_slice()) {
        Some([major, minor]) => Ok((
            major
                .as_u64()
                .filter(|n| *n > 0)
                .ok_or("bad major version")?,
            minor
                .as_u64()
                .filter(|n| *n < 100)
                .ok_or("bad minor version")?,
        )),
        _ => Err("expected a major/minor version".into()),
    }
}

fn driver(row: &Value) -> Result<&str, String> {
    let gpu = row["gpu"]
        .as_str()
        .filter(|x| !x.trim().is_empty())
        .ok_or("missing GPU")?;
    let smi = row["nvidia_smi"].as_str().ok_or("missing nvidia-smi")?;
    let parts: Vec<_> = smi.split(", ").collect();
    let [model, driver, _] = parts.as_slice() else {
        return Err("expected one visible device".into());
    };
    if *model != gpu
        || !driver.contains('.')
        || !driver.split('.').all(|s| s.parse::<u32>().is_ok())
    {
        return Err("invalid GPU or driver version".into());
    }
    Ok(driver)
}

/// Read the worker's rows for one wheel and one reviewed worker script.
pub(crate) fn evaluate(
    data: &str,
    mode: &str,
    wheel: &str,
    worker: &str,
) -> Result<Value, String> {
    let mut rows = serde_json::Map::new();
    for line in data.lines() {
        let Some(rest) = line.strip_prefix("CUDA_AUDIT_") else {
            continue;
        };
        let (tag, raw) = rest.split_once(' ').ok_or("truncated record")?;
        let row = parse_unique_str(raw).map_err(|e| e.to_string())?;
        let key = match tag {
            "ENV" | "SUMMARY" => tag,
            "SECTION" if row["ok"] == true => {
                row["section"].as_str().ok_or("missing section name")?
            }
            _ => return Err(format!("failed or unknown record {tag}")),
        };
        if rows.insert(key.to_owned(), row).is_some() {
            return Err("duplicate record".into());
        }
    }
    let get = |key: &str| rows.get(key).ok_or_else(|| format!("missing {key}"));
    let env = get("ENV")?;
    let controls = get(CONTROLS)?;
    let workloads = get(WORKLOADS)?;
    let summary = get("SUMMARY")?;
    if env["observer_sha256"] != worker || env["wheel_sha256"] != wheel {
        return Err("wheel or observer digest differs".into());
    }
    let (major, minor) = version(&env["capability"])?;
    version(&env["driver_api"])?;
    version(&env["nvrtc"])?;
    let driver_version = driver(env)?;
    let sanitizer_version = env["compute_sanitizer"]
        .as_str()
        .and_then(|s| s.split_once(" | Version "))
        .and_then(|(_, suffix)| suffix.split_whitespace().next())
        .filter(|v| v.contains('.') && v.split('.').all(|s| s.parse::<u32>().is_ok()))
        .ok_or("missing Compute Sanitizer version")?;
    if summary["ok"] != true
        || summary["sections"][CONTROLS] != true
        || summary["sections"][WORKLOADS] != true
        || !summary["sections"]
            .as_object()
            .is_some_and(|s| s.values().all(|v| v == true))
        || controls["caught_count"] != 4
        || controls["total_controls"] != 4
        || workloads["clean_count"] != 4
        || workloads["total"] != 4
        || !controls["controls"]
            .as_object()
            .is_some_and(|s| s.len() == 4)
        || !workloads["tools"].as_object().is_some_and(|s| s.len() == 4)
    {
        return Err("incomplete or failed audit".into());
    }
    let mut tools = json!({});
    for (tool, marker, location) in TOOLS {
        let control = &controls["controls"][tool];
        check_control(control, marker, location).map_err(|e| format!("{tool}: {e}"))?;
        let input = check_workload(
            &workloads["tools"][tool],
            tool,
            &format!("sm_{major}{minor}"),
        )
        .map_err(|e| format!("{tool}: {e}"))?;
        tools[tool] = json!({"verdict":"PASS","errors":0,"input":input,
            "control_returncode":control["returncode"],"control_diagnostics":control["summary_lines"]});
    }
    Ok(
        json!({"schema":SCHEMA,"verdict":"PASS","diagnostic_only":true,"mode":mode,
        "environment":env,"driver_version":driver_version,"compute_sanitizer_version":sanitizer_version,
        "tools":tools,"worker_output_sha256":sha(data.as_bytes())}),
    )
}

fn run(args: &[String]) -> Result<Value, String> {
    match args {
        [mode] if mode == "replay" => {
            if sha(LOG.as_bytes()) != LOG_SHA256 {
                return Err("capture digest differs".into());
            }
            evaluate(LOG, mode, WHEEL, WORKER)
        }
        [mode, python, worker, wheel] if mode == "run" => {
            for (path, pin) in [(worker, WORKER), (wheel, WHEEL)] {
                if sha(&fs::read(path).map_err(|e| e.to_string())?) != pin {
                    return Err(format!("digest differs for {path}"));
                }
            }
            let output = Command::new(python)
                .args([
                    "-I",
                    "-u",
                    worker,
                    "--worker",
                    "--skip-cpp",
                    "--wheel",
                    wheel,
                    "--wheel-sha256",
                    WHEEL,
                ])
                .env_remove("PYTHONOPTIMIZE")
                .env_remove("PYTHONPATH")
                .output()
                .map_err(|e| e.to_string())?;
            let receipt = evaluate(
                std::str::from_utf8(&output.stdout).map_err(|e| e.to_string())?,
                mode,
                WHEEL,
                WORKER,
            )?;
            if !output.status.success() {
                return Err(format!("worker exited with {}", output.status));
            }
            Ok(receipt)
        }
        _ => Err("usage: cuda_sanitizer replay | run PYTHON WORKER WHEEL".into()),
    }
}

fn main() -> std::process::ExitCode {
    match run(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(receipt) => {
            println!("{receipt}");
            std::process::ExitCode::SUCCESS
        }
        Err(reason) => {
            println!(
                "{}",
                json!({"schema":SCHEMA,"verdict":"FAIL","diagnostic_only":true,"reason":reason})
            );
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_controls_and_workloads() {
        let receipt = run(&["replay".into()]).unwrap();
        assert_eq!(receipt["schema"], SCHEMA);
        assert_eq!(receipt["verdict"], "PASS");
        assert_eq!(receipt["driver_version"], "620.70.10");
        assert_eq!(receipt["compute_sanitizer_version"], "2025.3.1.0");
        for (tool, _, _) in TOOLS {
            let rows = &receipt["tools"][tool];
            assert_eq!(rows["errors"], 0);
            assert_eq!(rows["control_returncode"], 42);
        }
    }

    #[test]
    fn reject_planted_mistakes_despite_green_aggregates() {
        for (tool, _, location) in TOOLS {
            for (field, value) in [
                ("caught", json!(false)),
                ("lineinfo_hit", json!(false)),
                ("marker_hit", json!(false)),
                ("returncode", json!(0)),
                ("summary_lines", json!([location])),
            ] {
                let mut control = section(CONTROLS);
                control["controls"][tool][field] = value;
                reject(CONTROLS, control);
            }
            for (field, value) in [
                ("clean", json!(false)),
                ("lineinfo_verified", json!(false)),
                ("returncode", json!(42)),
                (
                    "summary_lines",
                    json!(["========= ERROR SUMMARY: 0 errors"]),
                ),
            ] {
                let mut workload = section(WORKLOADS);
                workload["tools"][tool][field] = value;
                reject(WORKLOADS, workload);
            }
            let mut workload = section(WORKLOADS);
            workload["tools"][tool]["summary_lines"][1] = json!("========= ERROR SUMMARY: 1 error");
            reject(WORKLOADS, workload);
        }
    }

    fn section(name: &str) -> Value {
        LOG.lines()
            .filter_map(|line| line.strip_prefix("CUDA_AUDIT_SECTION "))
            .map(|row| serde_json::from_str::<Value>(row).unwrap())
            .find(|row| row["section"] == name)
            .unwrap()
    }

    fn reject(name: &str, replacement: Value) {
        let mut data = String::new();
        for line in LOG.lines() {
            if line.starts_with("CUDA_AUDIT_SECTION ") && line.contains(name) {
                data.push_str(&format!("CUDA_AUDIT_SECTION {replacement}\n"));
            } else {
                data.push_str(line);
                data.push('\n');
            }
        }
        assert!(evaluate(&data, "test", WHEEL, WORKER).is_err());
    }

    #[test]
    fn reject_missing_or_inconsistent_evidence() {
        for (old, new) in [
            (WHEEL, "other"),
            (WORKER, "other"),
            ("620.70.10", "unknown"),
            ("2025.3.1.0", ""),
            ("[8, 9]", "[8, 0]"),
            ("-lineinfo", "-other"),
            ("--fmad=false", "--fmad=true"),
            ("[14, 14]", "[28]"),
            ("563, 564, 565", "564"),
            (r#"non_default\": true"#, r#"non_default\": false"#),
            ("CUDA_AUDIT_SUMMARY", "TRUNCATED"),
        ] {
            let data = LOG.replacen(old, new, 1);
            assert_ne!(data, LOG, "{old}");
            assert!(evaluate(&data, "test", WHEEL, WORKER).is_err(), "{old}");
        }
        // The later copy would hide the failure from a parser that keeps the last key.
        for (field, failed) in [(r#""clean": true"#, r#""clean": false"#), (r#""ok": true"#, r#""ok": false"#)] {
            let data = LOG.replacen(field, &format!("{failed}, {field}"), 1);
            assert_ne!(data, LOG, "{field}");
            assert!(evaluate(&data, "test", WHEEL, WORKER).is_err(), "{field}");
        }
        assert!(evaluate("", "test", WHEEL, WORKER).is_err());
        assert!(evaluate(&LOG.repeat(2), "test", WHEEL, WORKER).is_err());
    }
}
