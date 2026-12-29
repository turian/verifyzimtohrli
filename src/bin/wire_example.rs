//! Produce the analytical v1 example directly from words, without the verifier codec.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, process};
use verifyzimtohrli::hex::to_hex;

fn array(dtype: &str, axes: &[&str], shape: &[usize], bits: &[u64]) -> Value {
    let width = if dtype == "f64" { 8 } else { 4 };
    let mut digest = Sha256::new();
    let mut words = Vec::with_capacity(bits.len());
    for word in bits {
        digest.update(&word.to_le_bytes()[..width]);
        words.push(format!("{word:0digits$x}", digits = 2 * width));
    }
    json!({
        "axes": axes, "shape": shape, "origin": vec![0; axes.len()], "valid": shape,
        "dtype": dtype, "words": words, "sha256": to_hex(digest.finalize())
    })
}

fn signal(second: f32) -> Value {
    let bits = [-0.0_f32, second].map(|x| u64::from(x.to_bits()));
    array("f32", &["channel", "sample"], &[1, 2], &bits)
}

fn derived(name: &str, data: Value) -> Value {
    json!({"name": name, "required": true, "data": data, "authority": "derived", "reason": null})
}

const USAGE: &str = "usage: wire_example [-fault transpose|hash|duplicate]";

fn usage() -> ! {
    eprintln!("{USAGE}");
    process::exit(2);
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let fault = match args.as_slice() {
        [] => "",
        [flag, value] if flag == "-fault" || flag == "--fault" => value.as_str(),
        [flag] if matches!(flag.as_str(), "-h" | "-help" | "--help") => {
            println!("{USAGE}");
            return;
        }
        [arg] => arg
            .strip_prefix("-fault=")
            .or_else(|| arg.strip_prefix("--fault="))
            .unwrap_or_else(|| usage()),
        _ => usage(),
    };

    let mut reference = signal(0.5);
    match fault {
        "" | "duplicate" => {}
        "transpose" => reference["axes"] = json!(["sample", "channel"]),
        "hash" => reference["sha256"] = json!(format!("{:064x}", 1)),
        _ => usage(),
    }

    let row = json!({
        "id": "two-samples",
        "fixture": {
            "recipe": "codec-v1: mono negative zero followed by +1/2 vs -1/4",
            "sample_rate": 48000, "units": "normalized",
            "reference": reference, "estimate": signal(-0.25)
        },
        "trace": [
            derived("sum.before", array("f32", &["sample"], &[2], &[0, 0])),
            derived("sum.after", array("f32", &["sample"], &[2], &[0, 0.5_f32.to_bits().into()])),
            derived("positive", array("u32", &["sample"], &[2], &[0, 1])),
            derived("path", array("u32", &["step", "coordinate"], &[2, 2], &[0, 0, 1, 1])),
            {"name": "simd", "required": false, "authority": "unavailable",
             "data": null, "reason": "analytical example"}
        ],
        "result": [derived("sum_difference", array("f64", &[], &[], &[0.75_f64.to_bits()]))]
    });
    let cases = if fault == "duplicate" {
        vec![row.clone(), row]
    } else {
        vec![row]
    };
    let doc = json!({
        "version": 1, "profile": "codec-example", "source_revision": "running-sum-v1",
        "policy_id": "codec-only", "policy_sha256": to_hex(Sha256::digest(b"codec-only")),
        "execution": "analytical, binary32 running sums and binary64 difference",
        "redistribution": "private", "cases": cases
    });
    println!("{doc:#}");
}
