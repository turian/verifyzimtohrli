#![forbid(unsafe_code)]
//! CLI for the metric-state claims and controls.

use std::io::{self, Read, Write};
use std::process::ExitCode;
use verifyzimtohrli::claim_provenance::{parse_check_args, resolve_cli_provenance};
use verifyzimtohrli::metric_state::{
    canonical_contract_v2_recipe_json, canonical_recipe_json, dist_sync_recipe, run_controls,
    sync_reset_recipe, transforms_recipe, verify_observation_dispatch,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    match arg_refs.as_slice() {
        ["inputs"] | ["inputs", "--contract", "v1"] => {
            let recipe = canonical_recipe_json();
            if let Err(err) = io::stdout().write_all(recipe.as_bytes()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["inputs", "--contract", "v2"] => {
            let recipe = canonical_contract_v2_recipe_json();
            if let Err(err) = io::stdout().write_all(recipe.as_bytes()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["inputs", "--contract", "sync-reset"] => {
            if let Err(err) = io::stdout().write_all(&sync_reset_recipe()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["inputs", "--contract", "dist-sync"] => {
            if let Err(err) = io::stdout().write_all(&dist_sync_recipe()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["inputs", "--contract", "transforms"] => {
            if let Err(err) = io::stdout().write_all(&transforms_recipe()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["--controls"] => match run_controls() {
            Ok((pos, neg)) => {
                println!(
                    "Metric-state claim controls passed: {pos} positive controls, {neg} planted negative controls."
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("metric-state-claims --controls failed: {err}");
                ExitCode::from(1)
            }
        },
        ["check", rest @ ..] => {
            let opts = match parse_check_args("metric-state-claims", rest) {
                Ok(o) => o,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let prov = match resolve_cli_provenance(&opts) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("read stdin failed: {err}");
                return ExitCode::from(1);
            }
            match verify_observation_dispatch(&buf, &prov, opts.pin_policy) {
                Ok(message) => {
                    println!("{message}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("metric-state-claims check failed: {err}");
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!(
                "usage: metric-state-claims <inputs [--contract v1|v2|sync-reset|dist-sync|transforms] | --controls | check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex>] [--installation-helper <path>|--installation-sha256 <hex>] [--allow-candidate-pins]>"
            );
            ExitCode::from(2)
        }
    }
}
