//! The caller around the proved walk in src/alignment.rs: does its contract notice
//! a mistake planted in the code that the Lean proof does not cover?
//! Tracked in https://github.com/turian/verifyzimtohrli/issues/498.

#[path = "support/loop_contract.rs"]
mod loop_contract;

use std::path::PathBuf;
use std::process::Command;
use verifyzimtohrli::alignment::from_costs;

const CALLER: &str = include_str!("../src/alignment.rs");
const STEP: &str = include_str!("../src/alignment_step.rs");
const CONTRACT: &str = include_str!("support/loop_contract.rs");

fn contract(rows: usize, cols: usize, interior: &[f64]) -> Result<(), String> {
    let trace = from_costs(rows, cols, interior).unwrap();
    let walk: Vec<_> = trace
        .walk
        .iter()
        .map(|d| (d.at, d.costs, d.selected, d.margin))
        .collect();
    loop_contract::check(&trace.prefix, &walk, &trace.path)
}

#[test]
fn the_production_loop_keeps_the_contract() {
    for rows in 1..=4 {
        for cols in 1..=4 {
            let n = (rows - 1) * (cols - 1);
            for mask in 0..(1_usize << n) {
                let interior: Vec<_> = (0..n).map(|bit| ((mask >> bit) & 1) as f64).collect();
                assert_eq!(
                    contract(rows, cols, &interior),
                    Ok(()),
                    "{rows}x{cols} {mask}"
                );
            }
        }
    }
    // The longest axes that pass the 4096-cell guard.
    for (rows, cols) in [(1, 4096), (4096, 1), (2, 2048), (2048, 2)] {
        let interior = vec![0.0; (rows - 1) * (cols - 1)];
        assert_eq!(contract(rows, cols, &interior), Ok(()), "{rows}x{cols}");
    }
}

// Runs inside each altered copy. Over the ordered binary inventory it prints the
// first grid that breaks a clause or whose caller panics.
const MAIN: &str = r#"#![allow(dead_code)]
mod alignment;
mod alignment_step;
mod contract;

fn run(rows: usize, cols: usize, mask: usize) -> Result<(), String> {
    let n = (rows - 1) * (cols - 1);
    let interior: Vec<_> = (0..n).map(|bit| ((mask >> bit) & 1) as f64).collect();
    let trace = alignment::from_costs(rows, cols, &interior).unwrap();
    let walk: Vec<_> = trace
        .walk
        .iter()
        .map(|d| (d.at, d.costs, d.selected, d.margin))
        .collect();
    contract::check(&trace.prefix, &walk, &trace.path)
}

fn first() -> String {
    for rows in 1..=4 {
        for cols in 1..=4 {
            for mask in 0..(1_usize << ((rows - 1) * (cols - 1))) {
                let broken = match std::panic::catch_unwind(|| run(rows, cols, mask)) {
                    Ok(Ok(())) => continue,
                    Ok(Err(broken)) => broken,
                    Err(panic) => {
                        let message = panic.downcast_ref::<String>().unwrap();
                        format!("caller panicked: {}", message.lines().next().unwrap())
                    }
                };
                return format!("{rows}x{cols} mask {mask}: {broken}");
            }
        }
    }
    "none".into()
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    println!("{}", first());
}
"#;

fn replace_once(source: &str, from: &str, to: &str) -> String {
    assert_eq!(
        source.matches(from).count(),
        1,
        "stale substitution: {from}"
    );
    source.replacen(from, to, 1)
}

/// Compile a copy of the caller with these substitutions and run it.
fn replay(name: &str, changes: &[(&str, &str)]) -> String {
    let mut caller = replace_once(CALLER, "use serde::Serialize;\n", "");
    caller = caller.replace("#[derive(Debug, Serialize)]", "#[derive(Debug)]");
    for &(from, to) in changes {
        caller = replace_once(&caller, from, to);
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("alignment-loop-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in [
        ("main.rs", MAIN),
        ("alignment.rs", &caller),
        ("alignment_step.rs", STEP),
        ("contract.rs", CONTRACT),
    ] {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let binary = dir.join("replay");
    let built = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
        .current_dir(env!("CARGO_MANIFEST_DIR")) // for the pinned toolchain
        .args(["--edition=2024", "-o"])
        .arg(&binary)
        .arg(dir.join("main.rs"))
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = Command::new(&binary).output().unwrap();
    assert!(ran.status.success(), "{name}: {ran:?}");
    std::fs::remove_dir_all(&dir).unwrap();
    let text = String::from_utf8(ran.stdout).unwrap();
    text.trim_end().into()
}

const BOUNDS: &str = "((rows - 1) as u32, (cols - 1) as u32)";
const PATH: &str = "(i as usize, j as usize)";
const READS: &str = "let costs = next.map(|(r, c)| prefix[r][c]);";
const RECORDS: &str = "for pair in path.windows(2) {\n        let [(i, j), selected]";
const MARGIN: &str = "margin: costs[order[1]] - costs[order[0]],";
const RETURN: &str = "    Ok(Alignment {\n";

#[test]
fn every_planted_caller_mistake_breaks_the_contract() {
    assert_eq!(replay("clean", &[]), "none");

    let reference = "let costs = [next[0], next[0], next[2]].map(|(r, c)| prefix[r][c]);";
    let estimate = "let costs = [next[0], next[1], next[1]].map(|(r, c)| prefix[r][c]);";
    // Extend the path after the caller has checked it.
    let tail = "    let mut path = path;\n    let &(i, j) = path.last().unwrap();\n    \
                if i + 1 < rows {\n        path.push((i + 1, j));\n    }\n    Ok(Alignment {\n";

    // Per alteration: the first grid that breaks a clause or stops the caller.
    // Interiors are binary, row-major from the least significant bit; border
    // costs are f64::MAX.
    let cases: [(&str, &[(&str, &str)], &str); 7] = [
        (
            "swapped-bounds",
            &[(BOUNDS, "((cols - 1) as u32, (rows - 1) as u32)")],
            "3x4 mask 16: caller panicked: index out of bounds: the len is 3 but the index is 3",
        ),
        (
            "transposed-path",
            &[(PATH, "(j as usize, i as usize)")],
            "3x3 mask 8: caller panicked: assertion `left == right` failed: walk at (1, 1), \
             costs [0.9039478621445176, 0.0, 0.0]",
        ),
        (
            "reference-record",
            &[(READS, reference)],
            "2x2 mask 0: decision 0: read [0.0, 0.0, 1.7976931348623157e308], \
             successors [0.0, 1.7976931348623157e308, 1.7976931348623157e308]",
        ),
        (
            "estimate-record",
            &[(READS, estimate)],
            "3x3 mask 2: decision 1: read [0.0, 0.0, 0.0], successors [0.0, 0.0, 1.0]",
        ),
        (
            "missing-record",
            &[(
                RECORDS,
                "for pair in path.windows(2).skip(1) {\n        let [(i, j), selected]",
            )],
            "2x2 mask 0: 0 decisions for 2 cells",
        ),
        (
            "wrong-margin",
            &[(MARGIN, "margin: costs[order[2]] - costs[order[0]],")],
            "3x3 mask 2: decision 1: wrong margin 1",
        ),
        (
            "forced-tail",
            &[(RETURN, tail)],
            "2x1 mask 0: path[1]: expected None, got Some((1, 0))",
        ),
    ];
    for (name, changes, expected) in cases {
        assert_eq!(replay(name, changes), expected, "{name}");
    }
    // The unaltered source still passes after every alteration.
    assert_eq!(replay("restored", &[]), "none");
}
