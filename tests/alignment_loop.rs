//! The loop around `step` in src/alignment.rs: does its contract notice a mistake
//! planted in the caller's own source, with the step left untouched?
//! Tracked in https://github.com/turian/verifyzimtohrli/issues/498.

#[path = "support/loop_contract.rs"]
mod loop_contract;

use std::path::PathBuf;
use std::process::Command;
use verifyzimtohrli::alignment::{from_costs, nsim};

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
// first grid that breaks any clause, the first whose route changes or whose caller
// panics, and then the path on the 3x3 zero grid.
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

fn first(wanted: fn(&str) -> bool) -> String {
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
                if wanted(&broken) {
                    return format!("{rows}x{cols} mask {mask}: {broken}");
                }
            }
        }
    }
    "none".into()
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    println!("{}", first(|_| true));
    println!("{}", first(|broken| !broken.starts_with("decision")));
    let zeros = std::panic::catch_unwind(|| alignment::from_costs(3, 3, &[0.0; 4]).unwrap().path);
    println!("{:?}", zeros.ok());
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
fn replay(name: &str, changes: &[(&str, &str)]) -> [String; 3] {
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
    let lines: Vec<_> = text.lines().map(String::from).collect();
    lines.try_into().unwrap()
}

const READS: &str = "let costs = next.map(|(r, c)| prefix[r][c]);";
const FLAGS: &str = "r < d, e < r, e < d";
const GUARD: &str = "while i + 1 < rows && j + 1 < cols {";
const RETURN: &str = "    Ok(Alignment {\n";
// The caller's own tie check would stop a changed comparison first. Turning
// it into an unused tuple shows what the contract sees without it.
const SELF_CHECK: (&str, &str) = (
    "assert_eq!(\n            selected,",
    "let _ = (\n            selected,",
);

#[test]
fn every_planted_caller_mistake_breaks_the_contract() {
    let zero_path = "Some([(0, 0), (1, 1), (2, 2)])";
    let clean = ["none", "none", zero_path].map(String::from);
    assert_eq!(replay("clean", &[]), clean);

    // Wrong neighbor. The recorded costs agree with the flags, so the
    // caller's own check stays silent.
    let reference = "let costs = [next[0], next[0], next[2]].map(|(r, c)| prefix[r][c]);";
    let estimate = "let costs = [next[0], next[1], next[1]].map(|(r, c)| prefix[r][c]);";
    // Forced tail: append cells after the loop until both last indices.
    let tail = "    while i + 1 < rows || j + 1 < cols {\n        \
                (i, j) = ((i + 1).min(rows - 1), (j + 1).min(cols - 1));\n        \
                path.push((i, j));\n    }\n    Ok(Alignment {\n";
    let row_tail = "    while i + 1 < rows {\n        i += 1;\n        \
                    path.push((i, j));\n    }\n    Ok(Alignment {\n";

    // Per alteration: the smallest grid that breaks any clause, then the
    // smallest that changes the route or stops the caller. Interiors are binary,
    // row-major from the least significant bit; border costs are f64::MAX.
    let both = |found: &'static str| [found, found];
    let cases: [(&str, &[(&str, &str)], [&str; 2]); 12] = [
        (
            "reference-read",
            &[(READS, reference)],
            [
                "2x2 mask 0: decision 0: read [0.0, 0.0, 1.7976931348623157e308], \
                 successors [0.0, 1.7976931348623157e308, 1.7976931348623157e308]",
                "3x3 mask 8: path[2]: expected Some((2, 1)), got Some((1, 2))",
            ],
        ),
        (
            "estimate-read",
            &[(READS, estimate)],
            [
                "3x3 mask 2: decision 1: read [0.0, 0.0, 0.0], successors [0.0, 0.0, 1.0]",
                "3x3 mask 12: path[2]: expected Some((1, 2)), got Some((2, 2))",
            ],
        ),
        (
            "swapped-rd",
            &[(FLAGS, "d < r, e < r, e < d")],
            both(
                "2x2 mask 0: caller panicked: assertion `left == right` failed: walk at (0, 0), \
                 costs [0.0, 1.7976931348623157e308, 1.7976931348623157e308]",
            ),
        ),
        (
            "swapped-rd-unchecked",
            &[(FLAGS, "d < r, e < r, e < d"), SELF_CHECK],
            both("2x2 mask 0: path[1]: expected Some((1, 1)), got Some((1, 0))"),
        ),
        (
            "swapped-er-unchecked",
            &[(FLAGS, "r < d, r < e, e < d"), SELF_CHECK],
            both("3x3 mask 10: path[2]: expected Some((2, 1)), got Some((1, 2))"),
        ),
        // A tie between the cheaper axial moves.
        (
            "loose-er-unchecked",
            &[(FLAGS, "r < d, e <= r, e < d"), SELF_CHECK],
            both("3x3 mask 8: path[2]: expected Some((2, 1)), got Some((1, 2))"),
        ),
        // A tie with the diagonal.
        (
            "loose-ed-unchecked",
            &[(FLAGS, "r < d, e < r, e <= d"), SELF_CHECK],
            both("3x3 mask 0: path[2]: expected Some((2, 2)), got Some((1, 2))"),
        ),
        (
            "early-row-stop",
            &[(GUARD, "while i + 2 < rows && j + 1 < cols {")],
            both("2x2 mask 0: path[1]: expected Some((1, 1)), got None"),
        ),
        (
            "early-column-stop",
            &[(GUARD, "while i + 1 < rows && j + 2 < cols {")],
            both("2x2 mask 0: path[1]: expected Some((1, 1)), got None"),
        ),
        // Both singleton shapes come before any square grid.
        (
            "forced-tail",
            &[(RETURN, tail)],
            both("1x2 mask 0: path[1]: expected None, got Some((0, 1))"),
        ),
        (
            "forced-row-tail-only",
            &[(RETURN, row_tail)],
            both("2x1 mask 0: path[1]: expected None, got Some((1, 0))"),
        ),
        (
            "dropped-origin",
            &[("let mut path = vec![(0, 0)];", "let mut path = Vec::new();")],
            both("1x1 mask 0: path[0]: expected Some((0, 0)), got None"),
        ),
    ];
    let mut same_score = 0;
    for (name, changes, expected) in cases {
        let [broken, route, zeros_path] = replay(name, changes);
        assert_eq!([broken.as_str(), route.as_str()], expected, "{name}");
        // A wrong route can leave the distance alone. The path still differs.
        if name == "loose-ed-unchecked" {
            assert_eq!(zeros_path, "Some([(0, 0), (1, 1), (1, 2)])");
            let zeros = vec![vec![0.0_f32]; 3];
            for route in [[(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 1), (1, 2)]] {
                assert_eq!(nsim(&zeros, &zeros, &route).unwrap().distance, 0.0);
            }
            same_score += 1;
        }
    }
    assert_eq!(same_score, 1);
    // The unaltered source still passes after every alteration.
    assert_eq!(replay("restored", &[]), clean);
}
