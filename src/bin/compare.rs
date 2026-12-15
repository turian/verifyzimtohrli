use serde_json::json;
use std::{env, fs, process::ExitCode};
use verifyzimtohrli::compare::{compare, Report, Verdict};

fn run(args: &[String]) -> Result<Report, String> {
    let explore = args.first().is_some_and(|arg| arg == "--explore");
    let [pin, expected, policy, submission] = &args[usize::from(explore)..] else {
        return Err("usage: compare [--explore] EXPECTED_SHA256 EXPECTED POLICY SUBMISSION".into());
    };
    let read = |path: &String| fs::read(path).map_err(|e| format!("{path}: {e}"));
    Ok(compare(pin, &read(expected)?, &read(policy)?, &read(submission)?, explore))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let command = args.iter()
        .map(|s| format!("'{}'", s.replace('\'', "'\\''")))
        .collect::<Vec<_>>()
        .join(" ");
    let report = match run(&args[1..]) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("BLOCKED {error}");
            println!("{}", json!({"verdict": "BLOCKED", "detail": error, "replay": command}));
            return ExitCode::from(2);
        }
    };
    let mut output = serde_json::to_value(&report).expect("finite, serializable report");
    output["replay"] = json!(command);
    println!("{output}");
    eprintln!("{} {} ({} words)", output["verdict"].as_str().unwrap(), report.detail, report.compared_words);
    if let Some(diff) = report.first {
        eprintln!("index {:?}, expected {} (0x{}), got {} (0x{}), allowed error {}, path margin {:?}",
            diff.index, diff.expected, diff.expected_word, diff.actual, diff.actual_word,
            diff.allowed_error, diff.path_margin);
        if !diff.axes.is_empty() {
            let named = diff
                .axes
                .iter()
                .zip(&diff.coordinate)
                .map(|(axis, value)| format!("{}={value}", axis.escape_debug()))
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!("coordinate [{named}]");
        }
    }
    if let Some(path) = report.path_difference {
        let operand = |pair: Option<[u32; 2]>, margin: Option<f64>| match pair {
            None => "end".into(),
            Some([i, j]) => format!(
                "({i}, {j}), margin {}",
                margin.map_or("unknown".into(), |m| m.to_string())
            ),
        };
        eprintln!(
            "{}/{} step {}: expected {} (length {}), got {} (length {})",
            path.case,
            path.field,
            path.step,
            operand(path.expected, path.expected_margin),
            path.expected_length,
            operand(path.actual, path.actual_margin),
            path.actual_length
        );
    }
    for gap in report.gaps {
        eprintln!("{}/{} {} {:?}: {}", gap.case, gap.field, gap.side, gap.status, gap.reason);
    }
    if report.verdict != Verdict::Pass {
        eprintln!("Replay with {command}");
    }
    match report.verdict {
        Verdict::Pass => ExitCode::SUCCESS,
        Verdict::Fail => ExitCode::FAILURE,
        _ => ExitCode::from(2),
    }
}
