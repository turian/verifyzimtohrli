//! Ordered comparison of a trusted, hash-pinned set of observations and a submission.
use crate::schema::{Array, Authority, Bundle, Case, Dtype, Field};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub field: String,
    pub units: String,
    pub absolute: f64,
    pub relative: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    version: u32,
    id: String,
    budgets: Vec<Budget>,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum Verdict {
    Pass,
    Fail,
    Blocked,
    Unmeasured,
    Unsupported,
    Skipped,
}

#[derive(Debug, Serialize)]
pub struct Gap {
    pub case: String,
    pub field: String,
    pub side: &'static str,
    pub required: bool,
    pub status: Verdict,
    pub reason: String,
}

#[derive(Debug, Serialize)]
pub struct Difference {
    pub case: String,
    pub field: String,
    pub index: Vec<usize>,
    pub expected_word: String,
    pub actual_word: String,
    pub expected: f64,
    pub actual: f64,
    pub allowed_error: f64,
    pub path_margin: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub verdict: Verdict,
    pub detail: String,
    pub compared_words: usize,
    pub first: Option<Difference>,
    pub gaps: Vec<Gap>,
}

impl Report {
    fn stop(verdict: Verdict, detail: impl Into<String>) -> Self {
        Self {
            verdict,
            detail: detail.into(),
            compared_words: 0,
            first: None,
            gaps: vec![],
        }
    }
}

fn fields(case: &Case) -> impl Iterator<Item = &Field> {
    case.trace.iter().chain(&case.result)
}

fn check_policy(policy: &Policy, expected: &Bundle) -> Result<(), String> {
    if policy.version != 1 || policy.id != expected.policy_id {
        return Err("wrong policy version or ID".into());
    }
    for case in &expected.cases {
        if !fields(case).any(|f| f.required) {
            return Err(format!("{}: no required observations in the reference", case.id));
        }
    }
    let mut seen = HashSet::new();
    for budget in &policy.budgets {
        if !seen.insert(&budget.field)
            || budget.units.trim().is_empty()
            || !budget.absolute.is_finite()
            || !budget.relative.is_finite()
            || budget.absolute < 0.0
            || budget.relative < 0.0
        {
            return Err(format!("invalid or duplicate budget for {}", budget.field));
        }
        let mut observed = false;
        for field in expected.cases.iter().flat_map(fields).filter(|f| f.name == budget.field) {
            if let Some(a) = &field.data {
                observed = true;
                if !matches!(a.dtype, Dtype::F32 | Dtype::F64) {
                    return Err(format!("{} requires exact integer comparison", field.name));
                }
            }
        }
        if !observed {
            return Err(format!("budget has no reference data for {}", budget.field));
        }
    }
    Ok(())
}

fn check_layout(id: &str, field: &str, a: &Array, b: &Array) -> Result<(), String> {
    if a.dtype != b.dtype || a.axes != b.axes || a.shape != b.shape
        || a.origin != b.origin || a.valid != b.valid
    {
        let layout = |arr: &Array| format!(
            "{:?} axes {:?}, shape {:?}, origin {:?}, valid {:?}",
            arr.dtype, arr.axes, arr.shape, arr.origin, arr.valid
        );
        return Err(format!("{id}/{field}: expected {}, got {}", layout(a), layout(b)));
    }
    Ok(())
}

// Verify both complete inventories before reporting any numerical match.
fn check_inventory(expected: &Bundle, actual: &Bundle) -> Result<(), String> {
    if expected.profile != actual.profile || expected.source_revision != actual.source_revision {
        return Err("reference profile or revision changed".into());
    }
    if expected.policy_id != actual.policy_id || expected.policy_sha256 != actual.policy_sha256 {
        return Err("submission policy ID or digest changed".into());
    }
    if expected.cases.len() != actual.cases.len() {
        return Err("case count changed".into());
    }
    for (a, b) in expected.cases.iter().zip(&actual.cases) {
        if a.id != b.id {
            return Err(format!("expected case {}, found {}", a.id, b.id));
        }
        let id = &a.id;
        if a.fixture.recipe != b.fixture.recipe
            || a.fixture.sample_rate != b.fixture.sample_rate
            || a.fixture.units != b.fixture.units
        {
            return Err(format!("{id}: fixture recipe, rate or units changed"));
        }
        check_layout(id, "fixture.reference", &a.fixture.reference, &b.fixture.reference)?;
        check_layout(id, "fixture.estimate", &a.fixture.estimate, &b.fixture.estimate)?;
        if a.trace.len() != b.trace.len() || a.result.len() != b.result.len() {
            return Err(format!("{id}: changed trace or result count"));
        }
        for (x, y) in fields(a).zip(fields(b)) {
            if x.name != y.name || x.required != y.required {
                return Err(format!("{id}: expected {} (required={}), found {} (required={})",
                    x.name, x.required, y.name, y.required));
            }
            if let (Some(left), Some(right)) = (&x.data, &y.data) {
                check_layout(id, &x.name, left, right)?;
            }
        }
    }
    Ok(())
}

fn record_gap(report: &mut Report, case: &Case, field: &Field, side: &'static str) {
    let status = match field.authority {
        Authority::Failed if side == "expected" => Verdict::Blocked,
        Authority::Failed => Verdict::Fail,
        Authority::Skipped => Verdict::Skipped,
        Authority::Unsupported => Verdict::Unsupported,
        _ => Verdict::Unmeasured,
    };
    report.gaps.push(Gap {
        case: case.id.clone(),
        field: field.name.clone(),
        side,
        required: field.required,
        status,
        reason: field.reason.clone().unwrap_or_else(|| "prediction only".into()),
    });
}

fn coordinates(mut offset: usize, shape: &[usize]) -> Vec<usize> {
    let mut index = vec![0; shape.len()];
    for (coordinate, &size) in index.iter_mut().zip(shape).rev() {
        *coordinate = offset % size;
        offset /= size;
    }
    index
}

fn compare_array(
    report: &mut Report,
    case: &Case,
    name: &str,
    expected: &Array,
    actual: &Array,
    budget: Option<&Budget>,
) -> Result<(), String> {
    let left = expected.values()?;
    let right = actual.values()?;
    let padded = expected.valid != expected.shape;
    for (i, (&x, &y)) in left.iter().zip(&right).enumerate() {
        if padded && !expected.is_valid_index(i) {
            continue;
        }
        report.compared_words += 1;
        let tolerance = budget.map_or(0.0, |b| b.absolute + b.relative * x.abs());
        if !tolerance.is_finite() {
            return Err(format!("{}/{}: budget overflow", case.id, name));
        }
        if expected.words[i] == actual.words[i] || (budget.is_some() && (x - y).abs() <= tolerance) {
            continue;
        }
        let index = coordinates(i, &expected.shape);
        // A missing margin is distinct from a measured tie.
        let path_margin = if name == "path" || name.ends_with(".path") {
            let margin = format!("{name}_margin");
            fields(case).find(|f| f.name == margin)
                .and_then(|f| f.data.as_ref())
                .filter(|a| a.axes == ["step"] && a.valid == [expected.valid[0]])
                .and_then(|a| a.values().ok())
                .and_then(|v| v.get(index[0]).copied())
        } else {
            None
        };
        report.verdict = Verdict::Fail;
        report.detail = format!("{}/{}: first differing operand", case.id, name);
        report.first = Some(Difference {
            case: case.id.clone(),
            field: name.into(),
            index,
            expected_word: expected.words[i].clone(),
            actual_word: actual.words[i].clone(),
            expected: x,
            actual: y,
            allowed_error: tolerance,
            path_margin,
        });
        break;
    }
    Ok(())
}

// Record all declared gaps even if the first numerical difference occurs
// before a missing observation in this case or a later one.
fn coverage(expected: &Bundle, actual: &Bundle, explore: bool) -> Report {
    let mut report = Report::stop(Verdict::Pass, "all declared observations agree");
    for (a, b) in expected.cases.iter().zip(&actual.cases) {
        for (x, y) in fields(a).zip(fields(b)) {
            for (field, side) in [(x, "expected"), (y, "submission")] {
                if field.data.is_none() || field.authority == Authority::Predicted {
                    record_gap(&mut report, a, field, side);
                }
            }
            if x.authority == Authority::Measured && y.authority == Authority::Derived {
                report.gaps.push(Gap {
                    case: a.id.clone(),
                    field: x.name.clone(),
                    side: "submission",
                    required: x.required,
                    status: Verdict::Unmeasured,
                    reason: "derived value in place of measurement".into(),
                });
            }
        }
    }
    if !report.gaps.is_empty() {
        report.detail = "incomplete observations, see gaps".into();
        report.verdict = if report.gaps.iter().any(|g| g.status == Verdict::Fail) {
            Verdict::Fail
        } else if !explore && report.gaps.iter().any(|g| g.required) {
            Verdict::Blocked
        } else if report.gaps.iter().all(|g| g.status == report.gaps[0].status) {
            report.gaps[0].status
        } else {
            Verdict::Unmeasured
        };
    }
    report
}

fn evaluate(expected: &Bundle, actual: &Bundle, policy: &Policy, explore: bool) -> Result<Report, String> {
    let mut report = coverage(expected, actual, explore);
    for (a, b) in expected.cases.iter().zip(&actual.cases) {
        for (name, x, y) in [
            ("fixture.reference", &a.fixture.reference, &b.fixture.reference),
            ("fixture.estimate", &a.fixture.estimate, &b.fixture.estimate),
        ] {
            compare_array(&mut report, a, name, x, y, None)?;
            if report.first.is_some() {
                return Ok(report);
            }
        }
        for (x, y) in fields(a).zip(fields(b)) {
            if let (Some(left), Some(right)) = (&x.data, &y.data) {
                let budget = policy.budgets.iter().find(|rule| rule.field == x.name);
                compare_array(&mut report, a, &x.name, left, right, budget)?;
                if report.first.is_some() {
                    return Ok(report);
                }
            }
        }
    }
    Ok(report)
}

fn read_bundle(bytes: &[u8]) -> Result<Bundle, String> {
    let bundle: Bundle = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    bundle.validate()?;
    Ok(bundle)
}

/// The expected digest must come from the verifier, never the submission.
pub fn compare(pin: &str, expected: &[u8], policy: &[u8], actual: &[u8], explore: bool) -> Report {
    if format!("{:x}", Sha256::digest(expected)) != pin {
        return Report::stop(Verdict::Blocked, "expected bundle digest changed");
    }
    let expected = match read_bundle(expected) {
        Ok(b) => b,
        Err(e) => return Report::stop(Verdict::Blocked, format!("expected bundle: {e}")),
    };
    // A failed reference cannot judge even an otherwise well-formed submission.
    for case in &expected.cases {
        if let Some(field) = fields(case).find(|f| f.authority == Authority::Failed) {
            let mut report = Report::stop(Verdict::Blocked, "expected bundle reports a failed observation");
            record_gap(&mut report, case, field, "expected");
            return report;
        }
    }
    if format!("{:x}", Sha256::digest(policy)) != expected.policy_sha256 {
        return Report::stop(Verdict::Blocked, "policy digest changed");
    }
    let policy: Policy = match serde_json::from_slice(policy) {
        Ok(p) => p,
        Err(e) => return Report::stop(Verdict::Blocked, format!("policy: {e}")),
    };
    if let Err(e) = check_policy(&policy, &expected) {
        return Report::stop(Verdict::Blocked, e);
    }
    let actual = match read_bundle(actual) {
        Ok(b) => b,
        Err(e) => return Report::stop(Verdict::Fail, format!("submission: {e}")),
    };
    if let Err(e) = check_inventory(&expected, &actual) {
        return Report::stop(Verdict::Fail, e);
    }
    evaluate(&expected, &actual, &policy, explore)
        .unwrap_or_else(|e| Report::stop(Verdict::Blocked, e))
}
