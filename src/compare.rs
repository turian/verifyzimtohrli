//! Ordered comparison of a trusted, hash-pinned set of observations and a submission.
use crate::hex::to_hex;
use crate::json::{is_blank, parse_record};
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

impl Budget {
    /// Compute the effective tolerance `a + r * |reference|` for an optional rule.
    /// An omitted rule (`None`) enforces exact `0.0` tolerance (never skipped),
    /// matching `docs/budgets.md` ("We leave unlisted operands exact").
    pub fn effective_tolerance(rule: Option<&Self>, reference: f64) -> Result<f64, &'static str> {
        let tolerance = rule.map_or(0.0, |b| b.absolute + b.relative * reference.abs());
        if !tolerance.is_finite() {
            return Err("budget overflow");
        }
        Ok(tolerance)
    }

    /// The allowances a policy may state: finite, with no sign bit. Zero and
    /// subnormal allowances pass.
    pub fn valid_allowance(absolute: f64, relative: f64) -> bool {
        absolute.is_finite()
            && relative.is_finite()
            && !absolute.is_sign_negative()
            && !relative.is_sign_negative()
    }

    /// Whether one operand agrees. Without a positive tolerance we require equal
    /// words. Equal words agree whatever they decode to, so callers must first
    /// reject nonfinite words, as `Array::values` does.
    fn operand_agrees(same_word: bool, expected: f64, actual: f64, tolerance: f64) -> bool {
        same_word || (tolerance > 0.0 && (expected - actual).abs() <= tolerance)
    }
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
    pub axes: Vec<String>,
    pub coordinate: Vec<i64>,
    pub expected_word: String,
    pub actual_word: String,
    pub expected: f64,
    pub actual: f64,
    pub allowed_error: f64,
    pub path_margin: Option<f64>,
}

/// A route can diverge before the first missing step. Null denotes an
/// exhausted path, even if the buffer contains zero padding at that step.
#[derive(Debug, Serialize)]
pub struct PathDifference {
    pub case: String,
    pub field: String,
    pub step: usize,
    pub expected_length: usize,
    pub actual_length: usize,
    pub expected: Option<[u32; 2]>,
    pub actual: Option<[u32; 2]>,
    pub expected_margin: Option<f64>,
    pub actual_margin: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub verdict: Verdict,
    pub detail: String,
    pub compared_words: usize,
    pub first: Option<Difference>,
    pub path_difference: Option<PathDifference>,
    pub gaps: Vec<Gap>,
}

impl Report {
    fn stop(verdict: Verdict, detail: impl Into<String>) -> Self {
        Self {
            verdict,
            detail: detail.into(),
            compared_words: 0,
            first: None,
            path_difference: None,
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
            || is_blank(&budget.units)
            || !Budget::valid_allowance(budget.absolute, budget.relative)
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

fn is_path(name: &str) -> bool {
    name == "path" || name.ends_with(".path")
}

fn path_difference(
    a: &Case,
    b: &Case,
    name: &str,
    left: &Array,
    right: &Array,
    step: usize,
) -> PathDifference {
    let pair = |path: &Array| {
        (step < path.valid[0]).then(|| {
            // Bundle validation guarantees two canonical u32 words per step.
            [0usize, 1].map(|axis| u32::from_str_radix(&path.words[2 * step + axis], 16).unwrap())
        })
    };
    let margin_name = format!("{name}_margin");
    let margin = |case: &Case, length: usize| {
        fields(case)
            .find(|f| f.name == margin_name)
            .and_then(|f| f.data.as_ref())
            .filter(|arr| {
                arr.axes == ["step"] && arr.origin == [0] && arr.valid == [length] && step < length
            })
            .and_then(|arr| arr.values().ok())
            .map(|values| values[step])
    };
    PathDifference {
        case: a.id.clone(),
        field: name.into(),
        step,
        expected_length: left.valid[0],
        actual_length: right.valid[0],
        expected: pair(left),
        actual: pair(right),
        expected_margin: margin(a, left.valid[0]),
        actual_margin: margin(b, right.valid[0]),
    }
}

// Verify both complete inventories before reporting any numerical match.
fn check_inventory(expected: &Bundle, actual: &Bundle) -> Result<(), Report> {
    let reject = |detail: String| Report::stop(Verdict::Fail, detail);
    if expected.profile != actual.profile || expected.source_revision != actual.source_revision {
        return Err(reject("reference profile or revision changed".into()));
    }
    if expected.policy_id != actual.policy_id || expected.policy_sha256 != actual.policy_sha256 {
        return Err(reject("submission policy ID or digest changed".into()));
    }
    if expected.cases.len() != actual.cases.len() {
        return Err(reject("case count changed".into()));
    }
    for (a, b) in expected.cases.iter().zip(&actual.cases) {
        if a.id != b.id {
            return Err(reject(format!("expected case {}, found {}", a.id, b.id)));
        }
        let id = &a.id;
        if a.fixture.recipe != b.fixture.recipe
            || a.fixture.sample_rate != b.fixture.sample_rate
            || a.fixture.units != b.fixture.units
        {
            return Err(reject(format!(
                "{id}: fixture recipe, rate or units changed"
            )));
        }
        check_layout(
            id,
            "fixture.reference",
            &a.fixture.reference,
            &b.fixture.reference,
        )
        .map_err(reject)?;
        check_layout(
            id,
            "fixture.estimate",
            &a.fixture.estimate,
            &b.fixture.estimate,
        )
        .map_err(reject)?;
        if a.trace.len() != b.trace.len() || a.result.len() != b.result.len() {
            return Err(reject(format!("{id}: changed trace or result count")));
        }
        for (x, y) in fields(a).zip(fields(b)) {
            if x.name != y.name || x.required != y.required {
                return Err(reject(format!(
                    "{id}: expected {} (required={}), found {} (required={})",
                    x.name, x.required, y.name, y.required
                )));
            }
            if let (Some(left), Some(right)) = (&x.data, &y.data) {
                if let Err(detail) = check_layout(id, &x.name, left, right) {
                    let mut report = reject(detail);
                    if is_path(&x.name) && left.valid != right.valid {
                        // Both bundles have passed schema validation. Count only
                        // the common prefix of real coordinate pairs.
                        let step = left
                            .words
                            .chunks_exact(2)
                            .zip(right.words.chunks_exact(2))
                            .take(left.valid[0].min(right.valid[0]))
                            .take_while(|(l, r)| l == r)
                            .count();
                        report.path_difference =
                            Some(path_difference(a, b, &x.name, left, right, step));
                    }
                    return Err(report);
                }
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
    cases: (&Case, &Case),
    name: &str,
    expected: &Array,
    actual: &Array,
    budget: Option<&Budget>,
) -> Result<(), String> {
    let (case, submission) = cases;
    let left = expected.values()?;
    let right = actual.values()?;
    let padded = expected.valid != expected.shape;
    for (i, (&x, &y)) in left.iter().zip(&right).enumerate() {
        if padded && !expected.is_valid_index(i) {
            continue;
        }
        report.compared_words += 1;
        let tolerance = Budget::effective_tolerance(budget, x)
            .map_err(|why| format!("{}/{}: {why}", case.id, name))?;
        // Zero tolerance requires exact word equality, including the sign of zero.
        if Budget::operand_agrees(expected.words[i] == actual.words[i], x, y, tolerance) {
            continue;
        }
        let index = coordinates(i, &expected.shape);
        if is_path(name) {
            report.path_difference = Some(path_difference(case, submission, name, expected, actual, index[0]));
        }
        report.verdict = Verdict::Fail;
        report.detail = format!("{}/{}: first differing operand", case.id, name);
        report.first = Some(Difference {
            case: case.id.clone(),
            field: name.into(),
            axes: expected.axes.clone(),
            // Array validation bounds each axis and its last logical coordinate.
            coordinate: expected
                .origin
                .iter()
                .zip(&index)
                .map(|(&start, &offset)| start + offset as i64)
                .collect(),
            index,
            expected_word: expected.words[i].clone(),
            actual_word: actual.words[i].clone(),
            expected: x,
            actual: y,
            allowed_error: tolerance,
            path_margin: report.path_difference.as_ref().and_then(|p| p.expected_margin),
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
            compare_array(&mut report, (a, b), name, x, y, None)?;
            if report.first.is_some() {
                return Ok(report);
            }
        }
        for (x, y) in fields(a).zip(fields(b)) {
            if let (Some(left), Some(right)) = (&x.data, &y.data) {
                let budget = policy.budgets.iter().find(|rule| rule.field == x.name);
                compare_array(&mut report, (a, b), &x.name, left, right, budget)?;
                if report.first.is_some() {
                    return Ok(report);
                }
            }
        }
    }
    Ok(report)
}

fn read_bundle(bytes: &[u8]) -> Result<Bundle, String> {
    let bundle: Bundle = parse_record(bytes).map_err(|e| e.to_string())?;
    bundle.validate()?;
    Ok(bundle)
}

/// The expected digest must come from the verifier, never the submission.
pub fn compare(pin: &str, expected: &[u8], policy: &[u8], actual: &[u8], explore: bool) -> Report {
    if to_hex(Sha256::digest(expected)) != pin {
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
    if to_hex(Sha256::digest(policy)) != expected.policy_sha256 {
        return Report::stop(Verdict::Blocked, "policy digest changed");
    }
    let policy: Policy = match parse_record(policy) {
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
    if let Err(report) = check_inventory(&expected, &actual) {
        return report;
    }
    evaluate(&expected, &actual, &policy, explore)
        .unwrap_or_else(|e| Report::stop(Verdict::Blocked, e))
}

#[cfg(kani)]
#[path = "proofs/compare.rs"]
mod proofs;
