//! The driver-580 lane: how often we may retry an outage, and when a prior live
//! result may stand in for a new one. We never read a recorded verdict. A reused
//! result is the prior run's raw observation, judged again by the live reader.
use super::{Blocked, Check, Failed, Index, Path, Value, pinned};
use serde::Deserialize;
use verifyzimtohrli::json::record_from_value;

/// This run's attempts.
const RECORD: &str = "driver-580.json";
/// The dependency lock freshly resolved for this run.
const LOCK: &str = "driver-580.lock";
/// The record of the run whose live result we reuse.
const PRIOR: &str = "driver-580.prior.json";
pub(super) const FILES: [&str; 3] = [RECORD, LOCK, PRIOR];
/// One attempt and two retries.
const ATTEMPTS: usize = 3;
const SCHEMA: &str = "driver-580-lane-v1";

/// Judges one observation against the wheel and lock digests that it must name.
type Judge = fn(&Value, &str, &str) -> Check<()>;

/// No reader for the three driver-580 controls exists yet, so nothing passes.
pub(super) fn unread(_: &Value, _: &str, _: &str) -> Check<()> {
    Err(Blocked(
        "no driver-580 reader yet, so no driver-580 observation can pass".into(),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    wheel_sha256: String,
    lockfile_sha256: String,
    attempts: Vec<Attempt>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Attempt {
    outcome: String,
    observation: Option<Value>,
}

#[derive(Debug, PartialEq)]
pub(super) enum Lane {
    Live,
    Reused,
}

/// Whether a record ends in a live pass (`true`) or in an outage that used every
/// attempt (`false`). Anything else is an error.
fn read(name: &str, raw: Value, wheel: &str, lock: &str, judge: Judge) -> Check<bool> {
    let record: Record =
        record_from_value(raw).map_err(|_| Blocked(format!("invalid {name} schema")))?;
    if record.schema != SCHEMA {
        return Err(Blocked(format!("invalid {name} schema")));
    }
    if record.wheel_sha256 != wheel || record.lockfile_sha256 != lock {
        return Err(Blocked(format!(
            "{name} is for other wheel or lockfile bytes"
        )));
    }
    let mut observed = Vec::new();
    for (number, attempt) in record.attempts.iter().enumerate() {
        match (attempt.outcome.as_str(), &attempt.observation) {
            ("outage", None) => {}
            ("observed", Some(observation)) => {
                observed.push((number, judge(observation, wheel, lock)));
            }
            _ => return Err(Blocked(format!("invalid {name} attempt"))),
        }
    }
    // An observed failure stays a failure, however many attempts follow it.
    for (_, result) in &observed {
        if let Err(Failed(msg)) = result {
            return Err(Failed(msg.clone()));
        }
    }
    let count = record.attempts.len();
    if count == 0 || count > ATTEMPTS {
        return Err(Blocked(format!(
            "{name} holds {count} attempts, allowed 1 to {ATTEMPTS}"
        )));
    }
    match observed.pop() {
        Some((number, result)) if number + 1 == count && observed.is_empty() => {
            result.map(|()| true)
        }
        Some(_) => Err(Blocked(format!("{name} retried after an observed result"))),
        None if count < ATTEMPTS => Err(Blocked(format!(
            "{name} driver-580 outage after {count} of {ATTEMPTS} attempts, retry"
        ))),
        None => Ok(false),
    }
}

/// Judge the lane if any of its files was submitted.
pub(super) fn check(dir: &Path, index: &Index, judge: Judge) -> Check<Option<Lane>> {
    if !FILES.iter().any(|name| index.files.contains_key(*name)) {
        return Ok(None);
    }
    // The index pins the lock bytes. Their digest is this run's lockfile identity.
    let lock = index
        .files
        .get(LOCK)
        .ok_or_else(|| Blocked(format!("missing {LOCK}")))?;
    pinned(&dir.join(LOCK), lock, 4 << 20)?;
    let wheel = &index.wheel_sha256;
    let record = index.attachment(dir, RECORD)?;
    let prior = index.files.contains_key(PRIOR);
    if read(RECORD, record, wheel, lock, judge)? {
        if prior {
            return Err(Blocked(format!("unexpected {PRIOR} beside a live result")));
        }
        return Ok(Some(Lane::Live));
    }
    if !prior {
        return Err(Blocked(format!(
            "driver-580 outage after {ATTEMPTS} attempts and no prior live result to reuse"
        )));
    }
    if !read(PRIOR, index.attachment(dir, PRIOR)?, wheel, lock, judge)? {
        return Err(Blocked(format!("{PRIOR} holds no live result to reuse")));
    }
    Ok(Some(Lane::Reused))
}

#[cfg(test)]
mod tests {
    use super::super::observations::tests::synthetic;
    use super::super::{Problem, digest, run, tests::Bundle};
    use super::*;
    use serde_json::json;

    const LOCKED: &[u8] = b"torch==2.14.1\n";

    /// A stand-in for the missing reader. It is never run evidence.
    fn stand_in(observation: &Value, wheel: &str, lock: &str) -> Check<()> {
        if observation["wheel"] != wheel || observation["lock"] != lock {
            return Err(Blocked("observation of other bytes".into()));
        }
        match observation["pass"].as_bool() {
            Some(true) => Ok(()),
            Some(false) => Err(Failed("control failed".into())),
            None => Err(Blocked("incomplete observation".into())),
        }
    }

    fn outage() -> Value {
        json!({"outcome": "outage"})
    }

    fn observed(wheel: &str, pass: Value) -> Value {
        json!({"outcome": "observed",
               "observation": {"wheel": wheel, "lock": digest(LOCKED), "pass": pass}})
    }

    fn record(wheel: &str, attempts: &[Value]) -> Value {
        json!({"schema": SCHEMA, "wheel_sha256": wheel,
               "lockfile_sha256": digest(LOCKED), "attempts": attempts})
    }

    fn put(bundle: &mut Bundle, name: &str, value: &Value) {
        bundle.add(name, &serde_json::to_vec(value).unwrap());
    }

    /// An outage on every attempt, and a prior live pass on the same bytes.
    fn reuse(bundle: &mut Bundle) {
        let wheel = bundle.index.wheel_sha256.clone();
        bundle.add(LOCK, LOCKED);
        put(
            bundle,
            RECORD,
            &record(&wheel, &[outage(), outage(), outage()]),
        );
        put(
            bundle,
            PRIOR,
            &record(&wheel, &[observed(&wheel, json!(true))]),
        );
    }

    fn judged(bundle: &Bundle) -> Check<Option<Lane>> {
        check(&bundle.dir, &bundle.index, stand_in)
    }

    fn blocked(result: Check<Option<Lane>>, why: &str) {
        assert!(
            matches!(&result, Err(Blocked(msg)) if msg.contains(why)),
            "{why}: {result:?}"
        );
    }

    #[test]
    fn retries_are_bounded_and_an_exhausted_outage_blocks() {
        let mut bundle = Bundle::new();
        assert_eq!(judged(&bundle), Ok(None));
        let wheel = bundle.index.wheel_sha256.clone();
        bundle.add(LOCK, LOCKED);
        for (count, why) in [
            (0, "allowed 1 to 3"),
            (1, "1 of 3 attempts, retry"),
            (2, "2 of 3 attempts, retry"),
            (3, "no prior live result"),
            (4, "allowed 1 to 3"),
        ] {
            put(&mut bundle, RECORD, &record(&wheel, &vec![outage(); count]));
            blocked(judged(&bundle), why);
        }
        let pass = observed(&wheel, json!(true));
        put(
            &mut bundle,
            RECORD,
            &record(&wheel, &[outage(), pass.clone()]),
        );
        assert_eq!(judged(&bundle), Ok(Some(Lane::Live)));
        for (attempts, why) in [
            (
                vec![pass.clone(), outage()],
                "retried after an observed result",
            ),
            (
                vec![pass.clone(), pass.clone()],
                "retried after an observed result",
            ),
            (
                vec![observed(&wheel, Value::Null), pass.clone()],
                "retried after",
            ),
            (vec![outage(), outage(), outage(), pass], "allowed 1 to 3"),
            (vec![observed(&wheel, Value::Null)], "incomplete"),
            (vec![json!({"outcome": "observed"})], "invalid"),
            (vec![json!({"outcome": "skipped"})], "invalid"),
            (
                vec![json!({"outcome": "outage", "observation": {}})],
                "invalid",
            ),
        ] {
            put(&mut bundle, RECORD, &record(&wheel, &attempts));
            blocked(judged(&bundle), why);
        }
        // A pass or further outages after a failure cannot hide it.
        let fail = observed(&wheel, json!(false));
        for after in [observed(&wheel, json!(true)), outage()] {
            put(&mut bundle, RECORD, &record(&wheel, &[fail.clone(), after]));
            assert_eq!(
                judged(&bundle),
                Err(Problem::Failed("control failed".into()))
            );
        }
    }

    #[test]
    fn only_a_prior_live_pass_on_identical_bytes_is_reused() {
        let mut bundle = Bundle::new();
        let wheel = bundle.index.wheel_sha256.clone();
        reuse(&mut bundle);
        assert_eq!(judged(&bundle), Ok(Some(Lane::Reused)));

        let other = digest(b"rebuilt wheel");
        let live = observed(&wheel, json!(true));
        let good = record(&wheel, std::slice::from_ref(&live));
        let edited = |pointer: &str, value: Value| {
            let mut v = good.clone();
            *v.pointer_mut(pointer).unwrap() = value;
            v
        };
        let mut verdict = good.clone();
        verdict["result"] = json!("PASS");
        for (prior, why) in [
            (
                edited("/wheel_sha256", json!(other)),
                "other wheel or lockfile",
            ),
            (
                edited("/lockfile_sha256", json!(digest(b"old lock"))),
                "other wheel or lockfile",
            ),
            (edited("/schema", json!("driver-580-lane-v0")), "schema"),
            // A new header over an old observation.
            (
                edited("/attempts/0/observation/wheel", json!(other)),
                "other bytes",
            ),
            (
                edited("/attempts/0/observation/lock", json!(other)),
                "other bytes",
            ),
            (
                edited("/attempts/0/observation/pass", Value::Null),
                "incomplete",
            ),
            // A BLOCKED or reused run has no live result of its own to pass on.
            (
                record(&wheel, &[outage(), outage(), outage()]),
                "holds no live result",
            ),
            (record(&wheel, &[outage()]), "retry"),
            (verdict, "schema"),
        ] {
            put(&mut bundle, PRIOR, &prior);
            blocked(judged(&bundle), why);
        }
        put(
            &mut bundle,
            PRIOR,
            &record(&wheel, &[observed(&wheel, json!(false))]),
        );
        assert!(matches!(judged(&bundle), Err(Problem::Failed(_))));

        // A dependency moved: the fresh lock differs by one byte.
        reuse(&mut bundle);
        bundle.add(LOCK, b"torch==2.14.2\n");
        blocked(judged(&bundle), "other wheel or lockfile");
        // The wheel was rebuilt.
        reuse(&mut bundle);
        bundle.index.wheel_sha256 = other;
        blocked(judged(&bundle), "other wheel or lockfile");
        bundle.index.wheel_sha256 = wheel.clone();

        // Reuse needs an exhausted outage, and never replaces a live run.
        reuse(&mut bundle);
        put(&mut bundle, RECORD, &record(&wheel, &[outage(), outage()]));
        blocked(judged(&bundle), "retry");
        put(&mut bundle, RECORD, &good);
        blocked(judged(&bundle), "beside a live result");
        for name in FILES {
            reuse(&mut bundle);
            bundle.index.files.remove(name);
            let why = if name == PRIOR {
                "no prior live result"
            } else {
                name
            };
            blocked(judged(&bundle), why);
        }
        // Bytes changed under the pinned index.
        for name in FILES {
            reuse(&mut bundle);
            std::fs::write(bundle.dir.join(name), b"{}").unwrap();
            blocked(judged(&bundle), "digest mismatch");
        }
    }

    #[test]
    fn the_gate_applies_the_rule_and_cannot_yet_pass_the_lane() {
        let mut bundle = synthetic();
        reuse(&mut bundle);
        let mut args = bundle.args();
        for scoped in [false, true] {
            if scoped {
                args.push("--observations-only".into());
            }
            assert!(matches!(run(&args), Err(Blocked(s)) if s.contains("no driver-580 reader")));
        }
        let wheel = bundle.index.wheel_sha256.clone();
        put(
            &mut bundle,
            RECORD,
            &record(&wheel, &[outage(), outage(), outage()]),
        );
        bundle.index.files.remove(PRIOR);
        assert!(
            matches!(run(&bundle.args()), Err(Blocked(s)) if s.contains("no prior live result"))
        );
    }
}
