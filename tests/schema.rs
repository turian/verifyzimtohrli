use std::process::Command;
use verifyzimtohrli::schema::{Authority, Bundle, Dtype, Fixture};

fn example() -> Bundle {
    serde_json::from_str(include_str!("../schemas/example.json")).unwrap()
}

fn go_encode(fault: &str) -> Bundle {
    let output = Command::new("go")
        .args(["run", "schemas/example.go", "-fault", fault])
        .env("GOPROXY", "off")
        .env("GOTOOLCHAIN", "local")
        .output()
        .expect("Go is required for the independent encoder");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn independent_wire_round_trip() {
    let mut bundle = go_encode("");
    bundle.validate().unwrap();
    assert_eq!(bundle, example());

    let case = &mut bundle.cases[0];
    let fixture = Fixture::new(case.fixture.recipe.clone(), 1, &[-0.0, 0.5], &[-0.0, -0.25]).unwrap();
    assert_eq!(fixture, case.fixture);
    assert!(fixture.reference.values().unwrap()[0].is_sign_negative());
    assert_eq!(case.trace[0].data.as_ref().unwrap().values().unwrap(), [0.0, 0.0]);
    assert_eq!(case.trace[1].data.as_ref().unwrap().values().unwrap(), [0.0, 0.5]);
    assert_eq!(case.result[0].data.as_ref().unwrap().values().unwrap(), [0.75]);

    // Regenerate each hexadecimal word from its decoded value with a second codec.
    for field in case.trace.iter_mut().chain(&mut case.result) {
        if let Some(a) = &mut field.data {
            a.words = a.values().unwrap().into_iter().map(|v| match a.dtype {
                Dtype::F32 => format!("{:08x}", (v as f32).to_bits()),
                Dtype::F64 => format!("{:016x}", v.to_bits()),
                Dtype::U32 => format!("{:08x}", v as u32),
                Dtype::I32 => format!("{:08x}", v as i32),
            }).collect();
            a.rehash().unwrap();
        }
    }
    let wire = serde_json::to_vec(&bundle).unwrap();
    let restored: Bundle = serde_json::from_slice(&wire).unwrap();
    restored.validate().unwrap();
    assert_eq!(restored, example());
}

#[test]
fn portable_invalid_submissions() {
    for (fault, diagnostic) in [
        ("transpose", "axes"),
        ("hash", "sha256"),
        ("duplicate", "duplicate case id"),
    ] {
        let error = go_encode(fault).validate().unwrap_err();
        assert!(error.contains(diagnostic), "{fault}: {error}");
    }
}

#[test]
fn empty_path_zero_and_missing_are_distinct() {
    let mut b = example();
    let path = b.cases[0].trace[3].data.as_mut().unwrap();
    path.shape[0] = 0;
    path.valid[0] = 0;
    path.words.clear();
    path.rehash().unwrap();
    b.validate().unwrap();
    b.cases[0].trace[3].data = None;
    assert!(b.validate().is_err());
    b.cases[0].trace[3].authority = Authority::Unavailable;
    assert!(b.validate().is_err());
    b.cases[0].trace[3].reason = Some("opaque extension".into());
    b.validate().unwrap();
    b.cases[0].trace[0].authority = Authority::Failed;
    assert!(b.validate().is_err());
}

#[test]
fn padding_and_malformed_layouts() {
    let mut b = example();
    let path = b.cases[0].trace[3].data.as_mut().unwrap();
    path.valid[0] = 1;
    assert!(path.validate().unwrap_err().contains("padding"));
    path.words[2..].fill("00000000".into());
    path.rehash().unwrap();
    path.validate().unwrap();
    assert!(path.is_valid_index(1));
    assert!(!path.is_valid_index(2));
    path.axes.swap(0, 1);
    assert!(b.validate().is_err());

    let a = &mut b.cases[0].fixture.estimate;
    a.valid[1] += 1;
    assert!(a.validate().is_err());
    a.valid[1] -= 1;
    a.shape = vec![2, usize::MAX];
    assert!(a.validate().is_err());
    a.shape.clear();
    assert!(a.validate().is_err());
}

#[test]
fn incompatible_wire_formats_require_explicit_migration() {
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use verifyzimtohrli::compare::{compare, Verdict};

    let original = include_bytes!("../fixtures/comparison/expected.json");
    let pin = include_str!("../fixtures/comparison/expected.sha256").trim();
    let policy = include_bytes!("../fixtures/comparison/policy.json");
    assert_eq!(compare(pin, original, policy, original, false).verdict, Verdict::Pass);

    let reject = |doc: Value, cause: &str| {
        let wire = serde_json::to_vec(&doc).unwrap();
        // Pin the incompatible reference itself so a stale digest cannot mask the error.
        let new_pin = format!("{:x}", Sha256::digest(&wire));
        for (report, verdict) in [
            (compare(pin, original, policy, &wire, false), Verdict::Fail),
            (compare(&new_pin, &wire, policy, original, false), Verdict::Blocked),
        ] {
            assert_eq!(report.verdict, verdict, "{report:?}");
            assert_eq!(report.compared_words, 0);
            assert!(report.detail.contains(cause), "{report:?}");
        }
    };

    let control: Value = serde_json::from_slice(original).unwrap();
    for version in [0, 2] {
        let mut doc = control.clone();
        doc["version"] = version.into();
        reject(doc, &format!("unsupported schema version {version}"));
    }
    let mut unversioned = control.clone();
    unversioned.as_object_mut().unwrap().remove("version").unwrap();
    reject(unversioned, "missing field `version`");
    for path in [
        "", "/cases/0", "/cases/0/fixture", "/cases/0/fixture/reference",
        "/cases/0/trace/0", "/cases/0/result/0",
    ] {
        let mut doc = control.clone();
        doc.pointer_mut(path).unwrap()["future_units"] = "dB".into();
        reject(doc, "unknown field `future_units`");
    }
}

#[test]
fn reject_duplicate_fields_and_bad_words() {
    let mut b = example();
    b.cases[0].result[0].name = "positive".into();
    assert!(b.validate().is_err());
    let a = b.cases[0].result[0].data.as_mut().unwrap();
    for bad in ["00000000", "7FF0000000000000", "z123456789abcdef"] {
        a.words[0] = bad.into();
        assert!(a.rehash().is_err());
    }
    a.words[0] = "7ff0000000000000".into();
    a.rehash().unwrap();
    assert!(a.validate().unwrap_err().contains("nonfinite"));
    a.dtype = Dtype::I32;
    a.words[0] = "ffffffff".into();
    a.rehash().unwrap();
    a.validate().unwrap();
    assert_eq!(a.values().unwrap(), [-1.0]);

    for v in [1.01, f32::NAN, f32::NEG_INFINITY] {
        assert!(Fixture::new("bad".into(), 1, &[v], &[0.0]).is_err());
    }
    assert!(Fixture::new("bad".into(), 0, &[], &[]).is_err());
}
