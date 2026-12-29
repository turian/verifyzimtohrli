use sha2::{Digest, Sha256};
use std::process::Command;
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::schema::{Authority, Bundle, Dtype, Fixture};

fn example() -> Bundle {
    serde_json::from_str(include_str!("../schemas/example.json")).unwrap()
}

fn encode(args: &[&str]) -> Vec<u8> {
    let output = Command::new(env!("CARGO_BIN_EXE_wire_example"))
        .args(args)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    output.stdout
}

#[test]
fn independent_wire_round_trip() {
    let bytes = encode(&[]);
    assert_eq!(bytes.as_slice(), include_bytes!("../schemas/example.json"));
    let mut bundle: Bundle = serde_json::from_slice(&bytes).unwrap();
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
    // Hashes of the original independent producer's output, including the final LF.
    for (fault, diagnostic, pin) in [
        ("transpose", "axes", "de47df72d00afeaa1914ea58e76e57bf3361c3577fab3aad5ea28e845b3a9c6e"),
        ("hash", "sha256", "14d54886d3a21aa62d36267cda7bd05c827fef94d16c5490d3af6df676a500fe"),
        ("duplicate", "duplicate case id", "33197092338ddf2ee06f7071567dff408d5900e64092efaacb2f8db70458156b"),
    ] {
        let wire = encode(&["-fault", fault]);
        assert_eq!(to_hex(Sha256::digest(&wire)), pin, "{fault}");
        let bundle: Bundle = serde_json::from_slice(&wire).unwrap();
        let error = bundle.validate().unwrap_err();
        assert!(error.contains(diagnostic), "{fault}: {error}");
    }
}

#[test]
fn waveform_validation_distinguishes_one_silent_sample_from_none() {
    let mut fixture = Fixture::new("silence".into(), 1, &[0.0], &[0.0]).unwrap();
    fixture.validate().unwrap();

    // Keep both shapes and hashes valid so only the waveform rule can reject them.
    for wave in [&mut fixture.reference, &mut fixture.estimate] {
        wave.shape[1] = 0;
        wave.valid[1] = 0;
        wave.words.clear();
        wave.rehash().unwrap();
        wave.validate().unwrap();
    }
    assert!(fixture.validate().unwrap_err().contains("expected f32 waveform"));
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
fn a_name_that_shows_nothing_is_missing_for_the_reader_and_the_schema() {
    use serde_json::{Value, json};
    // The reader's `is_blank` lists the same characters. JavaScript's `\s` holds U+FEFF but not
    // U+0085, and Rust's white space the other way round, so the pattern names both.
    let schema: Value = serde_json::from_str(include_str!("../schemas/bundle-v1.schema.json")).unwrap();
    assert_eq!(schema["$defs"]["text"]["pattern"], r"[^\s\u0085\uFEFF]");

    let mut original = serde_json::to_value(example()).unwrap();
    let missing = &mut original["cases"][0]["trace"][3];
    missing["authority"] = json!("unavailable");
    missing["data"] = Value::Null;
    missing["reason"] = json!("not observed");
    let valid = |doc: &Value| serde_json::from_value::<Bundle>(doc.clone()).unwrap().validate().is_ok();
    assert!(valid(&original));
    for path in [
        "/profile",
        "/source_revision",
        "/policy_id",
        "/execution",
        "/cases/0/id",
        "/cases/0/fixture/recipe",
        "/cases/0/trace/0/name",
        "/cases/0/trace/0/data/axes/0",
        "/cases/0/trace/3/reason",
    ] {
        for blank in ["", " ", "\u{85}", "\u{feff}", " \u{feff}\t"] {
            let mut doc = original.clone();
            *doc.pointer_mut(path).unwrap() = json!(blank);
            assert!(!valid(&doc), "{path}: {blank:?}");
        }
        let mut doc = original.clone();
        *doc.pointer_mut(path).unwrap() = json!("\u{feff}x");
        assert!(valid(&doc), "{path}");
    }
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
fn a_rank_mismatch_is_rejected_before_coordinates_are_paired() {
    let original = example().cases[0].fixture.reference.clone();
    original.validate().unwrap();
    // The comparison pairs axis names with coordinates, so no list may be short or long.
    let changes: [fn(&mut verifyzimtohrli::schema::Array); 6] = [
        |a| drop(a.axes.pop()),
        |a| a.axes.push("extra".into()),
        |a| drop(a.origin.pop()),
        |a| a.origin.push(0),
        |a| drop(a.valid.pop()),
        |a| a.valid.push(1),
    ];
    for change in changes {
        let mut array = original.clone();
        change(&mut array);
        assert!(array.validate().unwrap_err().starts_with("rank differs"));
    }
}

#[test]
fn incompatible_wire_formats_require_explicit_migration() {
    use serde_json::Value;
    use verifyzimtohrli::compare::{compare, Verdict};

    let original = include_bytes!("../fixtures/comparison/expected.json");
    let pin = include_str!("../fixtures/comparison/expected.sha256").trim();
    let policy = include_bytes!("../fixtures/comparison/policy.json");
    assert_eq!(compare(pin, original, policy, original, false).verdict, Verdict::Pass);

    let reject = |doc: Value, cause: &str| {
        let wire = serde_json::to_vec(&doc).unwrap();
        // Pin the incompatible reference itself so a stale digest cannot mask the error.
        let new_pin = to_hex(Sha256::digest(&wire));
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
