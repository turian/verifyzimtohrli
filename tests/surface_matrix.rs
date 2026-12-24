//! The recorded scores of six upstream interfaces, and the mistakes that the check must catch.
//! `make surface-matrix` measures the record again.

use verifyzimtohrli::surfaces::{
    Record, SURFACES, Surface, check, go_word, pcm16, separations, six_digits,
};

fn record() -> Record {
    serde_json::from_str(include_str!("../verification/surface-matrix.json")).unwrap()
}

#[test]
fn the_record_meets_every_independent_prediction() {
    check(&record()).unwrap();
}

#[test]
fn every_two_interfaces_have_a_distinguishing_fixture() {
    let table = separations(&record()).unwrap();
    assert_eq!(table.len(), SURFACES.len() * (SURFACES.len() - 1) / 2);
    let names = |x, y| table[&(x, y)].join(", ");
    use Surface::*;
    // One call per pair cannot tell these apart. Each needs state kept between calls.
    assert_eq!(names(Library, ChunkedAnalyzer), "center through one analyzer");
    assert_eq!(names(Library, CompareCc), "gain after louder, louder after gain");
    assert_eq!(
        names(Library, Pyohrli),
        "gain scored twice, gain after louder on one reference, louder after gain on one reference"
    );
    // 16-bit decoding changes a halved tone. Tones already on the 16-bit grid survive it.
    assert!(table[&(CompareGo, Pyohrli)].contains(&"gain.0".to_owned()));
    assert!(!table[&(CompareGo, Pyohrli)].contains(&"between.0".to_owned()));
    // The wheel differs even on those tones.
    assert!(table[&(Pyohrli, Wheel)].contains(&"between.0".to_owned()));
}

#[test]
fn planted_mistakes_are_rejected() {
    type Edit = (&'static str, fn(&mut Record), &'static str);
    let edits: [Edit; 20] = [
        ("other pins", |r| r.pins_sha256 = "0".repeat(64), "the record is for other pins"),
        ("missing channel", |r| drop(r.channels.pop()), "channel count"),
        ("relabelled channel", |r| r.channels[9].channel = 1, "expected permuted.0"),
        ("binding one step off", |r| r.channels[3].pyohrli = "3919c001".into(), "gain.0: the binding differs from the library"),
        (
            "binding keeps state",
            |r| r.channels[3].pyohrli_repeated = r.channels[3].library_repeated.clone(),
            "gain.0: the binding kept state",
        ),
        ("streaming one step off", |r| r.channels[2].chunked_analyzer = "3a297c01".into(), "noise.0: streaming differs from batch"),
        ("compare.cc last digit", |r| r.channels[2].compare_cc = "0.000646533".into(), "noise.0: compare.cc differs from the library"),
        (
            "Go without 16-bit decoding",
            |r| r.channels[3].compare_go = f64::from(f32::from_bits(0x3919_c000)).to_string(),
            "gain.0: compare.go differs from 16-bit input",
        ),
        ("Go prints a short decimal", |r| r.channels[3].compare_go = "0.0001".into(), "gain.0: 0.0001 is not a binary32 value"),
        (
            // Both fields move together, so only the 16-bit grid gives this away.
            "Go changes a 16-bit clip",
            |r| {
                r.channels[1].library_pcm16 = "3848c001".into();
                r.channels[1].compare_go = f64::from(f32::from_bits(0x3848_c001)).to_string();
            },
            "between.0: a 16-bit clip changed",
        ),
        ("identical clips score above zero", |r| r.channels[0].wheel = "33800000".into(), "center.0: identical clips differ"),
        ("Go folds by the mean", |r| r.folded[6].compare_go = (0.0006465315818786621f64 / 2.0).to_string(), "asymmetric: compare.go fold"),
        ("compare.cc folds by the sum", |r| r.folded[5].compare_cc = "0.000207362".into(), "dual: compare.cc fold"),
        (
            "channels not exchanged",
            // The labels stay. Only one exchanged distance moves.
            |r| r.channels[9].wheel = "3a28c801".into(),
            "permuted channels did not exchange their distances",
        ),
        ("dual differs from gain", |r| r.channels[6].wheel = "38c88001".into(), "dual differs from gain"),
        (
            "fresh second estimate",
            |r| r.shared_reference[1].compare_cc[1] = "0.000146627".into(),
            "[\"louder\", \"gain\"]: compare.cc and the library disagree",
        ),
        (
            // The command and the library agree, but not with a fresh call.
            "first shared estimate already rescaled",
            |r| {
                r.shared_reference[0].library[0] = "3920f000".into();
                r.shared_reference[0].compare_cc[0] = "0.000153482".into();
            },
            "[\"gain\", \"louder\"]: first estimate",
        ),
        ("distance above one", |r| r.channels[1].wheel = "3f800001".into(), "\"3f800001\" is not a distance"),
        ("nonfinite distance", |r| r.channels[1].wheel = "7fc00000".into(), "\"7fc00000\" is not a distance"),
        (
            "raw distance by default",
            |r| r.default_output.compare_cc = "0".into(),
            "the commands do not print one opinion score by default",
        ),
    ];
    for (name, edit, expected) in edits {
        let mut changed = record();
        edit(&mut changed);
        assert_ne!(changed, record(), "{name}: the edit changed nothing");
        let error = check(&changed).expect_err(name);
        assert!(error.starts_with(expected), "{name}: rejected for another reason: {error}");
    }
}

#[test]
fn an_interface_without_a_distinguishing_fixture_is_rejected() {
    // Every score agrees with the library, as if the wheel held Google's pinned code.
    let mut wheel = record();
    for row in &mut wheel.channels {
        row.wheel = row.library.clone();
    }
    assert_eq!(check(&wheel).unwrap_err(), "no fixture separates (Library, Wheel)");

    // Only a reused analyzer tells streaming from the library, so a clean second clip hides it.
    let mut streaming = record();
    streaming.channels[0].chunked_analyzer_reused = streaming.channels[0].library.clone();
    assert_eq!(check(&streaming).unwrap_err(), "no fixture separates (Library, ChunkedAnalyzer)");
}

#[test]
fn six_digits_match_c() {
    for (x, text) in [
        (0.0, "0"),
        (1.0, "1"),
        (0.5, "0.5"),
        (1e-4, "0.0001"),
        (1e-5, "1e-05"),
        (0.000_146_627, "0.000146627"),
        (123_456.0, "123456"),
        (1_234_567.0, "1.23457e+06"),
        (999_999.5, "1e+06"),
    ] {
        assert_eq!(six_digits(x), text);
    }
}

#[test]
fn sixteen_bit_rounding_breaks_ties_to_even_and_clips() {
    let step = 1.0 / 32768.0;
    let samples = [0.5 * step, 1.5 * step, -0.5 * step, 0.4 * step, 1.0, -1.0];
    assert_eq!(pcm16(&samples), [0.0, 2.0 * step, 0.0, 0.0, 1.0 - step, -1.0]);
    assert_eq!(go_word("0.5").unwrap(), "3f000000");
    assert!(go_word("0.1").is_err());
}
