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
    assert_eq!(names(Library, Pyohrli), "gain scored twice");
    // 16-bit decoding changes a halved tone. Tones already on the 16-bit grid survive it.
    assert!(table[&(CompareGo, Pyohrli)].contains(&"gain.0".to_owned()));
    assert!(!table[&(CompareGo, Pyohrli)].contains(&"between.0".to_owned()));
    // The wheel differs even on those tones.
    assert!(table[&(Pyohrli, Wheel)].contains(&"between.0".to_owned()));
}

#[test]
fn planted_mistakes_are_rejected() {
    type Edit = (&'static str, fn(&mut Record));
    let edits: [Edit; 14] = [
        ("other pins", |r| r.pins_sha256 = "0".repeat(64)),
        ("missing channel", |r| drop(r.channels.pop())),
        ("binding one step off", |r| r.channels[3].pyohrli = "3919c001".into()),
        ("binding keeps state", |r| r.channels[3].pyohrli_repeated = r.channels[3].library_repeated.clone()),
        ("streaming one step off", |r| r.channels[2].chunked_analyzer = "3a297c01".into()),
        ("compare.cc last digit", |r| r.channels[2].compare_cc = "0.000646533".into()),
        ("Go without 16-bit decoding", |r| r.channels[3].compare_go = f32::from_bits(0x3919_c000).to_string()),
        ("Go folds by the mean", |r| r.folded[6].compare_go = (0.0006465315818786621f64 / 2.0).to_string()),
        ("compare.cc folds by the sum", |r| r.folded[5].compare_cc = "0.000207362".into()),
        ("channels not exchanged", |r| r.channels.swap(9, 10)),
        ("fresh second estimate", |r| r.shared_reference[1].compare_cc[1] = "0.000146627".into()),
        ("distance above one", |r| r.channels[1].wheel = "3f800001".into()),
        ("nonfinite distance", |r| r.channels[1].wheel = "7fc00000".into()),
        ("raw distance by default", |r| r.default_output.compare_cc = "0".into()),
    ];
    for (name, edit) in edits {
        let mut changed = record();
        edit(&mut changed);
        assert_ne!(changed, record(), "{name}: the edit changed nothing");
        assert!(check(&changed).is_err(), "{name} was accepted");
    }
}

#[test]
fn an_interface_without_a_distinguishing_fixture_is_rejected() {
    let mut same = record();
    for row in &mut same.channels {
        row.wheel = row.library.clone();
    }
    // Without the state left in the reused analyzer, streaming would look like the wheel.
    same.channels[0].chunked_analyzer_reused = same.channels[0].library.clone();
    assert!(check(&same).unwrap_err().contains("no fixture separates"));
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
