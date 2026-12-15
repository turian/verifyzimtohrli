//! Rank absolute gaps between aligned finite binary32 operands. No tolerance.
#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::io::{self, BufRead};
use std::process::ExitCode;

fn word(text: &str) -> Option<u32> {
    if text.len() != 8 || !text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let bits = u32::from_str_radix(text, 16).ok()?;
    f32::from_bits(bits).is_finite().then_some(bits)
}

// FastTwoSum with the larger magnitude first. All binary32 operands, sums
// and nonzero residuals lie within the normal exponent range of binary64.
fn gap(left: u32, right: u32) -> [f64; 2] {
    let [mut x, mut y] = [left, right].map(|w| f64::from(f32::from_bits(w)));
    if x.abs() < y.abs() {
        std::mem::swap(&mut x, &mut y);
    }
    // Choose the signs so x + y is the nonnegative absolute difference.
    y = if x.is_sign_negative() { y } else { -y };
    x = x.abs();
    let high = x + y;
    // The residual describes rounding. Preserve signed zeros in the input words only.
    let residual = y - (high - x);
    [high, if residual == 0.0 { 0.0 } else { residual }]
}

fn rank(bits: u32) -> i64 {
    let magnitude = i64::from(bits & 0x7fff_ffff);
    if bits >> 31 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn measure(input: impl BufRead) -> Option<Value> {
    let (mut count, mut changed, mut first) = (0_usize, 0_usize, None);
    let (mut largest, mut largest_at) = ([0.0; 2], None);
    let (mut ulps, mut ulps_at) = (0, None);
    let mut rounded_at = None;
    for line in input.lines() {
        let line = line.ok()?;
        let (a, b) = line.split_once(' ')?;
        let (x, y) = (word(a)?, word(b)?);
        if x != y {
            first.get_or_insert((count, [x, y]));
            changed += 1;
            let delta = gap(x, y);
            let steps = rank(x).abs_diff(rank(y));
            // The high part alone gives the ordering used by the repeat receipts.
            if delta[0] > largest[0] {
                rounded_at = Some(count);
            }
            if delta > largest {
                (largest, largest_at) = (delta, Some(count));
            }
            if steps > ulps {
                (ulps, ulps_at) = (steps, Some(count));
            }
        }
        count += 1;
    }
    (count != 0).then(|| {
        json!({
            "schema":"binary32-gaps/1", "pairs":count, "changed":changed,
            "first_difference":first.map(|(row, _)| row),
            "first_words":first.map(|(_, words)| words.map(|w| format!("{w:08x}"))),
            "max_abs":largest, "max_abs_at":largest_at, "rounded_max_abs_at":rounded_at,
            "max_ulp":ulps, "max_ulp_at":ulps_at,
        })
    })
}

fn main() -> ExitCode {
    if std::env::args_os().len() == 1
        && let Some(summary) = measure(io::stdin().lock())
    {
        println!("{summary}");
        return ExitCode::SUCCESS;
    }
    eprintln!("BLOCKED expected two finite lowercase binary32 words per input line");
    ExitCode::from(2)
}

#[test]
fn check_exact_dyadic_gaps() {
    // Check |a-b| - high - low = 0 independently. Count signed bits over
    // the common denominator 2^149, then carry by integer division. Every
    // nonzero term is normal in binary64, with top bit at most 2^128.
    fn check(a: u32, b: u32) {
        let [x, y] = [a, b].map(|w| f64::from(f32::from_bits(w)));
        let [high, low] = gap(a, b);
        assert_eq!(high, (x - y).abs(), "{a:08x} {b:08x}");
        let mut numerator = [0_i16; 279];
        for term in [x.max(y), -x.min(y), -high, -low] {
            if term == 0.0 {
                continue;
            }
            let bits = term.abs().to_bits();
            let top = ((bits >> 52) + 149 - 1023) as usize;
            for offset in 0..=52 {
                if offset == 0 || bits & (1 << (52 - offset)) != 0 {
                    numerator[top - offset] += if term < 0.0 { -1 } else { 1 };
                }
            }
        }
        for i in 0..278 {
            let coefficient = numerator[i];
            assert_eq!(coefficient % 2, 0, "{a:08x} {b:08x} bit {i}");
            numerator[i + 1] += coefficient / 2;
        }
        assert_eq!(numerator[278], 0);
    }

    let edges = [0, 1, 0x007f_ffff, 0x0080_0000, 0x3f80_0000, 0x7f7f_ffff]
        .into_iter()
        .flat_map(|w| [w, w | 0x8000_0000])
        .collect::<Vec<_>>();
    for &a in &edges {
        for &b in &edges {
            check(a, b);
        }
    }
    check(0x3c6e_37c0, 0x3c6e_3800);
    check(0x3b9d_ca00, 0x3b9d_c980);
    check(0xbc73_5cb3, 0xbc73_5cb4);
    let mut state = 0x2a80_739b_u32;
    let mut finite = || loop {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        if f32::from_bits(state).is_finite() {
            break state;
        }
    };
    for _ in 0..4096 {
        check(finite(), finite());
    }
}
