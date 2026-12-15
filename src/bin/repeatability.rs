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
    [high, y - (high - x)]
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
    for line in input.lines() {
        let line = line.ok()?;
        let (a, b) = line.split_once(' ')?;
        let (x, y) = (word(a)?, word(b)?);
        if x != y {
            first.get_or_insert(count);
            changed += 1;
            let delta = gap(x, y);
            let steps = rank(x).abs_diff(rank(y));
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
            "first_difference":first, "max_abs":largest, "max_abs_at":largest_at,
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
