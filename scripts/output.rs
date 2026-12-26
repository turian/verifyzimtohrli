//! Print without a panic when the output stops accepting writes, for example on a closed
//! pipe or a full disk. `println!` would panic there and lose the rest of a long run.

use std::fmt::Arguments;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// The run finished and wrote its files, but some of its output was lost. This is no PASS.
pub const OUTPUT_LOST: u8 = 4;

static LOST: AtomicBool = AtomicBool::new(false);

/// The unit test that closes the output sets this for its child process. Every other unit
/// test prints through the harness, which captures the text: the release gate requires
/// exactly one `release-verify: PASS` line in the log of a run, and a run includes the tests.
#[cfg(test)]
pub const TEST_LOST_RUN: &str = "VERIFYZIMTOHRLI_TEST_LOST_RUN";
#[cfg(test)]
fn captured() -> bool {
    std::env::var_os(TEST_LOST_RUN).is_none()
}

fn write(mut out: impl Write, line: Arguments) {
    if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
        LOST.store(true, Ordering::Relaxed);
    }
}

/// Print one line on standard output.
pub fn say(line: Arguments) {
    #[cfg(test)]
    if captured() {
        return println!("{line}");
    }
    write(io::stdout().lock(), line);
}

/// Print one line on standard error.
pub fn note(line: Arguments) {
    #[cfg(test)]
    if captured() {
        return eprintln!("{line}");
    }
    write(io::stderr().lock(), line);
}

/// Keep a failing exit code. Replace a passing one if we lost any output.
pub fn exit_code(code: u8) -> u8 {
    if code != 0 || !LOST.load(Ordering::Relaxed) {
        return code;
    }
    note(format_args!(
        "The run finished and wrote its files, but some of its output was lost"
    ));
    OUTPUT_LOST
}
