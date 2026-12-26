//! Print without a panic when the output stops accepting writes, for example on a closed
//! pipe or a full disk. `println!` would panic there and lose the rest of a long run.

use std::fmt::Arguments;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// The run finished and wrote its files, but some of its output was lost. This is no PASS.
pub const OUTPUT_LOST: u8 = 4;

static LOST: AtomicBool = AtomicBool::new(false);

fn write(mut out: impl Write, line: Arguments) {
    if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
        LOST.store(true, Ordering::Relaxed);
    }
}

/// Print one line on standard output.
pub fn say(line: Arguments) {
    write(io::stdout().lock(), line);
}

/// Print one line on standard error.
pub fn note(line: Arguments) {
    write(io::stderr().lock(), line);
}

/// Keep a failing exit code. Replace a passing one if we lost any output.
pub fn exit_code(code: u8) -> u8 {
    if code != 0 || !LOST.load(Ordering::Relaxed) {
        return code;
    }
    note(format_args!("The run finished and wrote its files, but some of its output was lost"));
    OUTPUT_LOST
}
