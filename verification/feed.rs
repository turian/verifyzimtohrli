//! Send a child its input while draining its output. The same rules as `adapters/release/feed.rs`
//! in verify2fmodel.
use super::Result;
use std::io::{ErrorKind, Write};
use std::process::{Command, Output, Stdio};

/// Run a child on `input`. A child that fails early may close its input before we have sent
/// all of it. We then return its output, so that the caller reports how it ended.
pub fn feed(command: &mut Command, input: &[u8]) -> Result<Output> {
    let mut child = command.stdin(Stdio::piped()).spawn()?;
    let mut stdin = child.stdin.take().ok_or("missing child input")?;
    // A second thread writes, so a child can fill its output before it has read everything.
    let (written, output) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(input));
        let output = child.wait_with_output();
        (writer.join().expect("the input writer panicked"), output)
    });
    let output = output?;
    match written {
        Err(error) if error.kind() == ErrorKind::BrokenPipe && output.status.success() => {
            Err("the child succeeded before it read all of its input".into())
        }
        Err(error) if error.kind() != ErrorKind::BrokenPipe => Err(error.into()),
        _ => Ok(output),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// Run a shell command on more input than a pipe holds.
    fn shell(script: &str) -> Result<Output> {
        feed(Command::new("sh").args(["-c", script]).stdout(Stdio::piped()), &[b'x'; 1 << 20])
    }

    #[test]
    fn an_early_failure_keeps_its_exit_status() {
        assert_eq!(shell("exit 3").unwrap().status.code(), Some(3));
        let early = shell("exit 0").unwrap_err().to_string();
        assert_eq!(early, "the child succeeded before it read all of its input");
        assert_eq!(shell("cat").unwrap().stdout.len(), 1 << 20);
    }
}
