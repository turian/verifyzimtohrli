//! Build RECORD-valid single-fault controls from the exact published archive.
use super::{Result, WHEEL_PIN, sha256};
use std::io::{Cursor, Read, Write};
use std::process::{Command, Stdio};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

#[derive(Clone, Copy, Debug)]
pub enum Fault {
    RightOnTie,
    NarrowExp,
    NarrowSqrt,
    DirectWindow,
}

impl Fault {
    pub const ALL: [Self; 4] = [
        Self::RightOnTie,
        Self::NarrowExp,
        Self::NarrowSqrt,
        Self::DirectWindow,
    ];

    fn edit(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::RightOnTie => (
                "torchzimtohrli/_alignment.py",
                "down_only = (down < diagonal) & (down <= right)\n        right_only = (right < diagonal) & (right < down)",
                "down_only = (down < diagonal) & (down < right)\n        right_only = (right < diagonal) & (right <= down)",
            ),
            Self::NarrowExp => (
                "torchzimtohrli/_filterbank.py",
                "return value.double().exp().float()",
                "return value.exp()",
            ),
            Self::NarrowSqrt => (
                "torchzimtohrli/_nsim.py",
                "return values.double().sqrt().float()",
                "return values.sqrt()",
            ),
            Self::DirectWindow => (
                "torchzimtohrli/_nsim.py",
                "return torch.cat((head, tail - past), dim=dim)",
                "return _window_sum(values, width, dim, leading=False)",
            ),
        }
    }
}

fn record_digest(data: &[u8]) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut child = Command::new("base64")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .ok_or("missing base64 stdin")?
        .write_all(&Sha256::digest(data))?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err("base64 failed".into());
    }
    Ok(String::from_utf8(output.stdout)?
        .trim_end_matches(['=', '\r', '\n'])
        .replace('+', "-")
        .replace('/', "_"))
}

pub fn mutate(original: &[u8], fault: Fault) -> Result<Vec<u8>> {
    if sha256(original) != WHEEL_PIN {
        return Err("only the pinned original can seed a control".into());
    }
    let (target, old, new) = fault.edit();
    let mut input = ZipArchive::new(Cursor::new(original))?;
    let mut source = String::new();
    input.by_name(target)?.read_to_string(&mut source)?;
    if source.matches(old).count() != 1 {
        return Err(format!("expected one {fault:?} site in {target}").into());
    }
    let changed = source.replace(old, new);
    let digest = record_digest(changed.as_bytes())?;
    let record = "torchzimtohrli-0.9.4.dist-info/RECORD";
    let mut output = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for index in 0..input.len() {
        let mut member = input.by_index(index)?;
        let name = member.name()?.into_owned();
        output.start_file(&name, options)?;
        if name == target {
            output.write_all(changed.as_bytes())?;
        } else if name == record {
            let mut rows = String::new();
            member.read_to_string(&mut rows)?;
            for row in rows.lines() {
                if row.split_once(',').is_some_and(|(path, _)| path == target) {
                    writeln!(output, "{target},sha256={digest},{}", changed.len())?;
                } else {
                    writeln!(output, "{row}")?;
                }
            }
        } else {
            std::io::copy(&mut member, &mut output)?;
        }
    }
    Ok(output.finish()?.into_inner())
}
