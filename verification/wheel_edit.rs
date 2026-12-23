//! Edit one source file in a pinned wheel and keep its RECORD valid.
use super::{Result, sha256};
use std::io::{Cursor, Read, Write};
use std::process::{Command, Stdio};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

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

/// Replace one source site and refresh its RECORD row. Every other member is copied.
pub fn rewrite(
    original: &[u8],
    pin: &str,
    version: &str,
    (target, old, new): (&str, &str, &str),
) -> Result<Vec<u8>> {
    if sha256(original) != pin {
        return Err("only the pinned original can seed a control".into());
    }
    let mut input = ZipArchive::new(Cursor::new(original))?;
    let mut source = String::new();
    input.by_name(target)?.read_to_string(&mut source)?;
    if source.matches(old).count() != 1 {
        return Err(format!("expected one site to edit in {target}").into());
    }
    let changed = source.replace(old, new);
    let digest = record_digest(changed.as_bytes())?;
    let record = format!("torchzimtohrli-{version}.dist-info/RECORD");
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
