//! How an archive must end, and how we read a source archive. The checks of published
//! archives and of new candidates share these rules.

use flate2::bufread::GzDecoder;
use std::io::{Cursor, Read};

pub const UNREADABLE: &str = "unreadable archive or inventory";
pub type Result<T> = std::result::Result<T, &'static str>;
/// Receives a member's name, whether it is a directory, its size and its contents.
pub type Member<'a> = dyn FnMut(&str, bool, u64, &mut dyn Read) -> Result<()> + 'a;

pub fn read_bounded(
    reader: impl Read,
    max_bytes: u64,
    overflow_err: &'static str,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut limited = reader.take(max_bytes.saturating_add(1));
    limited.read_to_end(&mut out).map_err(|_| UNREADABLE)?;
    if (out.len() as u64) > max_bytes {
        return Err(overflow_err);
    }
    Ok(out)
}

pub fn u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes
            .get(offset..offset.checked_add(2)?)?
            .try_into()
            .ok()?,
    ))
}

pub fn u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes
            .get(offset..offset.checked_add(4)?)?
            .try_into()
            .ok()?,
    ))
}

pub fn u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes
            .get(offset..offset.checked_add(8)?)?
            .try_into()
            .ok()?,
    ))
}

pub fn check_end_records(
    tail: &[u8],
    cd_end: u64,
    dir_start: u64,
    cd_size: u64,
    entry_count: u64,
) -> bool {
    if tail.starts_with(b"PK\x05\x06") && tail.len() == 22 {
        u16_le(tail, 4) == Some(0)
            && u16_le(tail, 6) == Some(0)
            && u16_le(tail, 8).filter(|&n| n != u16::MAX).map(u64::from) == Some(entry_count)
            && u16_le(tail, 10).filter(|&n| n != u16::MAX).map(u64::from) == Some(entry_count)
            && u32_le(tail, 12).filter(|&n| n != u32::MAX).map(u64::from) == Some(cd_size)
            && u32_le(tail, 16).filter(|&n| n != u32::MAX).map(u64::from) == Some(dir_start)
            && u16_le(tail, 20) == Some(0)
    } else if tail.starts_with(b"PK\x06\x06") && tail.len() == 98 {
        let eocd64_ok = u64_le(tail, 4) == Some(44)
            && u32_le(tail, 16) == Some(0)
            && u32_le(tail, 20) == Some(0)
            && u64_le(tail, 24) == Some(entry_count)
            && u64_le(tail, 32) == Some(entry_count)
            && u64_le(tail, 40) == Some(cd_size)
            && u64_le(tail, 48) == Some(dir_start);
        let locator_ok = tail.get(56..60) == Some(b"PK\x06\x07".as_slice())
            && u32_le(tail, 60) == Some(0)
            && u64_le(tail, 64) == Some(cd_end)
            && u32_le(tail, 72) == Some(1);
        let eocd32_ok = tail.get(76..80) == Some(b"PK\x05\x06".as_slice())
            && u16_le(tail, 80) == Some(0)
            && u16_le(tail, 82) == Some(0)
            && u16_le(tail, 84).is_some_and(|n| n == u16::MAX || u64::from(n) == entry_count)
            && u16_le(tail, 86).is_some_and(|n| n == u16::MAX || u64::from(n) == entry_count)
            && u32_le(tail, 88).is_some_and(|n| n == u32::MAX || u64::from(n) == cd_size)
            && u32_le(tail, 92).is_some_and(|n| n == u32::MAX || u64::from(n) == dir_start)
            && u16_le(tail, 96) == Some(0);
        eocd64_ok && locator_ok && eocd32_ok
    } else {
        false
    }
}

// Our wheel profile accepts only fixed, comment-free ZIP32 and ZIP64
// endings. Check the count before ZipArchive allocates its entry table,
// and walk the encoded records without allocating or trusting that count.
pub fn check_directory_count(raw: &[u8], limit: usize) -> Result<()> {
    let invalid = "invalid ZIP archive";
    let over = "archive exceeds member count limit";
    let zip64 = raw.len() >= 98
        && raw[raw.len() - 98..].starts_with(b"PK\x06\x06")
        && raw[raw.len() - 42..].starts_with(b"PK\x06\x07");
    let end = raw.len().checked_sub(if zip64 { 98 } else { 22 }).ok_or(UNREADABLE)?;
    let tail = &raw[end..];
    let (declared, size) = if zip64 {
        (u64_le(tail, 32).ok_or(invalid)?, u64_le(tail, 40).ok_or(invalid)?)
    } else {
        (
            u64::from(u16_le(tail, 10).ok_or(invalid)?),
            u64::from(u32_le(tail, 12).ok_or(invalid)?),
        )
    };
    // Only classify a count as oversized after validating the footer.
    // Trailing junk must not be interpreted as an entry-count field.
    let start = end.checked_sub(usize::try_from(size).map_err(|_| invalid)?).ok_or(invalid)?;
    if !check_end_records(tail, end as u64, start as u64, size, declared) {
        return Err(invalid);
    }
    if declared > limit as u64 {
        return Err(over);
    }
    let mut directory = &raw[start..end];
    let mut count = 0;
    while !directory.is_empty() {
        if count == limit {
            return Err(over);
        }
        if !directory.starts_with(b"PK\x01\x02") {
            return Err(invalid);
        }
        // Fixed central header followed by name, extra fields and comment.
        let len = 46
            + usize::from(u16_le(directory, 28).ok_or(invalid)?)
            + usize::from(u16_le(directory, 30).ok_or(invalid)?)
            + usize::from(u16_le(directory, 32).ok_or(invalid)?);
        directory = directory.get(len..).ok_or(invalid)?;
        count += 1;
    }
    if count as u64 != declared {
        return Err(invalid);
    }
    Ok(())
}

/// Read one gzip member that holds one tar archive with only zeros after each file and after
/// the end. The caller checks the gzip header and the member names.
pub fn read_sdist(raw: &[u8], max_expanded_bytes: u64, member: &mut Member) -> Result<()> {
    let mut decoder = GzDecoder::new(Cursor::new(raw));
    let tar_bytes = read_bounded(
        &mut decoder,
        max_expanded_bytes,
        "archive exceeds expanded size limit",
    )?;
    if decoder.into_inner().position() != raw.len() as u64 {
        return Err("trailing tar data");
    }
    let mut archive = tar::Archive::new(tar_bytes.as_slice());
    let mut end = 0u64;
    for entry in archive.entries().map_err(|_| UNREADABLE)? {
        let mut entry = entry.map_err(|_| UNREADABLE)?;
        let kind = entry.header().entry_type();
        if !kind.is_dir() && !kind.is_file() {
            return Err("invalid tar member");
        }
        let header_bytes = entry.header().as_bytes();
        if header_bytes[157..257].iter().any(|&b| b != 0)
            || header_bytes[500..512].iter().any(|&b| b != 0)
        {
            return Err("invalid tar member");
        }
        let data_start = entry.raw_file_position();
        let size = entry.size();
        let data_end = data_start.checked_add(size).ok_or(UNREADABLE)?;
        let next = data_start
            .checked_add(size.checked_next_multiple_of(512).ok_or(UNREADABLE)?)
            .ok_or(UNREADABLE)?;
        let pad_start = usize::try_from(data_end).map_err(|_| UNREADABLE)?;
        let pad_end = usize::try_from(next).map_err(|_| UNREADABLE)?;
        let padding = tar_bytes.get(pad_start..pad_end).ok_or(UNREADABLE)?;
        if padding.iter().any(|&b| b != 0) {
            return Err("trailing tar data");
        }
        let path = entry.path_bytes().into_owned();
        let name = std::str::from_utf8(&path).map_err(|_| UNREADABLE)?;
        member(name, kind.is_dir(), size, &mut entry)?;
        end = next;
    }
    let tail = tar_bytes
        .get(usize::try_from(end).map_err(|_| UNREADABLE)?..)
        .ok_or(UNREADABLE)?;
    if tail.iter().any(|&b| b != 0) {
        return Err("trailing tar data");
    }
    Ok(())
}
