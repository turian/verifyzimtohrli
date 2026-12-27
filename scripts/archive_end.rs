//! How we read source archives and wheels. The checks of published archives and of new
//! candidates share these rules. We read names, lengths and headers the way tar and zip tools
//! do, and accept only the header fields that common build tools write.

use flate2::bufread::{DeflateDecoder, GzDecoder};
use std::collections::{HashMap, HashSet};
use std::io::{self, Cursor, Read};
use zip::{HasZipMetadata, ZipArchive};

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
        // ZIP64 needs version 4.5.
        let eocd64_ok = u64_le(tail, 4) == Some(44)
            && u16_le(tail, 14) == Some(45)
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

pub fn check_extra_fields(mut extra: &[u8], central: bool) -> Result<Option<&[u8]>> {
    let mut zip64 = None;
    let mut seen_ut = false;
    let mut seen_ux = false;
    while !extra.is_empty() {
        let id = u16_le(extra, 0).ok_or("invalid ZIP member")?;
        let len = usize::from(u16_le(extra, 2).ok_or("invalid ZIP member")?);
        let next = 4usize.checked_add(len).ok_or("invalid ZIP member")?;
        if next > extra.len() {
            return Err("invalid ZIP member");
        }
        let body = &extra[4..next];
        match id {
            0x0001 => {
                if zip64.is_some() {
                    return Err("invalid ZIP member");
                }
                zip64 = Some(body);
            }
            0x5455 => {
                if seen_ut || body.is_empty() {
                    return Err("invalid ZIP member");
                }
                seen_ut = true;
                let flags = body[0];
                if (flags & !0x07) != 0 {
                    return Err("invalid ZIP member");
                }
                let timestamps = if central {
                    usize::from((flags & 0x01) != 0)
                } else {
                    usize::try_from((flags & 0x07).count_ones())
                        .map_err(|_| "invalid ZIP member")?
                };
                if body.len() != 1 + 4 * timestamps {
                    return Err("invalid ZIP member");
                }
            }
            0x7875 => {
                if seen_ux {
                    return Err("invalid ZIP member");
                }
                seen_ux = true;
                if !(central && body.is_empty()) {
                    if body.len() < 3 || body[0] != 1 {
                        return Err("invalid ZIP member");
                    }
                    let uid_len = usize::from(body[1]);
                    let gid_pos = 2usize.checked_add(uid_len).ok_or("invalid ZIP member")?;
                    let gid_len = usize::from(*body.get(gid_pos).ok_or("invalid ZIP member")?);
                    if !(1..=8).contains(&uid_len)
                        || !(1..=8).contains(&gid_len)
                        || body.len() != 3 + uid_len + gid_len
                    {
                        return Err("invalid ZIP member");
                    }
                }
            }
            _ => return Err("invalid ZIP member"),
        }
        extra = &extra[next..];
    }
    Ok(zip64)
}

pub fn central_header_values(
    uncomp32: u32,
    comp32: u32,
    offset32: u32,
    disk16: u16,
    zip64: Option<&[u8]>,
) -> Result<(u64, u64, u64, u32)> {
    let need_uncomp = uncomp32 == u32::MAX;
    let need_comp = comp32 == u32::MAX;
    let need_offset = offset32 == u32::MAX;
    let need_disk = disk16 == u16::MAX;
    let expected = usize::from(need_uncomp) * 8
        + usize::from(need_comp) * 8
        + usize::from(need_offset) * 8
        + usize::from(need_disk) * 4;
    if expected == 0 {
        if zip64.is_some() {
            return Err("invalid ZIP member");
        }
        return Ok((
            u64::from(uncomp32),
            u64::from(comp32),
            u64::from(offset32),
            u32::from(disk16),
        ));
    }
    let data = zip64.ok_or("invalid ZIP member")?;
    if data.len() != expected {
        return Err("invalid ZIP member");
    }
    let mut offset = 0usize;
    let uncomp = if need_uncomp {
        let value = u64_le(data, offset).ok_or("invalid ZIP member")?;
        offset += 8;
        value
    } else {
        u64::from(uncomp32)
    };
    let comp = if need_comp {
        let value = u64_le(data, offset).ok_or("invalid ZIP member")?;
        offset += 8;
        value
    } else {
        u64::from(comp32)
    };
    let rel_offset = if need_offset {
        let value = u64_le(data, offset).ok_or("invalid ZIP member")?;
        offset += 8;
        value
    } else {
        u64::from(offset32)
    };
    let disk = if need_disk {
        let value = u32_le(data, offset).ok_or("invalid ZIP member")?;
        offset += 4;
        value
    } else {
        u32::from(disk16)
    };
    if offset != data.len() {
        return Err("invalid ZIP member");
    }
    Ok((uncomp, comp, rel_offset, disk))
}

pub fn local_header_sizes(uncomp32: u32, comp32: u32, zip64: Option<&[u8]>) -> Result<(u64, u64)> {
    if uncomp32 != u32::MAX && comp32 != u32::MAX {
        if zip64.is_some() {
            return Err("invalid ZIP member");
        }
        return Ok((u64::from(uncomp32), u64::from(comp32)));
    }
    if uncomp32 != u32::MAX || comp32 != u32::MAX {
        return Err("invalid ZIP member");
    }
    let data = zip64.ok_or("invalid ZIP member")?;
    if data.len() != 16 {
        return Err("invalid ZIP member");
    }
    let uncomp = u64_le(data, 0).ok_or("invalid ZIP member")?;
    let comp = u64_le(data, 8).ok_or("invalid ZIP member")?;
    Ok((uncomp, comp))
}

/// Whether `raw` is exactly one Deflate stream that expands to `size` bytes.
pub fn deflate_fills(raw: &[u8], size: u64) -> bool {
    let mut stream = DeflateDecoder::new(raw);
    io::copy(&mut stream.by_ref().take(size.saturating_add(1)), &mut io::sink())
        .is_ok_and(|written| written == size)
        && stream.total_in() == raw.len() as u64
}

pub struct WheelRules {
    pub max_members: usize,
    pub max_member_bytes: u64,
    pub max_expanded_bytes: u64,
    /// Accept what a tool writes when it cannot return to a member's header: a descriptor
    /// after the data, or 64-bit sizes that only the local header holds.
    pub streamed: bool,
}

/// The open wheel, and each member's index, name and whether it is a directory.
pub type Wheel<'a> = (ZipArchive<Cursor<&'a [u8]>>, Vec<(usize, String, bool)>);

/// The length of the descriptor that starts `rest` and repeats the directory's values.
fn descriptor_len(rest: &[u8], crc: u32, comp: u64, uncomp: u64) -> Option<u64> {
    let crc = crc.to_le_bytes();
    let wide = [comp.to_le_bytes(), uncomp.to_le_bytes()].concat();
    let narrow = [wide[..4].to_vec(), wide[8..12].to_vec()].concat();
    let small = comp.max(uncomp) <= u32::MAX.into();
    // Try the longer form first, because the shorter one can be its start.
    [(b"PK\x07\x08".as_slice(), &wide), (b"PK\x07\x08", &narrow), (b"", &wide), (b"", &narrow)]
        .into_iter()
        .filter(|(_, sizes)| sizes.len() == 16 || small)
        .map(|(signature, sizes)| [signature, &crc, sizes].concat())
        .find(|descriptor| rest.starts_with(descriptor))
        .map(|descriptor| descriptor.len() as u64)
}

/// Require a wheel whose members fill the file up to its directory, with the same names,
/// sizes and checksums before each member as in the directory.
pub fn wheel_members<'a>(raw: &'a [u8], rules: &WheelRules) -> Result<Wheel<'a>> {
    check_directory_count(raw, rules.max_members)?;
    let mut archive = ZipArchive::new(Cursor::new(raw)).map_err(|_| UNREADABLE)?;
    if archive.len() > rules.max_members {
        return Err("archive exceeds member count limit");
    }
    if archive.has_duplicate_names() {
        return Err("duplicate member");
    }
    // `check_directory_count` already rejects both: it requires a comment-free
    // ending whose directory offset is where the directory sits. No input
    // distinguishes `||` from `&&` here. We keep this as a second check.
    if archive.offset() != 0 || !archive.comment().is_empty() {
        return Err("invalid ZIP archive");
    }
    let dir_start = archive.central_directory_start();
    let entry_count = archive.len() as u64;
    let mut next = dir_start;
    let mut spans = Vec::with_capacity(archive.len());
    let mut members = Vec::with_capacity(archive.len());
    let mut seen = HashSet::new();
    let mut declared_expanded = 0u64;
    for index in 0..archive.len() {
        let cd_start = next;
        let cd_pos = usize::try_from(cd_start).map_err(|_| UNREADABLE)?;
        let cd = raw.get(cd_pos..).ok_or(UNREADABLE)?;
        if !cd.starts_with(b"PK\x01\x02") {
            return Err("invalid ZIP archive");
        }
        let needed = u16_le(cd, 6).ok_or(UNREADABLE)?;
        let cd_flags = u16_le(cd, 8).ok_or(UNREADABLE)?;
        let cd_method = u16_le(cd, 10).ok_or(UNREADABLE)?;
        let cd_crc = u32_le(cd, 16).ok_or(UNREADABLE)?;
        let cd_comp32 = u32_le(cd, 20).ok_or(UNREADABLE)?;
        let cd_uncomp32 = u32_le(cd, 24).ok_or(UNREADABLE)?;
        let cd_name_len = usize::from(u16_le(cd, 28).ok_or(UNREADABLE)?);
        let cd_extra_len = usize::from(u16_le(cd, 30).ok_or(UNREADABLE)?);
        let cd_comment_len = usize::from(u16_le(cd, 32).ok_or(UNREADABLE)?);
        let cd_disk16 = u16_le(cd, 34).ok_or(UNREADABLE)?;
        let cd_external = u32_le(cd, 38).ok_or(UNREADABLE)?;
        let cd_offset32 = u32_le(cd, 42).ok_or(UNREADABLE)?;
        let cd_name_end = 46usize.checked_add(cd_name_len).ok_or(UNREADABLE)?;
        let cd_extra_end = cd_name_end.checked_add(cd_extra_len).ok_or(UNREADABLE)?;
        let cd_len = cd_extra_end.checked_add(cd_comment_len).ok_or(UNREADABLE)?;
        let cd_name = cd.get(46..cd_name_end).ok_or(UNREADABLE)?;
        let cd_extra = cd.get(cd_name_end..cd_extra_end).ok_or(UNREADABLE)?;
        if cd.len() < cd_len {
            return Err(UNREADABLE);
        }
        next = next.checked_add(cd_len as u64).ok_or(UNREADABLE)?;

        if cd_comment_len != 0 {
            return Err("invalid ZIP member");
        }
        let cd_zip64 = check_extra_fields(cd_extra, true)?;
        let (cd_uncomp, cd_comp, cd_offset, cd_disk) =
            central_header_values(cd_uncomp32, cd_comp32, cd_offset32, cd_disk16, cd_zip64)?;
        let name = std::str::from_utf8(cd_name).map_err(|_| "invalid ZIP member")?;
        let directory = name.ends_with('/');
        let kind = (cd_external >> 16) & 0o170000;
        let expected = if directory { 0o040000 } else { 0o100000 };
        if cd_disk != 0
            || cd_name.contains(&0)
            || (!cd_name.is_ascii() && (cd_flags & 0x0800) == 0)
            || (kind != 0 && kind != expected)
            || (!directory && (cd_external & 0x10) != 0)
        {
            return Err("invalid ZIP member");
        }
        if !plain_name(name, directory) {
            return Err("invalid member path");
        }
        // The library compares whole names, so it does not match a file with a directory.
        if !seen.insert(name.trim_end_matches('/')) {
            return Err("duplicate member");
        }
        // Read the stored local header directly so local/central metadata,
        // extra fields and byte spans cannot diverge from the archive bytes.
        let local_pos = usize::try_from(cd_offset).map_err(|_| UNREADABLE)?;
        let local = raw.get(local_pos..).ok_or(UNREADABLE)?;
        if !local.starts_with(b"PK\x03\x04") {
            return Err("invalid ZIP archive");
        }
        let local_flags = u16_le(local, 6).ok_or(UNREADABLE)?;
        let descriptor = local_flags & 0x0008 != 0;
        // The Deflate level, the descriptor and UTF-8 names.
        if (local_flags | cd_flags) & !(0x0006 | 0x0008 | 0x0800) != 0
            || (descriptor && !rules.streamed)
        {
            return Err("invalid ZIP archive");
        }
        let local_method = u16_le(local, 8).ok_or(UNREADABLE)?;
        let local_crc = u32_le(local, 14).ok_or(UNREADABLE)?;
        let local_comp32 = u32_le(local, 18).ok_or(UNREADABLE)?;
        let local_uncomp32 = u32_le(local, 22).ok_or(UNREADABLE)?;
        let local_name_len = usize::from(u16_le(local, 26).ok_or(UNREADABLE)?);
        let local_extra_len = usize::from(u16_le(local, 28).ok_or(UNREADABLE)?);
        let local_name_end = 30usize.checked_add(local_name_len).ok_or(UNREADABLE)?;
        let local_extra_end = local_name_end
            .checked_add(local_extra_len)
            .ok_or(UNREADABLE)?;
        let local_name = local.get(30..local_name_end).ok_or(UNREADABLE)?;
        let local_extra = local
            .get(local_name_end..local_extra_end)
            .ok_or(UNREADABLE)?;
        if local_name != cd_name {
            return Err(if directory {
                "invalid ZIP directory"
            } else {
                "invalid ZIP member"
            });
        }
        // Older Python versions repeat small sizes in the 64-bit field.
        let repeated = [local_uncomp32, local_comp32].map(|size| u64::from(size).to_le_bytes());
        let local_zip64 = check_extra_fields(local_extra, false)?
            .filter(|sizes| !rules.streamed || *sizes != repeated.concat());
        let (local_uncomp, local_comp) =
            local_header_sizes(local_uncomp32, local_comp32, local_zip64)?;
        if local_flags != cd_flags
            || local_method != cd_method
            || !matches!(cd_method, 0 | 8)
            // Such members need version 1.0, 2.0 or, with ZIP64, 4.5. Python's `zipfile`
            // refuses a member that needs more than 6.3.
            || u16_le(local, 4) != Some(needed)
            || !matches!(needed, 10 | 20 | 45)
            // A stored member has one length.
            || (cd_method == 0 && cd_comp != cd_uncomp)
            // With a descriptor, the local header may leave these at zero.
            || !(local_crc == cd_crc || (descriptor && local_crc == 0))
            || !(local_comp == cd_comp || (descriptor && local_comp == 0))
            || !(local_uncomp == cd_uncomp || (descriptor && local_uncomp == 0))
            || (!rules.streamed && (local_comp32 != cd_comp32 || local_uncomp32 != cd_uncomp32))
        {
            return Err("invalid ZIP member");
        }
        let data_start = cd_offset
            .checked_add(local_extra_end as u64)
            .ok_or(UNREADABLE)?;

        let file = archive.by_index_raw(index).map_err(|_| UNREADABLE)?;
        if file.central_header_start() != cd_start {
            return Err("duplicate member");
        }
        let file_name = file.name().map_err(|_| "invalid ZIP member")?;
        // A cross-check of our parser against the library's, over the same
        // central header. An input can tell these clauses apart only if the two
        // parsers disagree, so mutating one `||` to `&&` survives the tests.
        if cd_offset != file.header_start()
            || cd_external != file.get_metadata().external_attributes
            || cd_name != file.name_raw()
            || name != file_name.as_ref()
            || directory != file.is_dir()
            || !file.comment().is_empty()
            || cd_crc != file.crc32()
            || cd_comp != file.compressed_size()
            || cd_uncomp != file.size()
        {
            return Err("invalid ZIP member");
        }
        if file.data_start() != Some(data_start) {
            return Err("invalid ZIP archive");
        }
        if cd_uncomp > rules.max_member_bytes {
            return Err("archive member exceeds size limit");
        }
        declared_expanded = declared_expanded
            .checked_add(cd_uncomp)
            .ok_or("archive exceeds expanded size limit")?;
        if declared_expanded > rules.max_expanded_bytes {
            return Err("archive exceeds expanded size limit");
        }
        let span_end = data_start.checked_add(cd_comp).ok_or(UNREADABLE)?;
        let span = usize::try_from(data_start).ok().zip(usize::try_from(span_end).ok());
        let data = span.and_then(|(a, b)| raw.get(a..b)).ok_or(UNREADABLE)?;
        if cd_method == 8 && !deflate_fills(data, cd_uncomp) {
            return Err("invalid ZIP member");
        }
        let descriptor = if descriptor {
            let rest = raw.get(usize::try_from(span_end).map_err(|_| UNREADABLE)?..);
            descriptor_len(rest.ok_or(UNREADABLE)?, cd_crc, cd_comp, cd_uncomp)
                .ok_or("invalid ZIP member")?
        } else {
            0
        };
        spans.push((cd_offset, span_end + descriptor));
        members.push((index, name.to_owned(), directory));
    }
    spans.sort_unstable_by_key(|&(start, _)| start);
    let mut cursor = 0u64;
    for (start, end) in spans {
        if start != cursor || end > dir_start {
            return Err("invalid ZIP archive");
        }
        cursor = end;
    }
    if cursor != dir_start {
        return Err("invalid ZIP archive");
    }
    let cd_size = next.checked_sub(dir_start).ok_or(UNREADABLE)?;
    let tail = raw
        .get(usize::try_from(next).map_err(|_| UNREADABLE)?..)
        .ok_or(UNREADABLE)?;
    if !check_end_records(tail, next, dir_start, cd_size, entry_count) {
        return Err("invalid ZIP archive");
    }
    if !rules.streamed {
        archive
            .validate_header_consistency()
            .map_err(|_| "invalid ZIP member")?;
    }
    Ok((archive, members))
}

const INVALID_TAR: &str = "invalid tar member";

/// Whether every tool gives this name to the same file. Only a directory's name may end in
/// a slash.
fn plain_name(name: &str, directory: bool) -> bool {
    let name = if directory { name.strip_suffix('/').unwrap_or(name) } else { name };
    !name.contains(|c: char| c == '\\' || c.is_control())
        && !name.split('/').any(|part| matches!(part, "" | "." | ".."))
}

/// An entry as one reader sees it. Its contents start at `start`.
#[derive(Clone, Debug, PartialEq)]
pub struct TarEntry {
    pub name: String,
    pub directory: bool,
    pub size: u64,
    pub start: u64,
}

/// Read the extended header that describes the next entry. We accept only the fields that
/// common build tools write.
fn pax_fields(mut body: &[u8]) -> Option<HashMap<String, String>> {
    let digits = |value: &str| value.len() <= 20 && value.bytes().all(|b| b.is_ascii_digit());
    let mut fields = HashMap::new();
    while !body.is_empty() {
        let space = body.iter().position(|&b| b == b' ')?;
        let length = std::str::from_utf8(&body[..space]).ok().filter(|length| digits(length))?;
        let length: usize = length.parse().ok()?;
        let record = body.get(space + 1..length)?.strip_suffix(b"\n")?;
        let (key, value) = std::str::from_utf8(record).ok()?.split_once('=')?;
        let known = match key {
            // We check every entry's name in `check_tar`.
            "path" => true,
            "size" | "uid" | "gid" => digits(value),
            // Python writes these when a name is not ASCII.
            "uname" | "gname" => value.len() <= 64 && !value.contains(char::is_control),
            "mtime" | "atime" | "ctime" => {
                value.len() <= 32 && value.parse::<f64>().is_ok_and(f64::is_finite)
            }
            _ => false,
        };
        if !known || fields.insert(key.into(), value.into()).is_some() {
            return None;
        }
        body = &body[length..];
    }
    Some(fields)
}

fn zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

/// The text before the first NUL, if only NULs follow it.
fn text(bytes: &[u8]) -> Option<&[u8]> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    zero(&bytes[end..]).then_some(&bytes[..end])
}

/// Whether tools read one number here: octal, or tar's binary form of one that does not fit.
/// Tools end an octal one with NULs, spaces, a space and NULs, or a NUL and a space.
/// They leave a number out with NULs. GNU tar cannot read one of only spaces.
fn tar_number(field: &[u8]) -> bool {
    let digits = field.iter().take_while(|b| matches!(b, b'0'..=b'7')).count();
    let fill = if field[0] == 0xff { 0xff } else { 0 };
    let end = &field[digits..];
    zero(end)
        || digits > 0
            && (end.iter().all(|&b| b == b' ')
                || end == b"\0 "
                || end.strip_prefix(b" ").is_some_and(zero))
        || matches!(field[0], 0x80 | 0xff)
            && field[1..field.len() - 4].iter().all(|&b| b == fill)
}

/// Whether every part of a header holds what tools write there.
fn tar_header(header: &[u8]) -> bool {
    // Name, user, group and prefix.
    let texts = [0..100, 265..297, 297..329, 345..500];
    // Mode, user, group, length, time and checksum. Only devices have device numbers.
    let numbers = [100..108, 108..116, 116..124, 124..136, 136..148, 148..156];
    // The POSIX form, the GNU form, which has no prefix, or the oldest form.
    let form = match &header[257..265] {
        b"ustar\x0000" => true,
        b"ustar  \0" => zero(&header[345..500]),
        _ => zero(&header[257..329]) && zero(&header[345..500]),
    };
    form && texts.into_iter().all(|at| text(&header[at]).is_some())
        && numbers.into_iter().all(|at| tar_number(&header[at]))
        && [329..337, 337..345].into_iter().all(|at| {
            tar_number(&header[at.clone()])
                && header[at].iter().all(|b| matches!(b, 0 | b'0' | b' '))
        })
        // Only links, which we refuse, name another file.
        && zero(&header[157..257])
        && zero(&header[500..])
}

/// Check every header, require only zeros after each file and after the end, and return the
/// entries.
pub fn check_tar(raw: &[u8]) -> Result<Vec<TarEntry>> {
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    // What an extended header says about the next entry.
    let mut fields = HashMap::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let header = raw.get(pos..pos + 512).ok_or(UNREADABLE)?;
        if zero(header) {
            break;
        }
        if !tar_header(header) {
            return Err(INVALID_TAR);
        }
        let octal = std::str::from_utf8(&header[124..136]).map_err(|_| INVALID_TAR)?;
        let size = usize::from_str_radix(octal.trim_matches(['\0', ' ']), 8)
            .map_err(|_| INVALID_TAR)?;
        let start = pos + 512;
        let end = start.checked_add(size).ok_or(UNREADABLE)?;
        pos = end.checked_next_multiple_of(512).ok_or(UNREADABLE)?;
        let body = raw.get(start..end).ok_or(UNREADABLE)?;
        if !zero(raw.get(end..pos).ok_or(UNREADABLE)?) {
            return Err("trailing tar data");
        }
        match header[156] {
            // Common build tools write at most one of these before an entry. Readers
            // disagree about which of two counts.
            b'x' | b'L' if !fields.is_empty() => return Err(INVALID_TAR),
            b'x' => fields = pax_fields(body).ok_or(INVALID_TAR)?,
            // The GNU form of a long name, which ends in one NUL.
            b'L' => {
                let name = body.strip_suffix(b"\0").filter(|name| !name.contains(&0));
                let name = name.and_then(|name| std::str::from_utf8(name).ok());
                fields.insert("path".into(), name.ok_or(INVALID_TAR)?.into());
            }
            // Only a regular file has contents.
            kind @ (0 | b'0' | b'5') => {
                let directory = kind == b'5';
                let agrees = |field: &String| field.parse() == Ok(size);
                if (directory && size != 0) || !fields.get("size").is_none_or(agrees) {
                    return Err(INVALID_TAR);
                }
                let short = |at| text(&header[at]).and_then(|part| std::str::from_utf8(part).ok());
                let name = short(0..100).ok_or(UNREADABLE)?;
                let name = match (fields.remove("path"), short(345..500).ok_or(UNREADABLE)?) {
                    (Some(path), _) => path,
                    (None, "") => name.to_owned(),
                    (None, prefix) => format!("{prefix}/{name}"),
                };
                if !plain_name(&name, directory) {
                    return Err("invalid member path");
                }
                if !seen.insert(name.trim_end_matches('/').to_owned()) {
                    return Err("duplicate member");
                }
                entries.push(TarEntry { name, directory, size: size as u64, start: start as u64 });
                fields.clear();
            }
            _ => return Err(INVALID_TAR),
        }
    }
    if !fields.is_empty() {
        return Err(INVALID_TAR);
    }
    if !zero(&raw[pos..]) {
        return Err("trailing tar data");
    }
    Ok(entries)
}

/// Read the entries with the `tar` crate, and require that it sees what we saw.
pub fn read_entries(raw: &[u8], entries: Vec<TarEntry>, member: &mut Member) -> Result<()> {
    let mut entries = entries.into_iter();
    for entry in tar::Archive::new(raw).entries().map_err(|_| UNREADABLE)? {
        let mut entry = entry.map_err(|_| UNREADABLE)?;
        let ours = entries.next().ok_or(INVALID_TAR)?;
        let kind = entry.header().entry_type();
        if entry.path_bytes() != ours.name.as_bytes()
            || (kind.is_dir(), kind.is_file()) != (ours.directory, !ours.directory)
            || (entry.size(), entry.raw_file_position()) != (ours.size, ours.start)
        {
            return Err(INVALID_TAR);
        }
        member(&ours.name, ours.directory, ours.size, &mut entry)?;
    }
    if entries.next().is_some() {
        return Err(INVALID_TAR);
    }
    Ok(())
}

/// Read one gzip member that holds one tar archive. A file name in the gzip header is
/// allowed here, so a caller that forbids it checks for it.
pub fn read_sdist(raw: &[u8], max_expanded_bytes: u64, member: &mut Member) -> Result<()> {
    let mut decoder = GzDecoder::new(Cursor::new(raw));
    let tar_bytes = read_bounded(
        &mut decoder,
        max_expanded_bytes,
        "archive exceeds expanded size limit",
    )?;
    let plain = decoder.header().is_some_and(|header| {
        let named = |name: &[u8]| name.len() <= 255 && name.iter().all(u8::is_ascii_graphic);
        header.filename().is_none_or(named)
    });
    // RFC 1952 assigns these flags, levels and systems, except system 19, which zlib writes
    // on macOS. The only flag we accept is a file name.
    let plain = plain
        && matches!(raw[3], 0 | 0x08)
        && matches!(raw[8], 0 | 2 | 4)
        && matches!(raw[9], 0..=13 | 19 | 255);
    if !plain {
        return Err("invalid gzip header");
    }
    if decoder.into_inner().position() != raw.len() as u64 {
        return Err("trailing tar data");
    }
    read_entries(&tar_bytes, check_tar(&tar_bytes)?, member)
}
