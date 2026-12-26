//! Stage only listed, regular files from a pinned distribution for holdout bundle.
use flate2::bufread::{DeflateDecoder, GzDecoder};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Cursor, Read};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use zip::{HasZipMetadata, ZipArchive};

const UNREADABLE: &str = "unreadable archive or inventory";
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug)]
struct ArchiveLimits {
    max_input_bytes: u64,
    max_expanded_bytes: u64,
    max_member_bytes: u64,
    max_member_count: usize,
}

const ARCHIVE_LIMITS: ArchiveLimits = ArchiveLimits {
    max_input_bytes: 64 * 1024 * 1024,
    max_expanded_bytes: 128 * 1024 * 1024,
    max_member_bytes: 32 * 1024 * 1024,
    max_member_count: 4_096,
};
const MAX_INVENTORY_BYTES: u64 = 4 * 1024 * 1024;
// torchzimtohrli releases whose archive names we accept. The last follows this
// crate's version; a test pins the whole set so a version bump cannot drop one.
const ACCEPTED_VERSIONS: [&str; 8] = [
    "0.9.0",
    "0.9.1",
    "0.9.2",
    "0.9.3",
    "0.9.4",
    "0.9.5",
    "0.9.6",
    env!("CARGO_PKG_VERSION"),
];

fn read_bounded(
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

fn pinned_with_limit(path: &Path, pin: &OsStr, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = path.symlink_metadata().map_err(|_| UNREADABLE)?;
    if !meta.is_file() {
        return Err("expected a regular input");
    }
    if meta.len() > max_bytes {
        return Err("input exceeds size limit");
    }
    let file = File::open(path).map_err(|_| UNREADABLE)?;
    let bytes = read_bounded(file, max_bytes, "input exceeds size limit")?;
    if pin != OsStr::new(&format!("{:x}", Sha256::digest(&bytes))) {
        return Err("input digest mismatch");
    }
    Ok(bytes)
}

struct Private(PathBuf);

impl Private {
    fn new() -> Result<Self> {
        let root =
            std::env::temp_dir().join(format!("verifyzimtohrli-bundle-{}", std::process::id()));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .map_err(|_| UNREADABLE)?;
        Ok(Self(root))
    }
}

impl Drop for Private {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Stage<'a> {
    root: &'a Path,
    prefix: &'a str,
    allowed: HashSet<String>,
    seen: HashSet<String>,
    limits: ArchiveLimits,
    extracted_bytes: u64,
    member_count: usize,
}

fn u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes
            .get(offset..offset.checked_add(2)?)?
            .try_into()
            .ok()?,
    ))
}

fn u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes
            .get(offset..offset.checked_add(4)?)?
            .try_into()
            .ok()?,
    ))
}

fn u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes
            .get(offset..offset.checked_add(8)?)?
            .try_into()
            .ok()?,
    ))
}

fn check_extra_fields(mut extra: &[u8], central: bool) -> Result<Option<&[u8]>> {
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

fn central_header_values(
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

fn local_header_sizes(uncomp32: u32, comp32: u32, zip64: Option<&[u8]>) -> Result<(u64, u64)> {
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
fn deflate_fills(raw: &[u8], size: u64) -> bool {
    let mut stream = DeflateDecoder::new(raw);
    io::copy(&mut stream.by_ref().take(size.saturating_add(1)), &mut io::sink())
        .is_ok_and(|written| written == size)
        && stream.total_in() == raw.len() as u64
}

fn check_end_records(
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
fn check_directory_count(raw: &[u8], limit: usize) -> Result<()> {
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

impl Stage<'_> {
    fn member(
        &mut self,
        name: &str,
        directory: bool,
        size: u64,
        data: &mut impl Read,
    ) -> Result<()> {
        let name = if directory {
            name.strip_suffix('/').unwrap_or(name)
        } else {
            name
        };
        if self.member_count >= self.limits.max_member_count {
            return Err("archive exceeds member count limit");
        }
        self.member_count += 1;
        if !self.seen.insert(name.to_owned()) {
            return Err("duplicate member");
        }
        if name.contains(['\\', '\0'])
            || name.split('/').any(|part| matches!(part, "" | "." | ".."))
        {
            return Err("invalid member path");
        }
        if directory {
            let parent = format!("{name}/");
            if size != 0 || !self.allowed.iter().any(|file| file.starts_with(&parent)) {
                return Err("unexpected directory");
            }
            // Read through EOF so an empty ZIP entry also gets its CRC checked.
            if data.read(&mut [0]).map_err(|_| "invalid ZIP directory")? != 0 {
                return Err("unexpected directory");
            }
            return Ok(());
        }
        if size > self.limits.max_member_bytes {
            return Err("archive member exceeds size limit");
        }
        let next_total = self
            .extracted_bytes
            .checked_add(size)
            .ok_or("archive exceeds expanded size limit")?;
        if next_total > self.limits.max_expanded_bytes {
            return Err("archive exceeds expanded size limit");
        }
        if !self.allowed.contains(name) {
            return Err("unlisted member");
        }
        // Never extract archive permissions or follow archive link targets.
        let path = self
            .root
            .join(name.strip_prefix(self.prefix).ok_or("unlisted member")?);
        fs::create_dir_all(path.parent().ok_or(UNREADABLE)?).map_err(|_| UNREADABLE)?;
        let mut out = File::create_new(path).map_err(|_| UNREADABLE)?;
        let remaining_total = self.limits.max_expanded_bytes - self.extracted_bytes;
        let allowed_copy = size
            .min(self.limits.max_member_bytes)
            .min(remaining_total);
        let copied = io::copy(&mut data.take(allowed_copy.saturating_add(1)), &mut out)
            .map_err(|_| UNREADABLE)?;
        if copied > self.limits.max_member_bytes {
            return Err("archive member exceeds size limit");
        }
        if copied > remaining_total {
            return Err("archive exceeds expanded size limit");
        }
        if copied != size {
            return Err(UNREADABLE);
        }
        self.extracted_bytes += copied;
        Ok(())
    }

    fn wheel(&mut self, raw: &[u8]) -> Result<()> {
        if (raw.len() as u64) > self.limits.max_input_bytes {
            return Err("input exceeds size limit");
        }
        check_directory_count(raw, self.limits.max_member_count)?;
        let mut archive = ZipArchive::new(Cursor::new(raw)).map_err(|_| UNREADABLE)?;
        if archive.len() > self.limits.max_member_count {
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
        let mut declared_expanded = 0u64;
        for index in 0..archive.len() {
            let cd_start = next;
            let cd_pos = usize::try_from(cd_start).map_err(|_| UNREADABLE)?;
            let cd = raw.get(cd_pos..).ok_or(UNREADABLE)?;
            if !cd.starts_with(b"PK\x01\x02") {
                return Err("invalid ZIP archive");
            }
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
            // Read the stored local header directly so local/central metadata,
            // extra fields and byte spans cannot diverge from the archive bytes.
            let local_pos = usize::try_from(cd_offset).map_err(|_| UNREADABLE)?;
            let local = raw.get(local_pos..).ok_or(UNREADABLE)?;
            if !local.starts_with(b"PK\x03\x04") {
                return Err("invalid ZIP archive");
            }
            let local_flags = u16_le(local, 6).ok_or(UNREADABLE)?;
            if ((local_flags | cd_flags) & (0x0001 | 0x0008 | 0x0040 | 0x2000)) != 0 {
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
            let local_zip64 = check_extra_fields(local_extra, false)?;
            let (local_uncomp, local_comp) =
                local_header_sizes(local_uncomp32, local_comp32, local_zip64)?;
            if local_flags != cd_flags
                || local_method != cd_method
                || !matches!(cd_method, 0 | 8)
                || local_crc != cd_crc
                || local_comp != cd_comp
                || local_uncomp != cd_uncomp
                || local_comp32 != cd_comp32
                || local_uncomp32 != cd_uncomp32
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
            if cd_uncomp > self.limits.max_member_bytes {
                return Err("archive member exceeds size limit");
            }
            declared_expanded = declared_expanded
                .checked_add(cd_uncomp)
                .ok_or("archive exceeds expanded size limit")?;
            if declared_expanded > self.limits.max_expanded_bytes {
                return Err("archive exceeds expanded size limit");
            }
            let span_end = data_start.checked_add(cd_comp).ok_or(UNREADABLE)?;
            let span = usize::try_from(data_start).ok().zip(usize::try_from(span_end).ok());
            let data = span.and_then(|(a, b)| raw.get(a..b)).ok_or(UNREADABLE)?;
            if cd_method == 8 && !deflate_fills(data, cd_uncomp) {
                return Err("invalid ZIP member");
            }
            spans.push((cd_offset, span_end));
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
        archive
            .validate_header_consistency()
            .map_err(|_| "invalid ZIP member")?;
        for (index, name, directory) in members {
            let mut file = archive.by_index(index).map_err(|_| UNREADABLE)?;
            self.member(&name, directory, file.size(), &mut file)?;
        }
        Ok(())
    }

    fn sdist(&mut self, raw: &[u8]) -> Result<()> {
        if (raw.len() as u64) > self.limits.max_input_bytes {
            return Err("input exceeds size limit");
        }
        if raw.len() < 10 || raw[0] != 0x1f || raw[1] != 0x8b || raw[2] != 0x08 {
            return Err(UNREADABLE);
        }
        if raw[3] != 0 {
            return Err("invalid gzip header");
        }
        let mut decoder = GzDecoder::new(Cursor::new(raw));
        let tar_bytes = read_bounded(
            &mut decoder,
            self.limits.max_expanded_bytes,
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
            self.member(name, kind.is_dir(), size, &mut entry)?;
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
}

#[derive(Deserialize)]
struct Inventory {
    files: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    path: String,
}

/// The destination and version that an accepted archive file name states.
fn distribution(name: Option<&str>) -> Option<(&'static str, &'static str)> {
    let name = name?;
    ACCEPTED_VERSIONS.iter().find_map(|&version| {
        if name == format!("torchzimtohrli-{version}-py3-none-any.whl") {
            Some(("wheel", version))
        } else if name == format!("torchzimtohrli-{version}.tar.gz") {
            Some(("sdist", version))
        } else {
            None
        }
    })
}

// A renamed wheel keeps its contents, so its `.dist-info` directory and METADATA
// must state the version in its file name. The inventory decides which members,
// METADATA included, have to be present.
fn check_wheel_version(root: &Path, members: &HashSet<String>, version: &str) -> Result<()> {
    let mismatch = "wheel name disagrees with its version";
    let info = format!("torchzimtohrli-{version}.dist-info");
    if members.iter().any(|name| {
        let top = name.split('/').next().unwrap_or(name);
        top.ends_with(".dist-info") && top != info
    }) {
        return Err(mismatch);
    }
    let metadata = format!("{info}/METADATA");
    if !members.contains(&metadata) {
        return Ok(());
    }
    let text = fs::read_to_string(root.join(metadata)).map_err(|_| UNREADABLE)?;
    let versions: Vec<_> = text
        .lines()
        .take_while(|line| !line.is_empty())
        .filter_map(|line| line.split_once(':'))
        .filter(|(field, _)| field.eq_ignore_ascii_case("version"))
        .map(|(_, value)| value.trim())
        .collect();
    if versions != [version] {
        return Err(mismatch);
    }
    Ok(())
}

fn check() -> Result<&'static str> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checker, archive, archive_pin, inventory, inventory_pin] = args.as_slice() else {
        return Err(UNREADABLE);
    };
    let archive = Path::new(archive);
    let (destination, version) = distribution(archive.file_name().and_then(OsStr::to_str))
        .ok_or("unexpected distribution name")?;
    let prefix = if destination == "sdist" {
        format!("torchzimtohrli-{version}/")
    } else {
        String::new()
    };
    let raw = pinned_with_limit(archive, archive_pin, ARCHIVE_LIMITS.max_input_bytes)?;
    let list: Inventory = serde_json::from_slice(&pinned_with_limit(
        Path::new(inventory),
        inventory_pin,
        MAX_INVENTORY_BYTES,
    )?)
    .map_err(|_| UNREADABLE)?;
    if list.files.len() > ARCHIVE_LIMITS.max_member_count {
        return Err("archive exceeds member count limit");
    }
    let allowed = list
        .files
        .iter()
        .map(|item| format!("{prefix}{}", item.path))
        .collect();
    let work = Private::new()?;
    let mut stage = Stage {
        root: &work.0,
        prefix: &prefix,
        allowed,
        seen: HashSet::new(),
        limits: ARCHIVE_LIMITS,
        extracted_bytes: 0,
        member_count: 0,
    };
    if destination == "wheel" {
        stage.wheel(&raw)?;
        check_wheel_version(&work.0, &stage.seen, version)?;
    } else {
        stage.sdist(&raw)?;
    }

    // Holdout independently rechecks the inventory pin and every staged byte.
    let output = Command::new(checker)
        .args(["bundle", destination])
        .arg(&work.0)
        .arg(inventory)
        .arg(inventory_pin)
        .stderr(Stdio::null())
        .output()
        .map_err(|_| UNREADABLE)?;
    let expected = format!(
        "Matched {} files in private {destination} inventory\n",
        list.files.len()
    );
    if !output.status.success() || output.stdout != expected.as_bytes() {
        return Err("private inventory check failed");
    }
    Ok(destination)
}

fn main() -> ExitCode {
    match check() {
        Ok(destination) => {
            println!("Matched private {destination} inventory");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("BLOCKED {reason}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_versions_and_archive_names_are_pinned() {
        assert_eq!(
            ACCEPTED_VERSIONS,
            [
                "0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7"
            ]
        );
        assert_eq!(
            distribution(Some("torchzimtohrli-0.9.1-py3-none-any.whl")),
            Some(("wheel", "0.9.1"))
        );
        assert_eq!(
            distribution(Some("torchzimtohrli-0.9.1.tar.gz")),
            Some(("sdist", "0.9.1"))
        );
        assert_eq!(distribution(Some("torchzimtohrli-0.9.2rc1.tar.gz")), None);
    }

    #[test]
    fn wheel_version_must_match_its_dist_info_and_metadata() {
        let info = "torchzimtohrli-0.9.1.dist-info";
        let metadata = format!("{info}/METADATA");
        let check = |body: &str, named: &str| {
            let wheel = build_test_wheel(&[(metadata.as_str(), body.as_bytes())]);
            let dir = TempStageDir::new("wheel-version");
            let mut stage = make_stage(&dir.0, &[metadata.as_str()], ARCHIVE_LIMITS);
            stage.wheel(&wheel).unwrap();
            check_wheel_version(&dir.0, &stage.seen, named)
        };
        let mismatch = Err("wheel name disagrees with its version");
        let clean = "Name: torchzimtohrli\nVersion: 0.9.1\n\nVersion: 0.9.0\n";
        assert_eq!(check(clean, "0.9.1"), Ok(()));
        // The directory names another release than the file.
        assert_eq!(check(clean, "0.9.0"), mismatch);
        for body in [
            "Name: torchzimtohrli\nVersion: 0.9.0\n",
            "Version: 0.9.1\nversion: 0.9.0\n",
            "Name: torchzimtohrli\n\nVersion: 0.9.1\n",
        ] {
            assert_eq!(check(body, "0.9.1"), mismatch, "{body:?}");
        }
    }

    #[test]
    fn extra_fields_validate_multiple_entries_timestamps_and_unix_ids() {
        let ut_cd_mtime = [0x55, 0x54, 5, 0, 0x01, 1, 2, 3, 4];
        let ut_cd_atime_only = [0x55, 0x54, 1, 0, 0x02];
        let ut_cd_both_flags = [0x55, 0x54, 5, 0, 0x03, 1, 2, 3, 4];
        let ut_local_both = [0x55, 0x54, 9, 0, 0x03, 1, 2, 3, 4, 5, 6, 7, 8];
        let ux_min = [0x75, 0x78, 5, 0, 1, 1, 0x2a, 1, 0x2b];
        let ux_max = [
            0x75, 0x78, 19, 0, 1, 8, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 7, 6, 5, 4, 3, 2, 1,
        ];
        let ux_cd_empty = [0x75, 0x78, 0, 0];
        let zip64 = [0x01, 0x00, 8, 0, 1, 0, 0, 0, 0, 0, 0, 0];

        // Multiple extra fields in sequence must all parse cleanly.
        let mut multi_local = Vec::new();
        multi_local.extend_from_slice(&ut_local_both);
        multi_local.extend_from_slice(&ux_min);
        assert_eq!(check_extra_fields(&multi_local, false), Ok(None));

        let mut multi_cd = Vec::new();
        multi_cd.extend_from_slice(&ut_cd_mtime);
        multi_cd.extend_from_slice(&ux_cd_empty);
        multi_cd.extend_from_slice(&zip64);
        assert_eq!(check_extra_fields(&multi_cd, true), Ok(Some(&zip64[4..])));

        // Central 0x5455 only carries mtime (bit 0), never atime/ctime.
        assert_eq!(check_extra_fields(&ut_cd_atime_only, true), Ok(None));
        assert_eq!(check_extra_fields(&ut_cd_both_flags, true), Ok(None));
        assert!(check_extra_fields(&[0x55, 0x54, 5, 0, 0x02, 1, 2, 3, 4], true).is_err());
        assert!(check_extra_fields(&[0x55, 0x54, 1, 0, 0x08], true).is_err());
        assert!(check_extra_fields(&[0x55, 0x54, 0, 0], true).is_err());
        // Truncated extra field length exceeding slice.
        assert!(check_extra_fields(&[0x55, 0x54, 5, 0, 0x01, 1, 2], true).is_err());

        // 0x7875 boundary and malformed variants.
        assert_eq!(check_extra_fields(&ux_max, false), Ok(None));
        assert!(check_extra_fields(&ux_cd_empty, false).is_err());
        assert!(check_extra_fields(&[0x75, 0x78, 2, 0, 1, 0], false).is_err());
        assert!(check_extra_fields(&[0x75, 0x78, 5, 0, 2, 1, 0, 1, 0], false).is_err());
        assert!(check_extra_fields(&[0x75, 0x78, 4, 0, 1, 0, 1, 0], false).is_err());
        assert!(check_extra_fields(&[0x75, 0x78, 4, 0, 1, 1, 0, 0], false).is_err());
        assert!(
            check_extra_fields(&[0x75, 0x78, 13, 0, 1, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], false)
                .is_err()
        );
        assert!(
            check_extra_fields(&[0x75, 0x78, 13, 0, 1, 1, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0], false)
                .is_err()
        );
        let mut dup_ux = Vec::new();
        dup_ux.extend_from_slice(&ux_min);
        dup_ux.extend_from_slice(&ux_min);
        assert!(check_extra_fields(&dup_ux, false).is_err());
        let mut dup_z64 = Vec::new();
        dup_z64.extend_from_slice(&zip64);
        dup_z64.extend_from_slice(&zip64);
        assert!(check_extra_fields(&dup_z64, true).is_err());
    }

    #[test]
    fn zip64_central_and_local_header_parsers_check_every_sentinel() {
        assert_eq!(central_header_values(10, 20, 30, 0, None), Ok((10, 20, 30, 0)));
        assert_eq!(
            central_header_values(10, 20, u32::MAX, 0, Some(&1234_u64.to_le_bytes())),
            Ok((10, 20, 1234, 0))
        );
        assert_eq!(
            central_header_values(10, 20, 30, u16::MAX, Some(&7_u32.to_le_bytes())),
            Ok((10, 20, 30, 7))
        );
        let mut offset_and_disk = Vec::new();
        offset_and_disk.extend_from_slice(&5678_u64.to_le_bytes());
        offset_and_disk.extend_from_slice(&3_u32.to_le_bytes());
        assert_eq!(
            central_header_values(10, 20, u32::MAX, u16::MAX, Some(&offset_and_disk)),
            Ok((10, 20, 5678, 3))
        );
        let mut all_four = Vec::new();
        all_four.extend_from_slice(&111_u64.to_le_bytes());
        all_four.extend_from_slice(&222_u64.to_le_bytes());
        all_four.extend_from_slice(&333_u64.to_le_bytes());
        all_four.extend_from_slice(&4_u32.to_le_bytes());
        assert_eq!(
            central_header_values(u32::MAX, u32::MAX, u32::MAX, u16::MAX, Some(&all_four)),
            Ok((111, 222, 333, 4))
        );
        assert!(central_header_values(10, 20, u32::MAX, 0, None).is_err());
        assert!(central_header_values(10, 20, u32::MAX, 0, Some(&[0; 4])).is_err());

        // Local header sizes reject asymmetric 0xFFFFFFFF sentinels in either position.
        let mut local_z64 = Vec::new();
        local_z64.extend_from_slice(&100_u64.to_le_bytes());
        local_z64.extend_from_slice(&50_u64.to_le_bytes());
        assert_eq!(local_header_sizes(10, 20, None), Ok((10, 20)));
        assert_eq!(
            local_header_sizes(u32::MAX, u32::MAX, Some(&local_z64)),
            Ok((100, 50))
        );
        assert!(local_header_sizes(10, 20, Some(&local_z64)).is_err());
        assert!(local_header_sizes(u32::MAX, 20, None).is_err());
        assert!(local_header_sizes(10, u32::MAX, None).is_err());
        assert!(local_header_sizes(u32::MAX, 20, Some(&local_z64)).is_err());
        assert!(local_header_sizes(10, u32::MAX, Some(&local_z64)).is_err());
        assert!(local_header_sizes(u32::MAX, u32::MAX, None).is_err());
        assert!(local_header_sizes(u32::MAX, u32::MAX, Some(&[0; 8])).is_err());
    }

    #[test]
    fn end_records_check_eocd32_signature_length_and_zip64_entry_counts() {
        let mut eocd32 = Vec::with_capacity(22);
        eocd32.extend_from_slice(b"PK\x05\x06");
        eocd32.extend_from_slice(&0_u16.to_le_bytes());
        eocd32.extend_from_slice(&0_u16.to_le_bytes());
        eocd32.extend_from_slice(&3_u16.to_le_bytes());
        eocd32.extend_from_slice(&3_u16.to_le_bytes());
        eocd32.extend_from_slice(&100_u32.to_le_bytes());
        eocd32.extend_from_slice(&200_u32.to_le_bytes());
        eocd32.extend_from_slice(&0_u16.to_le_bytes());
        assert!(check_end_records(&eocd32, 300, 200, 100, 3));

        let mut bad_sig = eocd32.clone();
        bad_sig[3] = 0x05;
        assert!(!check_end_records(&bad_sig, 300, 200, 100, 3));
        let mut bad_len = eocd32.clone();
        bad_len.push(0);
        assert!(!check_end_records(&bad_len, 300, 200, 100, 3));

        // ZIP64 tail (56-byte EOCD64 + 20-byte locator + 22-byte EOCD32 = 98 bytes).
        let mut z64 = Vec::with_capacity(98);
        z64.extend_from_slice(b"PK\x06\x06");
        z64.extend_from_slice(&44_u64.to_le_bytes());
        z64.extend_from_slice(&45_u16.to_le_bytes());
        z64.extend_from_slice(&45_u16.to_le_bytes());
        z64.extend_from_slice(&0_u32.to_le_bytes());
        z64.extend_from_slice(&0_u32.to_le_bytes());
        z64.extend_from_slice(&3_u64.to_le_bytes());
        z64.extend_from_slice(&3_u64.to_le_bytes());
        z64.extend_from_slice(&100_u64.to_le_bytes());
        z64.extend_from_slice(&200_u64.to_le_bytes());
        z64.extend_from_slice(b"PK\x06\x07");
        z64.extend_from_slice(&0_u32.to_le_bytes());
        z64.extend_from_slice(&300_u64.to_le_bytes());
        z64.extend_from_slice(&1_u32.to_le_bytes());
        z64.extend_from_slice(&eocd32);
        assert!(check_end_records(&z64, 300, 200, 100, 3));

        // Independent sentinel / mismatch on EOCD32 total entries (offset 86).
        let mut sentinel_total = z64.clone();
        sentinel_total[86..88].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(check_end_records(&sentinel_total, 300, 200, 100, 3));
        let mut bad_total = z64.clone();
        bad_total[84..86].copy_from_slice(&u16::MAX.to_le_bytes());
        bad_total[86..88].copy_from_slice(&4_u16.to_le_bytes());
        assert!(!check_end_records(&bad_total, 300, 200, 100, 3));
    }

    struct TempStageDir(PathBuf);

    impl TempStageDir {
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "check-permissions-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempStageDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn build_test_wheel(entries: &[(&str, &[u8])]) -> Vec<u8> {
        use std::io::Write;
        use zip::{ZipWriter, write::SimpleFileOptions};

        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        let opts = SimpleFileOptions::default();
        for &(name, data) in entries {
            writer.start_file(name, opts).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    fn build_test_sdist(entries: &[(&str, &[u8])]) -> (Vec<u8>, usize) {
        use flate2::{Compression, write::GzEncoder};
        use std::io::Write;

        let mut builder = tar::Builder::new(Vec::new());
        for &(name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_path(name).unwrap();
            header.set_size(data.len() as u64);
            header.set_cksum();
            builder.append(&header, data).unwrap();
        }
        let tar_bytes = builder.into_inner().unwrap();
        let tar_len = tar_bytes.len();
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&tar_bytes).unwrap();
        (gz.finish().unwrap(), tar_len)
    }

    fn make_stage<'a>(
        root: &'a Path,
        allowed: &[&str],
        limits: ArchiveLimits,
    ) -> Stage<'a> {
        Stage {
            root,
            prefix: "",
            allowed: allowed.iter().map(|s| (*s).to_owned()).collect(),
            seen: HashSet::new(),
            limits,
            extracted_bytes: 0,
            member_count: 0,
        }
    }

    #[test]
    fn pinned_and_bounded_reads_enforce_exact_size_boundaries() {
        let dir = TempStageDir::new("pinned-bounds");
        let path = dir.0.join("input.bin");
        let payload = vec![b'a'; 128];
        fs::write(&path, &payload).unwrap();
        let pin = format!("{:x}", Sha256::digest(&payload));

        // Exact cap succeeds; single-byte lower cap fails closed before hashing.
        assert_eq!(
            pinned_with_limit(&path, OsStr::new(&pin), 128).unwrap(),
            payload
        );
        assert_eq!(
            pinned_with_limit(&path, OsStr::new(&pin), 127).unwrap_err(),
            "input exceeds size limit"
        );
        assert_eq!(
            read_bounded(Cursor::new(&payload), 128, "overflow").unwrap(),
            payload
        );
        assert_eq!(
            read_bounded(Cursor::new(&payload), 127, "overflow").unwrap_err(),
            "overflow"
        );
    }

    #[test]
    fn directory_count_precedes_zip_parsing_and_rejects_understated_totals() {
        let mut wheel = build_test_wheel(&[("a", b"a"), ("b", b"b")]);
        let end = wheel.len() - 22;
        let over = Err("archive exceeds member count limit");
        check_directory_count(&wheel, 2).unwrap();
        assert_eq!(check_directory_count(&wheel, 1), over);

        // The footer claims one member but both headers are still present.
        wheel[end + 8..end + 12].copy_from_slice(&[1, 0, 1, 0]);
        assert_eq!(check_directory_count(&wheel, 1), over);
        assert_eq!(check_directory_count(&wheel, 2), Err("invalid ZIP archive"));

        // An empty ZIP64 directory is valid. A large declaration must
        // fail before looking for any ZIP member.
        let mut zip64 = [0_u8; 98];
        zip64[..4].copy_from_slice(b"PK\x06\x06");
        zip64[4..12].copy_from_slice(&44_u64.to_le_bytes());
        zip64[56..60].copy_from_slice(b"PK\x06\x07");
        zip64[72..76].copy_from_slice(&1_u32.to_le_bytes());
        zip64[76..80].copy_from_slice(b"PK\x05\x06");
        check_directory_count(&zip64, 0).unwrap();
        zip64[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        zip64[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
        zip64[84..88].fill(0xff);
        assert_eq!(check_directory_count(&zip64, 4096), over);
        let mut trailing = zip64.to_vec();
        trailing.extend_from_slice(b"TAIL");
        assert_eq!(check_directory_count(&trailing, 4096), Err("invalid ZIP archive"));
        assert_eq!(check_directory_count(b"invalid distribution", 4096), Err(UNREADABLE));
    }

    // The library's later consistency pass reports the same error for most of
    // these, so we add a size limit that fails in between. Each disagreement must
    // be reported first.
    #[test]
    fn wheel_compares_each_local_header_field_before_applying_limits() {
        use std::io::Write;
        use zip::{ZipWriter, write::SimpleFileOptions};

        let wheel = |large: bool| {
            let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
            let options = SimpleFileOptions::default().large_file(large);
            writer.start_file("a.txt", options).unwrap();
            writer.write_all(b"12345").unwrap();
            writer.finish().unwrap().into_inner()
        };
        let check = |raw: &[u8]| {
            let dir = TempStageDir::new("local-header");
            let limits = ArchiveLimits {
                max_member_bytes: 0,
                ..ARCHIVE_LIMITS
            };
            make_stage(&dir.0, &["a.txt"], limits).wheel(raw)
        };
        let invalid = Err("invalid ZIP member");
        let clean = wheel(false);
        let large = wheel(true);
        let over = Err("archive member exceeds size limit");
        assert_eq!(check(&clean), over);
        assert_eq!(check(&large), over);

        // Local flags, method, CRC and both 32-bit sizes, one at a time.
        for (offset, mask) in [(6, 0x02), (8, 0x08), (14, 0x01), (18, 0x01), (22, 0x01)] {
            let mut changed = clean.clone();
            changed[offset] ^= mask;
            assert_eq!(check(&changed), invalid, "local byte {offset}");
        }
        // The two 64-bit sizes, after the 30-byte header, name and field prefix.
        let extra = 30 + "a.txt".len();
        assert_eq!(u16_le(&large, extra), Some(1));
        for offset in [extra + 4, extra + 12] {
            let mut changed = large.clone();
            changed[offset] ^= 0x01;
            assert_eq!(check(&changed), invalid, "local ZIP64 byte {offset}");
        }
        // Matching but unsupported compression methods.
        let mut method = clean.clone();
        let central = method.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        method[8] = 99;
        method[central + 10] = 99;
        assert_eq!(check(&method), invalid);
    }

    #[test]
    fn wheel_requires_each_deflate_stream_to_fill_its_span() {
        let clean = build_test_wheel(&[("a.txt", b"12345")]);
        let directory = clean.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        // One member, so its data ends where the central directory starts.
        let padded = |hidden: &[u8]| {
            let mut wheel = clean.clone();
            wheel.splice(directory..directory, hidden.iter().copied());
            let central = directory + hidden.len();
            let end = wheel.len() - 22;
            for at in [18, central + 20, end + 16] {
                let value = u32_le(&wheel, at).unwrap() + hidden.len() as u32;
                wheel[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
            wheel
        };
        assert_eq!(padded(b""), clean);
        for (hidden, expected) in [
            (&b""[..], Ok(())),
            (&b"x"[..], Err("invalid ZIP member")),
            (&b"hidden"[..], Err("invalid ZIP member")),
        ] {
            let wheel = padded(hidden);
            // Isolate our span check from the ZIP library's own checks.
            let mut archive = ZipArchive::new(Cursor::new(&wheel)).unwrap();
            archive.validate_header_consistency().unwrap();
            let mut text = String::new();
            archive.by_index(0).unwrap().read_to_string(&mut text).unwrap();
            assert_eq!(text, "12345");
            let dir = TempStageDir::new("deflate-tail");
            let mut stage = make_stage(&dir.0, &["a.txt"], ARCHIVE_LIMITS);
            assert_eq!(stage.wheel(&wheel), expected);
        }
    }

    const PUBLISHED: &str = "\
efde5e8f745114c87e0b1cac0feef7811a4aae9c9913e1d225b62e9276262527  torchzimtohrli-0.9.0-py3-none-any.whl
d8f90943444d48c061da764fe1d013c60c63d29b033115e2de4f757676f1ccfa  torchzimtohrli-0.9.0.tar.gz
64df59061702a06a3a64958f1ac89577e0aaa817cf04b812ae7aa88e0ee68993  torchzimtohrli-0.9.1-py3-none-any.whl
e1f9ed3e6170def2c0a8b42887d83e62ffd81a278baadb8e2447ffd16ede463b  torchzimtohrli-0.9.1.tar.gz
001829b4b979b8059f30a4bb66e75b916024b0be64ad6b8dc3f045471c431f07  torchzimtohrli-0.9.2-py3-none-any.whl
64451ddbd1a8fc75f03ebe3d0486f7ac82d0696e3668376e275df7bbdf48e0b0  torchzimtohrli-0.9.2.tar.gz
534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c  torchzimtohrli-0.9.3-py3-none-any.whl
516493ef2d17f83cebe5b7bf5b4c3ae21e6866b4d7842e677815f6af4ceb08b2  torchzimtohrli-0.9.3.tar.gz
3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1  torchzimtohrli-0.9.4-py3-none-any.whl
1dfb7869aaaf286dfb30127a811f30a056961eef72d1757d90ebb61da6de0e11  torchzimtohrli-0.9.4.tar.gz
1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645  torchzimtohrli-0.9.5-py3-none-any.whl
6b18df58125cf760425ada5e5f099f704446eea4baf7f3fdf752e14597975448  torchzimtohrli-0.9.5.tar.gz
5549b6582f1236c05a86b5b9c467256e03d9bfb3ce6965337050b5616dfce427  torchzimtohrli-0.9.6-py3-none-any.whl
c3b1c1d9df28a2ab262cfee6f01cf940282624ca615b073e8a16a1cab74789bb  torchzimtohrli-0.9.6.tar.gz
cbe9ffe0d3a02781f2e226022a6a08eaa4aa5f28831eb0162704c963d03f337d  torchzimtohrli-0.9.7-py3-none-any.whl
e7448cdc256da75b9e0d8746c4b9a5eeb7db6e8ccbce02ba0f8aa6a3af5469c1  torchzimtohrli-0.9.7.tar.gz";

    // candidate.yml downloads these files. Rejecting one would block a release.
    #[test]
    #[ignore = "needs PUBLISHED_ARCHIVES, a directory holding every published archive"]
    fn every_published_archive_passes() {
        let dir = PathBuf::from(std::env::var_os("PUBLISHED_ARCHIVES").unwrap());
        for line in PUBLISHED.lines() {
            let (pin, name) = line.split_once("  ").unwrap();
            let raw = fs::read(dir.join(name)).unwrap();
            assert_eq!(format!("{:x}", Sha256::digest(&raw)), pin, "{name}");
            let wheel = name.ends_with(".whl");
            let listed: Vec<String> = if wheel {
                let archive = ZipArchive::new(Cursor::new(&raw)).unwrap();
                archive.file_names().map(|file| file.unwrap().into_owned()).collect()
            } else {
                let mut archive = tar::Archive::new(GzDecoder::new(&raw[..]));
                let entries = archive.entries().unwrap();
                entries
                    .map(|entry| entry.unwrap().path().unwrap().to_str().unwrap().to_owned())
                    .collect()
            };
            let allowed: Vec<&str> = listed.iter().map(String::as_str).collect();
            let work = TempStageDir::new(name);
            let mut stage = make_stage(&work.0, &allowed, ARCHIVE_LIMITS);
            let checked = if wheel { stage.wheel(&raw) } else { stage.sdist(&raw) };
            assert_eq!(checked, Ok(()), "{name}");
            assert_eq!(stage.member_count, listed.len(), "{name}");
            if wheel {
                let (_, version) = distribution(Some(name)).unwrap();
                let tied = check_wheel_version(&work.0, &stage.seen, version);
                assert_eq!(tied, Ok(()), "{name}");
            }
        }
    }

    #[test]
    fn wheel_enforces_input_expanded_member_size_and_member_count_caps() {
        let wheel_two = build_test_wheel(&[("a.txt", b"12345"), ("b.txt", b"67890")]);
        let wheel_len = wheel_two.len() as u64;

        // Positive exact-boundary control: input == len, expanded == 10, member == 5, count == 2.
        let ok_dir = TempStageDir::new("wheel-ok");
        let mut ok_stage = make_stage(
            &ok_dir.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: wheel_len,
                max_expanded_bytes: 10,
                max_member_bytes: 5,
                max_member_count: 2,
            },
        );
        ok_stage.wheel(&wheel_two).unwrap();
        assert_eq!(ok_stage.extracted_bytes, 10);
        assert_eq!(ok_stage.member_count, 2);

        // Negative control 1: compressed input cap breached by 1 byte.
        let d1 = TempStageDir::new("wheel-over-input");
        let mut s1 = make_stage(
            &d1.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: wheel_len - 1,
                max_expanded_bytes: 10,
                max_member_bytes: 5,
                max_member_count: 2,
            },
        );
        assert_eq!(s1.wheel(&wheel_two).unwrap_err(), "input exceeds size limit");

        // Negative control 2: cumulative expanded size cap breached by 1 byte (5 + 5 > 9).
        let d2 = TempStageDir::new("wheel-over-expanded");
        let mut s2 = make_stage(
            &d2.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: wheel_len,
                max_expanded_bytes: 9,
                max_member_bytes: 5,
                max_member_count: 2,
            },
        );
        assert_eq!(
            s2.wheel(&wheel_two).unwrap_err(),
            "archive exceeds expanded size limit"
        );

        // Negative control 3: individual member size cap breached by 1 byte (5 > 4).
        let d3 = TempStageDir::new("wheel-over-member");
        let mut s3 = make_stage(
            &d3.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: wheel_len,
                max_expanded_bytes: 10,
                max_member_bytes: 4,
                max_member_count: 2,
            },
        );
        assert_eq!(
            s3.wheel(&wheel_two).unwrap_err(),
            "archive member exceeds size limit"
        );

        // Negative control 4: member count cap breached by 1 member (2 > 1).
        let d4 = TempStageDir::new("wheel-over-count");
        let mut s4 = make_stage(
            &d4.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: wheel_len,
                max_expanded_bytes: 10,
                max_member_bytes: 5,
                max_member_count: 1,
            },
        );
        assert_eq!(
            s4.wheel(&wheel_two).unwrap_err(),
            "archive exceeds member count limit"
        );
    }

    #[test]
    fn sdist_enforces_input_gzip_expanded_member_size_and_member_count_caps() {
        let (sdist_two, tar_len) = build_test_sdist(&[("a.txt", b"12345"), ("b.txt", b"67890")]);
        let gz_len = sdist_two.len() as u64;
        let tar_len_u64 = tar_len as u64;

        // Positive exact-boundary control.
        let ok_dir = TempStageDir::new("sdist-ok");
        let mut ok_stage = make_stage(
            &ok_dir.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: gz_len,
                max_expanded_bytes: tar_len_u64,
                max_member_bytes: 5,
                max_member_count: 2,
            },
        );
        ok_stage.sdist(&sdist_two).unwrap();
        assert_eq!(ok_stage.extracted_bytes, 10);
        assert_eq!(ok_stage.member_count, 2);

        // Negative control 1: compressed input cap breached by 1 byte.
        let d1 = TempStageDir::new("sdist-over-input");
        let mut s1 = make_stage(
            &d1.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: gz_len - 1,
                max_expanded_bytes: tar_len_u64,
                max_member_bytes: 5,
                max_member_count: 2,
            },
        );
        assert_eq!(s1.sdist(&sdist_two).unwrap_err(), "input exceeds size limit");

        // Negative control 2: gzip decompressed size cap breached by 1 byte.
        let d2 = TempStageDir::new("sdist-over-expanded");
        let mut s2 = make_stage(
            &d2.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: gz_len,
                max_expanded_bytes: tar_len_u64 - 1,
                max_member_bytes: 5,
                max_member_count: 2,
            },
        );
        assert_eq!(
            s2.sdist(&sdist_two).unwrap_err(),
            "archive exceeds expanded size limit"
        );

        // Negative control 3: highly compressible payload (64 KiB of zeroes -> tiny gzip)
        // is halted fail-closed at the bounded gzip expansion cap.
        let zeroes = vec![0_u8; 64 * 1024];
        let (bomb_gz, _) = build_test_sdist(&[("zeros.bin", &zeroes)]);
        assert!((bomb_gz.len() as u64) < 1024);
        let d_bomb = TempStageDir::new("sdist-gzip-bomb");
        let mut s_bomb = make_stage(
            &d_bomb.0,
            &["zeros.bin"],
            ArchiveLimits {
                max_input_bytes: 4096,
                max_expanded_bytes: 8192,
                max_member_bytes: 8192,
                max_member_count: 4,
            },
        );
        assert_eq!(
            s_bomb.sdist(&bomb_gz).unwrap_err(),
            "archive exceeds expanded size limit"
        );

        // Negative control 4: individual member size cap breached by 1 byte.
        let d3 = TempStageDir::new("sdist-over-member");
        let mut s3 = make_stage(
            &d3.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: gz_len,
                max_expanded_bytes: tar_len_u64,
                max_member_bytes: 4,
                max_member_count: 2,
            },
        );
        assert_eq!(
            s3.sdist(&sdist_two).unwrap_err(),
            "archive member exceeds size limit"
        );

        // Negative control 5: member count cap breached by 1 member.
        let d4 = TempStageDir::new("sdist-over-count");
        let mut s4 = make_stage(
            &d4.0,
            &["a.txt", "b.txt"],
            ArchiveLimits {
                max_input_bytes: gz_len,
                max_expanded_bytes: tar_len_u64,
                max_member_bytes: 5,
                max_member_count: 1,
            },
        );
        assert_eq!(
            s4.sdist(&sdist_two).unwrap_err(),
            "archive exceeds member count limit"
        );
    }
}
