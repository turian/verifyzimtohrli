//! Stage only listed, regular files from a pinned distribution for holdout bundle.
mod archive_end;

use archive_end::{Result, UNREADABLE, WheelRules, read_bounded, read_sdist, wheel_members};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use verifyzimtohrli::hex::to_hex;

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
const ACCEPTED_VERSIONS: [&str; 10] = [
    "0.9.0",
    "0.9.1",
    "0.9.2",
    "0.9.3",
    "0.9.4",
    "0.9.5",
    "0.9.6",
    "0.9.7",
    "0.9.9",
    env!("CARGO_PKG_VERSION"),
];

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
    if pin != OsStr::new(&to_hex(Sha256::digest(&bytes))) {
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
        let (mut archive, members) = wheel_members(
            raw,
            &WheelRules {
                max_members: self.limits.max_member_count,
                max_member_bytes: self.limits.max_member_bytes,
                max_expanded_bytes: self.limits.max_expanded_bytes,
                streamed: false,
            },
        )?;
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
        // The length check comes first so that a short archive cannot make us panic. The decoder
        // below also refuses the three wrong bytes, so there only the refusal message can differ.
        if raw.len() < 10 || raw[0] != 0x1f || raw[1] != 0x8b || raw[2] != 0x08 {
            return Err(UNREADABLE);
        }
        if raw[3] != 0 {
            return Err("invalid gzip header");
        }
        let limit = self.limits.max_expanded_bytes;
        read_sdist(raw, limit, &mut |name, directory, size, mut data| {
            self.member(name, directory, size, &mut data)
        })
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
    use super::archive_end::{
        TarEntry, central_header_values, check_directory_count, check_end_records,
        check_extra_fields, check_tar, local_header_sizes, read_entries, u16_le, u32_le,
    };
    use super::*;
    use flate2::bufread::GzDecoder;
    use std::io::Cursor;
    use zip::ZipArchive;

    #[test]
    fn accepted_versions_and_archive_names_are_pinned() {
        assert_eq!(
            ACCEPTED_VERSIONS,
            [
                "0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.9", "0.9.10"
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

        // The version that the ZIP64 record needs.
        for version in [44, 46] {
            let mut other = z64.clone();
            other[14] = version;
            assert!(!check_end_records(&other, 300, 200, 100, 3));
        }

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
        let pin = to_hex(Sha256::digest(&payload));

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
        zip64[14] = 45;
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

    /// One `ustar` entry. `edit` changes the header before we compute its checksum.
    fn tar_entry(name: &str, kind: u8, body: &[u8], edit: &dyn Fn(&mut [u8])) -> Vec<u8> {
        let mut header = tar::Header::new_ustar();
        let bytes = header.as_mut_bytes();
        bytes[..name.len()].copy_from_slice(name.as_bytes());
        bytes[156] = kind;
        header.set_mode(0o644);
        header.set_size(body.len() as u64);
        edit(header.as_mut_bytes());
        header.set_cksum();
        let mut out = header.as_bytes().to_vec();
        out.extend_from_slice(body);
        out.resize(out.len().next_multiple_of(512), 0);
        out
    }

    fn sdist_names(tar: &[u8], header: flate2::GzBuilder) -> Result<Vec<String>> {
        let mut gzip = header.write(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut gzip, tar).unwrap();
        let mut names = Vec::new();
        read_sdist(&gzip.finish().unwrap(), 1 << 20, &mut |name, _, _, _| {
            names.push(name.to_owned());
            Ok(())
        })?;
        Ok(names)
    }

    #[test]
    fn source_archives_are_read_as_tar_tools_read_them() {
        type Edit = fn(&mut [u8]);
        let same: Edit = |_| {};
        let read = |tar: &[u8]| sdist_names(tar, flate2::GzBuilder::new());
        let file = || tar_entry("p/a", b'0', b"ab", &same);
        let gnu: Edit = |h| h[257..265].copy_from_slice(b"ustar  \0");
        let old: Edit = |h| {
            h[257..500].fill(0);
            h[329..345].copy_from_slice(b"0000000\x000000000\0");
        };
        let end = vec![0; 1024];
        let pax = b"9 size=2\n12 path=p/b\n14 mtime=-1.5\n15 uid=2500000\n14 uname=zo\xc3\xab\n";
        let named = |names: &[&str]| Ok(names.iter().map(|name| (*name).to_owned()).collect());
        for (tar, names) in [
            ([tar_entry("x", b'x', pax, &same), file(), end.clone()].concat(), named(&["p/b"])),
            ([tar_entry("L", b'L', b"p/long\0", &gnu), file(), end].concat(), named(&["p/long"])),
            // Common tools also write a directory, the oldest form and no end block.
            (tar_entry("p/", b'5', b"", &same), named(&["p/"])),
            (tar_entry("p/a", 0, b"ab", &old), named(&["p/a"])),
        ] {
            assert_eq!(read(&tar), names);
        }

        let member = "invalid tar member";
        let mut hidden = file();
        hidden[512 + 2] = b'x';
        let long = || tar_entry("L", b'L', b"p/long\0", &gnu);
        let named_long = |body: &[u8]| tar_entry("L", b'L', body, &gnu);
        let extended = |body: &[u8]| tar_entry("x", b'x', body, &same);
        let long_time = format!("43 mtime=1.{}\n", "7".repeat(31)).into_bytes();
        let long_user = format!("75 uname={}\n", "u".repeat(65)).into_bytes();
        assert_eq!((long_time.len(), long_user.len()), (43, 75));
        for (label, tar, reason) in [
            ("bytes after a file", hidden, "trailing tar data"),
            ("two forms of a long name", [extended(b"12 path=p/b\n"), long(), file()].concat(), member),
            ("the other order", [long(), extended(b"12 path=p/b\n"), file()].concat(), member),
            ("a repeated field", [extended(b"9 size=2\n9 size=2\n"), file()].concat(), member),
            ("an unknown field", [extended(b"14 comment=ab\n"), file()].concat(), member),
            ("another length", [extended(b"9 size=1\n"), file()].concat(), member),
            ("a cut field", [extended(b"9 size=2"), file()].concat(), member),
            ("a header for no entry", [file(), extended(b"9 size=2\n")].concat(), member),
            ("bytes after a long name", [tar_entry("L", b'L', b"p\0b", &gnu), file()].concat(), member),
            ("a user number with a sign", [extended(b"10 uid=+5\n"), file()].concat(), member),
            ("a time in words", [extended(b"13 mtime=now\n"), file()].concat(), member),
            ("a long time", [extended(&long_time), file()].concat(), member),
            ("a long user name", [extended(&long_user), file()].concat(), member),
            ("a signed length", [extended(b"+13 path=p/b\n"), file()].concat(), member),
            ("two NULs after a long name", [named_long(b"p/b\0\0"), file()].concat(), member),
            ("no NUL after a long name", [named_long(b"p/b"), file()].concat(), member),
            ("a prefix in the GNU form", tar_entry("p/a", b'0', b"", &|h| { gnu(h); h[345] = b'p' }), member),
            ("a prefix in the oldest form", tar_entry("p/a", b'0', b"", &|h| { old(h); h[345] = b'p' }), member),
            ("a device number", tar_entry("p/a", b'0', b"", &|h| h[335] = b'1'), member),
            ("a huge binary number", tar_entry("p/a", b'0', b"", &|h| h[108..116].copy_from_slice(&[0x80, 0, 1, 0, 0, 0, 0, 0])), member),
            ("a directory with contents", tar_entry("p", b'5', b"ab", &same), member),
            ("bytes after the name", tar_entry("p/a", b'0', b"", &|h| h[99] = b'x'), member),
            ("bytes after the user", tar_entry("p/a", b'0', b"", &|h| h[296] = b'x'), member),
            ("a link name on a file", tar_entry("p/a", b'0', b"", &|h| h[157] = b'x'), member),
            ("a header tail", tar_entry("p/a", b'0', b"", &|h| h[511] = b'x'), member),
            ("a tail before a field", tar_entry("x", b'x', b"9 size=2\n", &|h| h[511] = 1), member),
            ("text in a number", tar_entry("p/a", b'0', b"", &|h| h[104] = b'x'), member),
            ("a sign in a length", tar_entry("p/a", b'0', b"", &|h| h[124] = b'+'), member),
            ("a length after a NUL", tar_entry("p/a", b'0', b"", &|h| h[124] = 0), member),
            ("an unknown form", tar_entry("p/a", b'0', b"", &|h| h[257] = b'x'), member),
        ] {
            assert_eq!(read(&tar), Err(reason), "{label}");
            // Our own reader refuses it before the crate sees it.
            assert_eq!(check_tar(&tar).err(), Some(reason), "{label}");
        }
        // Every way to name an entry follows the same rule.
        for name in ["", "/p", "p//b", "./p", "p/.", "p/../b", "p\\b", "p\nb", "p\tb", "p\u{85}b", "p/"] {
            let length = (name.len() + 7..).find(|n| *n == name.len() + 7 + n.to_string().len());
            let path = format!("{} path={name}\n", length.unwrap());
            for tar in [
                tar_entry(name, b'0', b"", &gnu),
                [extended(path.as_bytes()), file()].concat(),
                [named_long(format!("{name}\0").as_bytes()), file()].concat(),
            ] {
                assert_eq!(read(&tar), Err("invalid member path"), "{name:?}");
            }
        }
        let prefixed = |prefix: u8| tar_entry("a", b'0', b"", &move |h| h[345] = prefix);
        assert_eq!(read(&prefixed(b'p')), named(&["p/a"]));
        assert_eq!(read(&prefixed(b'.')), Err("invalid member path"));

        // Tools disagree about which entry of one name counts.
        for (name, kind) in [("p/a", b'0'), ("p/a", b'5'), ("p/a/", b'5')] {
            let twice = [file(), tar_entry(name, kind, b"", &same)].concat();
            assert_eq!(read(&twice), Err("duplicate member"));
        }

        // The crate must see exactly the entries that we saw.
        let tar = [file(), tar_entry("p/b", b'0', b"cd", &same)].concat();
        let seen = check_tar(&tar).unwrap();
        let compare = |seen: Vec<TarEntry>| read_entries(&tar, seen, &mut |_, _, _, _| Ok(()));
        assert_eq!(compare(seen.clone()), Ok(()));
        let changes: [fn(&mut Vec<TarEntry>); 6] = [
            |seen| seen[1].name.push('b'),
            |seen| seen[1].size -= 1,
            |seen| seen[1].start -= 512,
            |seen| seen[1].directory = true,
            |seen| drop(seen.pop()),
            |seen| seen.push(seen[1].clone()),
        ];
        for change in changes {
            let mut changed = seen.clone();
            change(&mut changed);
            assert_eq!(compare(changed), Err(member));
        }
        for (header, accepted) in [
            (flate2::GzBuilder::new().filename("p.tar"), true),
            (flate2::GzBuilder::new().filename("p q"), false),
            (flate2::GzBuilder::new().comment("p"), false),
            (flate2::GzBuilder::new().extra("p"), false),
        ] {
            let seen = sdist_names(&file(), header);
            assert_eq!(seen, if accepted { named(&["p/a"]) } else { Err("invalid gzip header") });
        }
    }

    fn small_wheel(streamed: bool) -> WheelRules {
        WheelRules {
            max_members: 10,
            max_member_bytes: 1 << 20,
            max_expanded_bytes: 1 << 20,
            streamed,
        }
    }

    #[test]
    fn source_archive_header_fields_hold_defined_values() {
        let member = Err("invalid tar member");
        let edited = |at: usize, value: &'static [u8]| {
            check_tar(&tar_entry("p/a", b'0', b"", &|h| h[at..at + value.len()].copy_from_slice(value)))
                .map(|_| ())
        };
        for (at, value, expected) in [
            (100, b"000644 \0".as_slice(), Ok(())),
            (100, b"0000644 ", Ok(())),
            (100, b"644     ", Ok(())),
            (100, b"000644\0 ", Ok(())),
            (100, b"644 \0\0\0\0", Ok(())),
            (100, b"644 \0 \0 ", member),
            (100, b"644\0\0 \0\0", member),
            (108, b"\0\0\0\0\0\0\0\0", Ok(())),
            (108, b"\0 \0 \0 \0 ", member),
            (108, b" \0\0\0\0\0\0\0", member),
            (100, b"        ", member),
            (108, b"        ", member),
            (116, b"        ", member),
            (136, b"            ", member),
            (329, b"000000 \0", Ok(())),
            (337, b"        ", member),
            (329, b"0 0\x000 0\0", member),
            (337, b"0000001\0", member),
        ] {
            assert_eq!(edited(at, value), expected, "{at} {value:?}");
        }
        for (kind, body) in [(b'x', b"9 size=0\n".as_slice()), (b'L', b"p/b\0")] {
            let linked = tar_entry("x", kind, body, &|h| h[157] = b'x');
            let tar = [linked, tar_entry("p/a", b'0', b"", &|_| {})].concat();
            assert_eq!(check_tar(&tar).map(|_| ()), member);
        }

        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut gzip, &tar_entry("p/a", b'0', b"", &|_| {})).unwrap();
        let packed = gzip.finish().unwrap();
        let read = |raw: &[u8]| read_sdist(raw, 1 << 20, &mut |_, _, _, _| Ok(()));
        for (at, byte, accepted) in [
            (3, 0x01, false),
            (8, 0, true),
            (8, 2, true),
            (8, 4, true),
            (8, 1, false),
            (9, 13, true),
            (9, 19, true),
            (9, 255, true),
            (9, 14, false),
            (9, 18, false),
            (9, 20, false),
        ] {
            let mut changed = packed.clone();
            changed[at] = byte;
            let expected = if accepted { Ok(()) } else { Err("invalid gzip header") };
            assert_eq!(read(&changed), expected, "gzip byte {at} = {byte}");
        }
        // A valid checksum of the gzip header itself.
        let mut checked = packed.clone();
        checked[3] = 0x02;
        let mut sum = flate2::Crc::new();
        sum.update(&checked[..10]);
        let sum = sum.sum().to_le_bytes();
        checked.splice(10..10, [sum[0], sum[1]]);
        assert_eq!(read(&checked), Err("invalid gzip header"));
    }

    #[test]
    fn wheel_versions_and_flags_hold_defined_values() {
        let plain = build_test_wheel(&[("a.txt", b"12345")]);
        let central = plain.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        for (local, directory, accepted) in [
            (10, 10, true),
            (20, 20, true),
            (45, 45, true),
            (46, 46, false),
            (30, 30, false),
            (255, 255, false),
            (0, 0, false),
            (20, 45, false),
            (256 + 20, 256 + 20, false),
        ] {
            let mut wheel = plain.clone();
            wheel[4..6].copy_from_slice(&u16::to_le_bytes(local));
            wheel[central + 6..central + 8].copy_from_slice(&u16::to_le_bytes(directory));
            for streamed in [false, true] {
                let expected = if accepted { Ok(()) } else { Err("invalid ZIP member") };
                let checked = wheel_members(&wheel, &small_wheel(streamed)).map(|_| ());
                assert_eq!(checked, expected, "{local} {directory}");
            }
        }
        // Each flag bit, in both headers. The Deflate level and UTF-8 names pass. A streamed
        // wheel may also have a descriptor, which this one lacks.
        for bit in 0..16 {
            let mut wheel = plain.clone();
            for at in [6, central + 8] {
                let flags = u16_le(&wheel, at).unwrap() | 1 << bit;
                wheel[at..at + 2].copy_from_slice(&flags.to_le_bytes());
            }
            for streamed in [false, true] {
                let expected = match bit {
                    1 | 2 | 11 => Ok(()),
                    3 if streamed => Err("invalid ZIP member"),
                    _ => Err("invalid ZIP archive"),
                };
                let checked = wheel_members(&wheel, &small_wheel(streamed)).map(|_| ());
                assert_eq!(checked, expected, "flag bit {bit}");
            }
        }
    }

    #[test]
    fn wheels_from_streaming_tools_pass_only_where_we_allow_them() {
        use std::io::Write;
        let check = |wheel: &[u8], streamed| wheel_members(wheel, &small_wheel(streamed)).map(|_| ());
        let options = zip::write::SimpleFileOptions::default();
        let write = |large| {
            let mut zip = zip::ZipWriter::new_stream(Vec::new());
            for (name, data) in [("a.txt", &b"12345"[..]), ("b.txt", b"")] {
                zip.start_file(name, options.large_file(large)).unwrap();
                zip.write_all(data).unwrap();
            }
            zip.finish().unwrap().into_inner()
        };
        // Python also marks the local sizes when it writes 64-bit ones.
        let mut large = write(true);
        for at in 0..large.len() - 4 {
            if large[at..].starts_with(b"PK\x03\x04") {
                large[at + 18..at + 26].fill(0xff);
            }
        }
        for wheel in [write(false), large] {
            check(&wheel, true).unwrap();
            assert!(check(&wheel, false).is_err());
        }
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file("a.txt", options.large_file(true)).unwrap();
        zip.write_all(b"12345").unwrap();
        let marked = zip.finish().unwrap().into_inner();
        check(&marked, true).unwrap();
        // Older Python versions repeat small sizes in the 64-bit field.
        let mut repeated = marked.clone();
        let sizes = 30 + 5 + 4;
        let (uncomp, comp) = (sizes..sizes + 4, sizes + 8..sizes + 12);
        repeated.copy_within(comp, 18);
        repeated.copy_within(uncomp, 22);
        check(&repeated, true).unwrap();
        repeated[sizes] ^= 1;
        assert_eq!(check(&repeated, true), Err("invalid ZIP member"));

        // A descriptor that contradicts the directory leaves bytes that we cannot explain.
        let mut wrong = write(false);
        let at = wrong.windows(4).position(|w| w == b"PK\x07\x08").unwrap();
        wrong[at + 4] ^= 1;
        assert_eq!(check(&wrong, true), Err("invalid ZIP member"));

        let plain = build_test_wheel(&[("a.txt", b"12345"), ("b.txt", b"")]);
        check(&plain, true).unwrap();
        let mut renamed = plain.clone();
        let at = renamed.windows(5).position(|w| w == b"a.txt").unwrap();
        renamed[at] = b'c';
        assert_eq!(check(&renamed, true), Err("invalid ZIP member"));
        for name in ["/a", "p//b", "./a", "p/..", "a\\b", "a\tb"] {
            let wheel = build_test_wheel(&[(name, b"12345")]);
            assert_eq!(check(&wheel, true), Err("invalid member path"), "{name:?}");
        }
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file("a", options).unwrap();
        zip.add_directory("a/", options).unwrap();
        let twice = zip.finish().unwrap().into_inner();
        assert_eq!(check(&twice, true), Err("duplicate member"));
        // A stored member that declares another length.
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let stored = options.compression_method(zip::CompressionMethod::Stored);
        zip.start_file("a.txt", stored).unwrap();
        zip.write_all(b"12345").unwrap();
        let mut wrong = zip.finish().unwrap().into_inner();
        check(&wrong, true).unwrap();
        let central = wrong.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        (wrong[22], wrong[central + 24]) = (6, 6);
        assert_eq!(check(&wrong, true), Err("invalid ZIP member"));
        // Bytes between the last member and the directory, whose offset we correct.
        let end = plain.len() - 22;
        let start = u32_le(&plain, end + 16).unwrap() as usize;
        let mut gap = [&plain[..start], b"gap", &plain[start..]].concat();
        let offset = u32::try_from(start + 3).unwrap().to_le_bytes();
        gap[end + 3 + 16..end + 3 + 20].copy_from_slice(&offset);
        assert_eq!(check(&gap, true), Err("invalid ZIP archive"));
        let mut commented = plain.clone();
        commented[start + 32] = 1;
        commented.insert(start + 46 + 5, b'x');
        let size = u32_le(&plain, end + 12).unwrap() + 1;
        commented[end + 1 + 12..end + 1 + 16].copy_from_slice(&size.to_le_bytes());
        assert_eq!(check(&commented, true), Err("invalid ZIP member"));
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
e7448cdc256da75b9e0d8746c4b9a5eeb7db6e8ccbce02ba0f8aa6a3af5469c1  torchzimtohrli-0.9.7.tar.gz
cdb29624c662ac855965aa4637c3a97806c1bd08f94a3136cf6ce3dc3f96185e  torchzimtohrli-0.9.9-py3-none-any.whl
276383b2124b716f619b105c3cb24a72e786c785ba06f3d2b7c69fbc90d3d25b  torchzimtohrli-0.9.9.tar.gz
ddfa1795d84531a0887aa6d72ebb44aa0a369d5dfce6f0ebc6bc343328ccd9c5  torchzimtohrli-0.9.10-py3-none-any.whl
400a99c1c9949ac967cae8386b94cf635fab97e6be8c7783f1e1202ab4bd9e06  torchzimtohrli-0.9.10.tar.gz";

    // candidate.yml downloads these files. Rejecting one would block a release.
    #[test]
    #[ignore = "needs PUBLISHED_ARCHIVES, a directory holding every published archive"]
    fn every_published_archive_passes() {
        let dir = PathBuf::from(std::env::var_os("PUBLISHED_ARCHIVES").unwrap());
        for line in PUBLISHED.lines() {
            let (pin, name) = line.split_once("  ").unwrap();
            let raw = fs::read(dir.join(name)).unwrap();
            assert_eq!(to_hex(Sha256::digest(&raw)), pin, "{name}");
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
