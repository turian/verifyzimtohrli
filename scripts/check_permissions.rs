//! Stage only listed, regular files from a pinned distribution for holdout bundle.
use flate2::read::MultiGzDecoder;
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
const PREFIX: &str = "torchzimtohrli-0.9.0/";
type Result<T> = std::result::Result<T, &'static str>;

fn pinned(path: &Path, pin: &OsStr) -> Result<Vec<u8>> {
    if !path.symlink_metadata().map_err(|_| UNREADABLE)?.is_file() {
        return Err("expected a regular input");
    }
    let bytes = fs::read(path).map_err(|_| UNREADABLE)?;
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
    prefix: &'static str,
    allowed: HashSet<String>,
    seen: HashSet<String>,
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
        if !self.allowed.contains(name) {
            return Err("unlisted member");
        }
        // Never extract archive permissions or follow archive link targets.
        let path = self
            .root
            .join(name.strip_prefix(self.prefix).ok_or("unlisted member")?);
        fs::create_dir_all(path.parent().ok_or(UNREADABLE)?).map_err(|_| UNREADABLE)?;
        let mut out = File::create_new(path).map_err(|_| UNREADABLE)?;
        if io::copy(data, &mut out).map_err(|_| UNREADABLE)? != size {
            return Err(UNREADABLE);
        }
        Ok(())
    }

    fn wheel(&mut self, raw: &[u8]) -> Result<()> {
        let mut archive = ZipArchive::new(Cursor::new(raw)).map_err(|_| UNREADABLE)?;
        if archive.offset() != 0 {
            return Err("invalid ZIP archive");
        }
        let dir_start = archive.central_directory_start();
        let mut next = dir_start;
        for index in 0..archive.len() {
            let mut file = archive.by_index(index).map_err(|_| UNREADABLE)?;
            // zip 6 indexes by name and replaces earlier duplicates. Check that
            // the retained headers cover the directory from its first byte.
            if file.central_header_start() != next {
                return Err("duplicate member");
            }
            next = next
                .checked_add(
                    46 + (file.name_raw().len()
                        + file.extra_data().unwrap_or_default().len()
                        + file.comment().len()) as u64,
                )
                .ok_or(UNREADABLE)?;

            let raw_name = file.name_raw().to_vec();
            let name = std::str::from_utf8(&raw_name).map_err(|_| "invalid ZIP member")?;
            let directory = name.ends_with('/');
            let external = file.get_metadata().external_attributes;
            let kind = (external >> 16) & 0o170000;
            let expected = if directory { 0o040000 } else { 0o100000 };
            if name != file.name()
                || raw_name.contains(&0)
                || (kind != 0 && kind != expected)
                || (!directory && (external & 0x10) != 0)
            {
                return Err("invalid ZIP member");
            }
            // by_index locates the data using the local lengths, but does not
            // compare the local name to the name in the central directory.
            let local = raw
                .get(usize::try_from(file.header_start()).map_err(|_| UNREADABLE)?..)
                .ok_or(UNREADABLE)?;
            let name_len = u16::try_from(raw_name.len()).map_err(|_| "invalid ZIP member")?;
            if local.get(26..28) != Some(&name_len.to_le_bytes()[..])
                || local.get(30..30 + raw_name.len()) != Some(raw_name.as_slice())
            {
                return Err(if directory {
                    "invalid ZIP directory"
                } else {
                    UNREADABLE
                });
            }
            self.member(name, directory, file.size(), &mut file)?;
        }
        let cd_size = next.checked_sub(dir_start).ok_or(UNREADABLE)?;
        let tail = raw
            .get(usize::try_from(next).map_err(|_| UNREADABLE)?..)
            .ok_or(UNREADABLE)?;
        let eocd_len = 22usize
            .checked_add(archive.comment().len())
            .ok_or(UNREADABLE)?;
        let valid_eocd = if tail.starts_with(b"PK\x05\x06") && tail.len() == eocd_len {
            u32::from_le_bytes(tail[12..16].try_into().unwrap()) as u64 == cd_size
                && u32::from_le_bytes(tail[16..20].try_into().unwrap()) as u64 == dir_start
        } else if tail.starts_with(b"PK\x06\x06") && tail.len() >= 56 {
            usize::try_from(u64::from_le_bytes(tail[4..12].try_into().unwrap()))
                .ok()
                .filter(|&n| n >= 44)
                .and_then(|n| 12usize.checked_add(n))
                .and_then(|loc| Some((loc, loc.checked_add(20)?)))
                .and_then(|(loc, eocd)| Some((loc, eocd, eocd.checked_add(eocd_len)?)))
                .is_some_and(|(loc, eocd, total)| {
                    tail.len() == total
                        && tail.get(loc..loc + 4) == Some(b"PK\x06\x07".as_slice())
                        && tail.get(eocd..eocd + 4) == Some(b"PK\x05\x06".as_slice())
                        && u64::from_le_bytes(tail[40..48].try_into().unwrap()) == cd_size
                        && u64::from_le_bytes(tail[48..56].try_into().unwrap()) == dir_start
                })
        } else {
            false
        };
        if !valid_eocd {
            return Err("invalid ZIP archive");
        }
        Ok(())
    }

    fn sdist(&mut self, raw: &[u8]) -> Result<()> {
        let mut tar_bytes = Vec::new();
        MultiGzDecoder::new(raw)
            .read_to_end(&mut tar_bytes)
            .map_err(|_| UNREADABLE)?;
        let mut archive = tar::Archive::new(tar_bytes.as_slice());
        let mut end = 0u64;
        for entry in archive.entries().map_err(|_| UNREADABLE)? {
            let mut entry = entry.map_err(|_| UNREADABLE)?;
            let kind = entry.header().entry_type();
            if !kind.is_dir() && !kind.is_file() {
                return Err("invalid tar member");
            }
            let next = entry
                .raw_file_position()
                .checked_add(entry.size().checked_next_multiple_of(512).ok_or(UNREADABLE)?)
                .ok_or(UNREADABLE)?;
            let path = entry.path_bytes().into_owned();
            let name = std::str::from_utf8(&path).map_err(|_| UNREADABLE)?;
            self.member(name, kind.is_dir(), entry.size(), &mut entry)?;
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

fn check() -> Result<&'static str> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checker, archive, archive_pin, inventory, inventory_pin] = args.as_slice() else {
        return Err(UNREADABLE);
    };
    let archive = Path::new(archive);
    let (destination, prefix) = match archive.file_name().and_then(OsStr::to_str) {
        Some("torchzimtohrli-0.9.0-py3-none-any.whl") => ("wheel", ""),
        Some("torchzimtohrli-0.9.0.tar.gz") => ("sdist", PREFIX),
        _ => return Err("unexpected distribution name"),
    };
    let raw = pinned(archive, archive_pin)?;
    let list: Inventory = serde_json::from_slice(&pinned(Path::new(inventory), inventory_pin)?)
        .map_err(|_| UNREADABLE)?;
    let allowed = list
        .files
        .iter()
        .map(|item| format!("{prefix}{}", item.path))
        .collect();
    let work = Private::new()?;
    let mut stage = Stage {
        root: &work.0,
        prefix,
        allowed,
        seen: HashSet::new(),
    };
    if destination == "wheel" {
        stage.wheel(&raw)?;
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
