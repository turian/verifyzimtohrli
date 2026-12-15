//! Stage only listed, regular files from a pinned distribution for holdout bundle.
use flate2::read::GzDecoder;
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
        let mut next = archive.central_directory_start();
        for index in 0..archive.len() {
            let mut file = archive.by_index(index).map_err(|_| UNREADABLE)?;
            // zip 6 indexes by name and replaces earlier duplicates. Check that
            // the retained headers cover the directory from its first byte.
            if file.central_header_start() != next {
                return Err("duplicate member");
            }
            next += 46
                + (file.name_raw().len()
                    + file.extra_data().unwrap_or_default().len()
                    + file.comment().len()) as u64;

            let directory = file.name().ends_with('/');
            let kind = (file.get_metadata().external_attributes >> 16) & 0o170000;
            let expected = if directory { 0o040000 } else { 0o100000 };
            if file.name_raw().contains(&0) || (kind != 0 && kind != expected) {
                return Err("invalid ZIP member");
            }
            // by_index locates the data using the local lengths, but does not
            // compare the local name to the name in the central directory.
            let local = raw.get(file.header_start() as usize..).ok_or(UNREADABLE)?;
            let name = file.name_raw();
            if local.get(26..28) != Some(&(name.len() as u16).to_le_bytes()[..])
                || local.get(30..30 + name.len()) != Some(name)
            {
                return Err(if directory {
                    "invalid ZIP directory"
                } else {
                    UNREADABLE
                });
            }
            self.member(&file.name().to_owned(), directory, file.size(), &mut file)?;
        }
        Ok(())
    }

    fn sdist(&mut self, raw: &[u8]) -> Result<()> {
        let mut archive = tar::Archive::new(GzDecoder::new(raw));
        for entry in archive.entries().map_err(|_| UNREADABLE)? {
            let mut entry = entry.map_err(|_| UNREADABLE)?;
            let kind = entry.header().entry_type();
            if !kind.is_dir() && !kind.is_file() {
                return Err("invalid tar member");
            }
            let path = entry.path_bytes().into_owned();
            let name = std::str::from_utf8(&path).map_err(|_| UNREADABLE)?;
            self.member(name, kind.is_dir(), entry.size(), &mut entry)?;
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
