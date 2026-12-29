//! Files mounted for the candidate. Candidate build code runs on the same host as
//! these files, so we recheck them just before mounting them.
use sha2::{Digest, Sha256};
use std::{fs, io, path::Path};
use verifyzimtohrli::hex::to_hex;

/// The ODAQ scorer script and its SHA-256, from the `input-observers` checkout that
/// `reference.yml` pins independently of the wheel producer.
pub const ODAQ: (&str, &str) = (
    "input-observers/benchmarks/odaq.py",
    "c91f355f4e8a492ec57762c69f2db52bfef8220fd58cdbe1f517770719bed4a0",
);

/// The listed path is literal. A directory, or a link anywhere on the way to the file,
/// is refused. A pinned file must also still hold the bytes of its pinned revision.
pub fn check_file(path: &Path, pin: Option<&str>) -> io::Result<()> {
    if path.canonicalize()? != path || !path.is_file() {
        return Err(io::Error::other("is not a plain file at its listed path"));
    }
    if let Some(pin) = pin
        && to_hex(Sha256::digest(fs::read(path)?)) != pin
    {
        return Err(io::Error::other("differs from its pinned revision"));
    }
    Ok(())
}
