//! Where `make release-verify` writes its receipt, and how a new run clears an older one.
//! The bootstrap compiles this with plain rustc, so it uses the standard library only.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub const RECEIPT_FILE: &str = "release-verify.json";
pub const SIDECAR_FILE: &str = "release-verify.sha256";
pub const DEFAULT_OUT_DIR: &str = "target/release-verify";

pub fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

pub fn resolve_out_dir(
    cli: Option<&str>,
    out_dir: Option<&str>,
    devbox_out_dir: Option<&str>,
    devbox_data_out: Option<&str>,
) -> PathBuf {
    for candidate in [cli, out_dir, devbox_out_dir, devbox_data_out] {
        if let Some(dir) = non_empty(candidate) {
            return PathBuf::from(dir);
        }
    }
    PathBuf::from(DEFAULT_OUT_DIR)
}

pub fn out_dir_from_env(cli: Option<&str>) -> PathBuf {
    let var = |name| std::env::var(name).ok();
    resolve_out_dir(
        cli,
        var("OUT_DIR").as_deref(),
        var("DEVBOX_OUT_DIR").as_deref(),
        var("DEVBOX_DATA_OUT").as_deref(),
    )
}

/// Remove an earlier run's receipt before anything can stop this run, so that a run
/// which writes no receipt leaves none behind.
pub fn remove_old_receipt(out_dir: &Path) -> Result<(), String> {
    for name in [RECEIPT_FILE, SIDECAR_FILE] {
        let path = out_dir.join(name);
        match fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => {
                return Err(format!("remove the earlier {}: {e}", path.display()));
            }
            _ => {}
        }
    }
    Ok(())
}
