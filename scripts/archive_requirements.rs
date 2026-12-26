//! Check the candidate's embedded requirements and GPU declaration after
//! authenticating each archive. The separate permissions check covers the
//! full inventory and extraction rules. Never extract files here.
use std::io::{Cursor, Read};

const CAPABILITIES: &[u8] = include_bytes!("gpu_sweep/manifest.json");
const EIGHT_KERNELS: &[u8] = include_bytes!("gpu_sweep/manifest-eight-kernels.json");
const SEVEN_KERNELS: &[u8] = include_bytes!("gpu_sweep/manifest-seven-kernels.json");
const SIX_KERNELS: &[u8] = include_bytes!("gpu_sweep/manifest-six-kernels.json");
const FOUR_KERNELS: &[u8] = include_bytes!("gpu_sweep/manifest-four-kernels.json");
const GRADIENT_KERNEL: &[u8] = b"__global__ void bank_adjoint(";
// The loader names the grid kernel that it takes from the alignment module.
const GRID_KERNEL: &[u8] = b"\"local_grid\"";
// It names the sum and repeat kernels that it takes from the similarity module.
const SUM_KERNEL: &[u8] = b"\"trailing_sum\"";
const REPEAT_KERNEL: &[u8] = b"\"repeat_sum\"";

/// The reviewed declaration that this CUDA loader source requires.
pub(crate) fn declaration(loader: &[u8]) -> &'static [u8] {
    let has = |marker: &[u8]| loader.windows(marker.len()).any(|window| window == marker);
    if has(REPEAT_KERNEL) {
        CAPABILITIES
    } else if has(SUM_KERNEL) {
        EIGHT_KERNELS
    } else if has(GRID_KERNEL) {
        SEVEN_KERNELS
    } else if has(GRADIENT_KERNEL) {
        SIX_KERNELS
    } else {
        FOUR_KERNELS
    }
}
const INVALID: &str = "invalid candidate archive";
const LIMIT: u64 = 8 << 20;

const REQUIREMENTS: [&str; 3] = [
    "torch>=2.15 ; python_full_version >= '3.15'",
    "torch>=2.4.0 ; python_full_version < '3.15'",
    "torchmetrics>=1.9 ; extra == 'metrics'",
];

// Accept the pinned uv-build spellings. An extra requirement, a duplicate
// field or a declaration in the Markdown body cannot supply missing evidence.
fn metadata(bytes: &[u8], version: &str) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    let Some((headers, _)) = text.split_once("\n\n") else {
        return false;
    };
    let mut fields = Vec::new();
    let mut requirements = Vec::new();
    for line in headers.lines() {
        let Some((name, value)) = line.split_once(": ") else {
            return false;
        };
        if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return false;
        }
        match name.to_ascii_lowercase().as_str() {
            "name" | "version" | "requires-python" | "provides-extra" => {
                fields.push((name, value));
            }
            "requires-dist" => {
                requirements.push(value);
            }
            _ => (),
        }
    }
    fields.sort_unstable();
    requirements.sort_unstable();
    fields
        == [
            ("Name", "torchzimtohrli"),
            ("Provides-Extra", "metrics"),
            ("Requires-Python", ">=3.11, <3.16"),
            ("Version", version),
        ]
        && requirements == REQUIREMENTS
}

pub(crate) fn check(raw: &[u8], wheel: bool, version: &str) -> Result<(), &'static str> {
    let package = format!("torchzimtohrli-{version}");
    let (info, modules) = if wheel {
        (
            format!("{package}.dist-info/METADATA"),
            "torchzimtohrli".to_owned(),
        )
    } else {
        (
            format!("{package}/PKG-INFO"),
            format!("{package}/src/torchzimtohrli"),
        )
    };
    let manifest = format!("{modules}/gpu-capabilities.json");
    let loader = format!("{modules}/_cuda_fused.py");
    let mut saw_info = false;
    let mut declared = None;
    let mut required = None;
    let mut inspect = |name: &str, member: &mut dyn Read| {
        if name != info && name != manifest && name != loader {
            return Ok(());
        }
        let mut bytes = Vec::new();
        if member
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| INVALID)?
            > LIMIT as usize
        {
            return Err(INVALID);
        }
        if name == info {
            if saw_info || !metadata(&bytes, version) {
                return Err("incorrect embedded package requirements");
            }
            saw_info = true;
        } else if name == manifest {
            if declared.replace(bytes).is_some() {
                return Err("incorrect embedded GPU declaration");
            }
        } else if required.replace(declaration(&bytes)).is_some() {
            return Err(INVALID);
        }
        Ok(())
    };
    if wheel {
        let mut zip = zip::ZipArchive::new(Cursor::new(raw)).map_err(|_| INVALID)?;
        if zip.has_duplicate_names() || zip.offset() != 0 {
            return Err(INVALID);
        }
        for i in 0..zip.len() {
            let mut file = zip.by_index(i).map_err(|_| INVALID)?;
            let name = file.name().map_err(|_| INVALID)?.into_owned();
            if file.is_dir() {
                continue;
            }
            if !matches!(file.unix_mode().unwrap_or(0) & 0o170000, 0 | 0o100000) {
                return Err(INVALID);
            }
            inspect(&name, &mut file)?;
        }
    } else {
        let mut decoder = flate2::bufread::GzDecoder::new(raw);
        let mut bytes = Vec::new();
        if decoder
            .by_ref()
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| INVALID)?
            > LIMIT as usize
            || !decoder.into_inner().is_empty()
        {
            return Err(INVALID);
        }
        let mut tar = tar::Archive::new(bytes.as_slice());
        for file in tar.entries().map_err(|_| INVALID)? {
            let mut file = file.map_err(|_| INVALID)?;
            if file.header().entry_type().is_dir() {
                continue;
            }
            if !file.header().entry_type().is_file() {
                return Err(INVALID);
            }
            let path = file.path_bytes().into_owned();
            inspect(std::str::from_utf8(&path).map_err(|_| INVALID)?, &mut file)?;
        }
    }
    let (true, Some(declared), Some(required)) = (saw_info, declared, required) else {
        return Err("missing embedded release evidence");
    };
    if declared != required {
        return Err("incorrect embedded GPU declaration");
    }
    Ok(())
}
