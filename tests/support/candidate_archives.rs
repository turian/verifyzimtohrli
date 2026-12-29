//! Minimal ZIP and gzip/tar fixtures. Only include the members whose
//! contents the candidate and release readers check.
use sha2::{Digest, Sha256};
use std::{
    io::{Cursor, Write},
    path::Path,
};
use verifyzimtohrli::hex::to_hex;

pub fn write(
    root: &Path,
    name: &str,
    edit: impl FnOnce(&mut String, &mut Option<String>),
) -> String {
    write_with_loader(root, name, "__global__ void bank(", edit)
}

/// The C loops of the new candidate. Each file holds its own name, after the header of its system.
pub const LOOPS: [&str; 5] = [
    "_cpu_loops.c",
    "_cpu_loops-linux-aarch64.bin",
    "_cpu_loops-linux-x86_64.bin",
    "_cpu_loops-macos-arm64.bin",
    "_cpu_loops-windows-x86_64.bin",
];

/// The bytes of a stand-in file. A text that starts with a compiled file's name gets its header,
/// which also says where the text ends. A text that ends with "cut short" loses its last byte.
pub fn stand_in(text: &str) -> Vec<u8> {
    let header = |size: usize, fields: &[(usize, &[u8])]| {
        let mut bytes = vec![0; size];
        for (at, field) in fields {
            bytes[*at..at + field.len()].copy_from_slice(field);
        }
        bytes
    };
    let length = &(text.len() as u32).to_le_bytes();
    // The text stands for a table of one section.
    let elf = |processor| {
        header(64, &[
            (0, b"\x7fELF"), (18, &[processor, 0]), (40, &[64]), (58, &length[..2]), (60, &[1]),
        ])
    };
    let mut bytes = match LOOPS.iter().position(|file| text.starts_with(file)) {
        Some(1) => elf(0xb7),
        Some(2) => elf(0x3e),
        // One load command of 72 bytes, for a segment that follows it.
        Some(3) => header(104, &[
            (0, b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01"), (16, &[1]),
            (32, &[0x19]), (36, &[72]), (72, &[104]), (80, length),
        ]),
        // One section after the headers.
        Some(4) => header(128, &[
            (0, b"MZ"), (60, &[64]), (64, b"PE\0\0\x64\x86"), (70, &[1]), (104, length), (108, &[128]),
        ]),
        _ => vec![],
    };
    bytes.extend(text.as_bytes());
    if text.ends_with("cut short") {
        bytes.pop();
    }
    bytes
}

pub fn write_with_loader(
    root: &Path,
    name: &str,
    loader: &str,
    edit: impl FnOnce(&mut String, &mut Option<String>),
) -> String {
    let current = name.starts_with(concat!("torchzimtohrli-", env!("CARGO_PKG_VERSION")));
    let loops = LOOPS.map(|file| (file, file));
    write_with_loops(root, name, loader, if current { &loops } else { &[] }, edit)
}

/// `loops` names each file by its path below the package. A leading `/` puts it at the archive's root.
pub fn write_with_loops(
    root: &Path,
    name: &str,
    loader: &str,
    loops: &[(&str, &str)],
    edit: impl FnOnce(&mut String, &mut Option<String>),
) -> String {
    let version = name.strip_prefix("torchzimtohrli-").unwrap();
    let version = version
        .strip_suffix(".tar.gz")
        .or_else(|| version.strip_suffix("-py3-none-any.whl"))
        .unwrap();
    let mut metadata = format!(
        "Metadata-Version: 2.4
Name: torchzimtohrli
Version: {version}
Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'
Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'
Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'
Requires-Python: >=3.11, <3.16
Provides-Extra: metrics

# torchzimtohrli
"
    );
    let mut gpu = Some(include_str!("../../scripts/gpu_sweep/manifest-four-kernels.json").to_owned());
    edit(&mut metadata, &mut gpu);
    let bytes = if name.ends_with(".whl") {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        zip.start_file(format!("torchzimtohrli-{version}.dist-info/METADATA"), options)
            .unwrap();
        zip.write_all(metadata.as_bytes()).unwrap();
        zip.start_file("torchzimtohrli/_cuda_fused.py", options)
            .unwrap();
        zip.write_all(loader.as_bytes()).unwrap();
        for (file, text) in loops {
            let path = match file.strip_prefix('/') {
                Some(root) => root.to_owned(),
                None => format!("torchzimtohrli/{file}"),
            };
            zip.start_file(path, options).unwrap();
            zip.write_all(&stand_in(text)).unwrap();
        }
        if let Some(text) = gpu {
            zip.start_file("torchzimtohrli/gpu-capabilities.json", options)
                .unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap().into_inner()
    } else {
        let gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(gzip);
        let mut members = vec![
            ("PKG-INFO".to_owned(), Some(metadata.into_bytes())),
            ("src/torchzimtohrli/gpu-capabilities.json".to_owned(), gpu.map(String::into_bytes)),
            ("src/torchzimtohrli/_cuda_fused.py".to_owned(), Some(loader.as_bytes().to_vec())),
        ];
        for (file, text) in loops {
            let path = match file.starts_with('/') {
                true => file.to_string(),
                false => format!("src/torchzimtohrli/{file}"),
            };
            members.push((path, Some(stand_in(text))));
        }
        for (file, text) in members {
            if let Some(text) = text {
                let mut header = tar::Header::new_gnu();
                header.set_size(text.len() as u64);
                header.set_mode(0o644);
                let path = match file.strip_prefix('/') {
                    Some(root) => root.to_owned(),
                    None => format!("torchzimtohrli-{version}/{file}"),
                };
                tar.append_data(&mut header, path, text.as_slice()).unwrap();
            }
        }
        tar.into_inner().unwrap().finish().unwrap()
    };
    std::fs::write(root.join(name), &bytes).unwrap();
    to_hex(Sha256::digest(bytes))
}
