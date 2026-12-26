//! Minimal ZIP and gzip/tar fixtures. Only include the members whose
//! contents the candidate and release readers check.
use sha2::{Digest, Sha256};
use std::{
    io::{Cursor, Write},
    path::Path,
};

pub fn write(
    root: &Path,
    name: &str,
    edit: impl FnOnce(&mut String, &mut Option<String>),
) -> String {
    write_with_loader(root, name, "__global__ void bank(", edit)
}

pub fn write_with_loader(
    root: &Path,
    name: &str,
    loader: &str,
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
        if let Some(text) = gpu {
            zip.start_file("torchzimtohrli/gpu-capabilities.json", options)
                .unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap().into_inner()
    } else {
        let gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(gzip);
        for (file, text) in [
            ("PKG-INFO", Some(metadata)),
            ("src/torchzimtohrli/gpu-capabilities.json", gpu),
            ("src/torchzimtohrli/_cuda_fused.py", Some(loader.to_owned())),
        ] {
            if let Some(text) = text {
                let mut header = tar::Header::new_gnu();
                header.set_size(text.len() as u64);
                header.set_mode(0o644);
                tar.append_data(
                    &mut header,
                    format!("torchzimtohrli-{version}/{file}"),
                    text.as_bytes(),
                )
                .unwrap();
            }
        }
        tar.into_inner().unwrap().finish().unwrap()
    };
    std::fs::write(root.join(name), &bytes).unwrap();
    format!("{:x}", Sha256::digest(bytes))
}
