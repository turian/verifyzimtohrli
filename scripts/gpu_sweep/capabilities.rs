//! Review the package's static CUDA surface without importing the candidate.
//! This conservative source guard is separate from archive authentication
//! and from observing dynamic code generation or runtime library loading.
use std::collections::BTreeSet;
use std::io::{Cursor, Read};
use zip::ZipArchive;

const PACKAGE: &str = "torchzimtohrli";
const MODULES: &[&str] = &[
    "__init__.py",
    "_alignment.py",
    "_api.py",
    "_cuda_fused.py",
    "_filterbank.py",
    "_inputs.py",
    "_nsim.py",
    "_perceptual.py",
    "_resonator.py",
    "functional.py",
    "metric.py",
];
pub(crate) const FILE: &str = "gpu-capabilities.json";
type Kernels = &'static [&'static str];
/// A reviewed manifest and the kernels it declares, for the alignment module, the
/// CUDA loader module and the similarity module.
type Profile = (&'static str, Kernels, Kernels, Kernels);
const WITH_GRADIENT: &[&str] = &["fir", "resonate", "bank", "resonate_adjoint", "bank_adjoint"];
/// The current product, which adds the gradients of repeated frames in `repeat_sum`.
const CURRENT: Profile = (
    include_str!("manifest.json"),
    &["walk", "local_grid"],
    WITH_GRADIENT,
    &["trailing_sum", "repeat_sum"],
);
/// The published 0.9.6 wheel, which takes its window sums in `trailing_sum` only.
const WITHOUT_REPEAT: Profile = (
    include_str!("manifest-eight-kernels.json"),
    &["walk", "local_grid"],
    WITH_GRADIENT,
    &["trailing_sum"],
);
/// The product whose fused walk fills its cost grid in `local_grid`, with no sum kernel.
const WITHOUT_SUM: Profile = (
    include_str!("manifest-seven-kernels.json"),
    &["walk", "local_grid"],
    WITH_GRADIENT,
    &[],
);
/// The product with the two gradient kernels and no grid kernel.
const WITHOUT_GRID: Profile = (
    include_str!("manifest-six-kernels.json"),
    &["walk"],
    WITH_GRADIENT,
    &[],
);
/// The published 0.9.5 wheel, which predates the gradient kernels.
const FORWARD_ONLY: Profile = (
    include_str!("manifest-four-kernels.json"),
    &["walk"],
    &["fir", "resonate", "bank"],
    &[],
);

/// The candidate and the published releases that ship a GPU declaration.
const VERSIONS: [&str; 5] = [env!("CARGO_PKG_VERSION"), "0.9.9", "0.9.7", "0.9.6", "0.9.5"];

/// The compiled sample loops and their source. Releases before 0.9.10 have none.
const LOOPS: [&str; 6] = [
    "_cpu_loops.py",
    "_cpu_loops.c",
    "_cpu_loops-linux-aarch64.bin",
    "_cpu_loops-linux-x86_64.bin",
    "_cpu_loops-macos-arm64.bin",
    "_cpu_loops-windows-x86_64.bin",
];

fn inventory(version: &str) -> BTreeSet<String> {
    let loops: &[&str] = if version == VERSIONS[0] { &LOOPS } else { &[] };
    let info = format!("{PACKAGE}-{version}.dist-info");
    let mut names = BTreeSet::new();
    for name in MODULES.iter().chain(loops).copied().chain(["py.typed", FILE]) {
        names.insert(format!("{PACKAGE}/{name}"));
    }
    for name in [
        "METADATA",
        "WHEEL",
        "RECORD",
        "licenses/LICENSE",
        "licenses/THIRD_PARTY_NOTICES.md",
    ] {
        names.insert(format!("{info}/{name}"));
    }
    names
}

fn source(
    module: &str,
    code: &str,
    (_, alignment, fused, similarity): Profile,
) -> Result<(), &'static str> {
    let expected: &[&str] = match module {
        "_alignment.py" => alignment,
        "_cuda_fused.py" => fused,
        "_nsim.py" => similarity,
        _ => &[],
    };
    // Count every marker, including a second definition on the same line.
    let mut kernels = code.split("__global__").skip(1);
    for name in expected {
        if !kernels
            .next()
            .is_some_and(|s| s.starts_with(&format!(" void {name}(")))
        {
            return Err("missing or changed CUDA kernel");
        }
    }
    if kernels.next().is_some() {
        return Err("undeclared CUDA kernel");
    }
    let loader = module == "_cuda_fused.py";
    if code.is_empty()
        || code.contains('\0')
        || ["triton", "cupy", "cpp_extension", "load_library"]
            .iter()
            .any(|s| code.contains(s))
        || (!loader
            && ["nvrtc", "cuda.bindings", "cuLaunchKernel", "cuModuleLoad"]
                .iter()
                .any(|s| code.contains(s)))
        || (loader && !code.contains("nvrtcCompileProgram("))
    {
        return Err("unexpected GPU loader surface");
    }
    Ok(())
}

const PROFILES: [Profile; 5] = [CURRENT, WITHOUT_REPEAT, WITHOUT_SUM, WITHOUT_GRID, FORWARD_ONLY];
const INVALID: &str = "invalid GPU wheel";
type Wheel<'a> = ZipArchive<Cursor<&'a [u8]>>;

fn text(wheel: &mut Wheel, index: usize) -> Result<String, &'static str> {
    const LIMIT: u64 = 1 << 20;
    let mut file = wheel.by_index(index).map_err(|_| INVALID)?;
    let (size, mut text) = (file.size(), String::new());
    let read = file.by_ref().take(LIMIT + 1).read_to_string(&mut text).map_err(|_| INVALID)?;
    if size > LIMIT || read as u64 != size {
        return Err(INVALID);
    }
    Ok(text)
}

/// The manifest must declare exactly the kernels that the source defines. We hold a wheel to
/// the release and the manifest that it names itself, so an error describes that release.
pub(crate) fn check(bytes: &[u8]) -> Result<(), &'static str> {
    let mut wheel = ZipArchive::new(Cursor::new(bytes)).map_err(|_| INVALID)?;
    let version = VERSIONS
        .into_iter()
        .find(|version| wheel.index_for_name(&format!("{PACKAGE}-{version}.dist-info/METADATA")).is_some())
        .unwrap_or(VERSIONS[0]);
    let manifest = match wheel.index_for_name(&format!("{PACKAGE}/{FILE}")) {
        Some(index) => text(&mut wheel, index)?,
        None => String::new(),
    };
    let profile = PROFILES.into_iter().find(|profile| profile.0 == manifest).unwrap_or(CURRENT);
    inspect(wheel, profile, version)
}

fn inspect(mut wheel: Wheel, profile: Profile, version: &str) -> Result<(), &'static str> {
    let invalid = INVALID;
    if wheel.has_duplicate_names() || wheel.offset() != 0 || !wheel.comment().is_empty() {
        return Err(invalid);
    }
    let mut required = inventory(version);
    let prefix = format!("{PACKAGE}/");
    let info = format!("{PACKAGE}-{version}.dist-info/");
    for i in 0..wheel.len() {
        let file = wheel.by_index(i).map_err(|_| invalid)?;
        let path = file.name().map_err(|_| invalid)?.into_owned();
        let kind = file.unix_mode().unwrap_or(0) & 0o170000;
        if file.is_dir()
            && matches!(kind, 0 | 0o040000)
            && (path == prefix || path == info || path == format!("{info}licenses/"))
        {
            continue;
        }
        if !matches!(kind, 0 | 0o100000) || file.is_dir() || !required.remove(&path) {
            return Err("unexpected GPU wheel member");
        }
        let Some(name) = path.strip_prefix(&prefix) else {
            continue;
        };
        drop(file);
        // CPU code, whose digest the candidate check compares with the manifest.
        if name.ends_with(".bin") {
            continue;
        }
        let text = text(&mut wheel, i)?;
        match name {
            FILE if text != profile.0 => return Err("incorrect GPU capability manifest"),
            "py.typed" if !text.is_empty() => return Err("invalid PEP 561 marker"),
            FILE | "py.typed" => (),
            module => source(module, &text, profile)?,
        }
    }
    if !required.is_empty() {
        return Err("incomplete GPU wheel inventory");
    }
    Ok(())
}

#[cfg(test)]
const SIMILARITY: &str = "__global__ void trailing_sum( __global__ void repeat_sum(";

#[cfg(test)]
pub(crate) fn fixture(
    edit: impl FnOnce(&mut std::collections::BTreeMap<String, String>),
) -> Vec<u8> {
    use std::io::Write;
    use zip::{ZipWriter, write::SimpleFileOptions};
    let mut files = std::collections::BTreeMap::new();
    for name in inventory(VERSIONS[0]) {
        let text = match name.rsplit('/').next().unwrap() {
            "py.typed" => "",
            FILE => CURRENT.0,
            "_alignment.py" => "__global__ void walk( __global__ void local_grid(",
            "_cuda_fused.py" => {
                "__global__ void fir( __global__ void resonate( __global__ void bank( \
                 __global__ void resonate_adjoint( __global__ void bank_adjoint( \
                 nvrtcCompileProgram("
            }
            "_nsim.py" => SIMILARITY,
            _ => "# fixture",
        };
        files.insert(name, text.to_string());
    }
    edit(&mut files);
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    for (path, text) in files {
        zip.start_file(path, SimpleFileOptions::default()).unwrap();
        zip.write_all(text.as_bytes()).unwrap();
    }
    zip.finish().unwrap().into_inner()
}

#[test]
fn wheel_controls() {
    check(&fixture(|_| {})).unwrap();
    let manifest = format!("{PACKAGE}/{FILE}");
    let missing = fixture(|files| {
        files.remove(&manifest);
    });
    assert_eq!(check(&missing), Err("incomplete GPU wheel inventory"));
    let changed = fixture(|files| {
        files.insert(manifest, CURRENT.0.replace("custom", "base"));
    });
    assert_eq!(check(&changed), Err("incorrect GPU capability manifest"));
    for name in ["extra.cubin", "extra.bin", "_cpu_loops-other.bin"] {
        let extra = fixture(|files| {
            files.insert(format!("{PACKAGE}/{name}"), "binary".into());
        });
        assert_eq!(check(&extra), Err("unexpected GPU wheel member"), "{name}");
    }
    // We read the text of the C loops and of their loader too.
    for name in &LOOPS[..2] {
        let cuda = fixture(|files| {
            files.insert(format!("{PACKAGE}/{name}"), "__global__ void extra(".into());
        });
        assert_eq!(check(&cuda), Err("undeclared CUDA kernel"), "{name}");
    }
    for code in [
        "__global__ void extra(",
        "import triton",
        "from cuda.bindings import nvrtc",
    ] {
        let extra = fixture(|files| {
            files.insert(format!("{PACKAGE}/functional.py"), code.into());
        });
        assert!(check(&extra).is_err());
    }
    let renamed = fixture(|files| {
        files.insert(
            format!("{PACKAGE}/_alignment.py"),
            "__global__ void skip(".into(),
        );
    });
    assert_eq!(check(&renamed), Err("missing or changed CUDA kernel"));
    check(&fixture(|_| {})).unwrap();
}

#[test]
fn manifest_must_declare_the_gradient_kernels() {
    let manifest = format!("{PACKAGE}/{FILE}");
    let loader = format!("{PACKAGE}/_cuda_fused.py");
    let forward = "__global__ void fir( __global__ void resonate( __global__ void bank( \
                   nvrtcCompileProgram(";
    // Gradient kernels shipped under the four-kernel declaration.
    let understated = fixture(|files| {
        files.insert(manifest.clone(), FORWARD_ONLY.0.into());
    });
    assert_eq!(check(&understated), Err("undeclared CUDA kernel"));
    // Gradient kernels declared but not shipped.
    let overstated = fixture(|files| {
        files.insert(loader.clone(), forward.into());
    });
    assert_eq!(check(&overstated), Err("missing or changed CUDA kernel"));
    // The published wheel declares the four kernels it has.
    let released = fixture(|files| {
        files.insert(manifest, FORWARD_ONLY.0.into());
        files.insert(loader, forward.into());
        files.insert(format!("{PACKAGE}/_nsim.py"), "# fixture".into());
        files.insert(
            format!("{PACKAGE}/_alignment.py"),
            "__global__ void walk(".into(),
        );
    });
    check(&released).unwrap();
}

#[test]
fn only_the_candidate_and_declared_releases_pass_the_scan() {
    let current = VERSIONS[0];
    let relabel = |version: &str, only: &str| {
        fixture(|files| {
            *files = std::mem::take(files)
                .into_iter()
                .filter(|(name, _)| version == current || !name.contains("_cpu_loops"))
                .map(|(name, text)| {
                    if name.ends_with(only) {
                        (name.replace(current, version), text)
                    } else {
                        (name, text)
                    }
                })
                .collect();
        })
    };
    for version in ["0.9.5", "0.9.6", "0.9.7", "0.9.9"] {
        check(&relabel(version, "")).unwrap();
    }
    // The error describes the release that the wheel names, not the candidate.
    let mut faulty = 0;
    for version in VERSIONS {
        let wheel = fixture(|files| {
            *files = std::mem::take(files)
                .into_iter()
                .filter(|(name, _)| version == current || !name.contains("_cpu_loops"))
                .map(|(name, text)| (name.replace(current, version), text))
                .collect();
            files.insert(format!("{PACKAGE}/_api.py"), "import cupy".into());
        });
        assert_eq!(check(&wheel), Err("unexpected GPU loader surface"), "{version}");
        faulty += 1;
    }
    assert_eq!(faulty, 5);
    // An older release, the version we skipped and a wheel with files from two releases must fail.
    for wrong in [relabel("0.9.4", ""), relabel("0.9.8", ""), relabel("0.9.5", "/RECORD")] {
        assert_eq!(check(&wrong), Err("unexpected GPU wheel member"));
    }
    // The candidate needs every compiled loop, and an older release may have none.
    let missing = fixture(|files| {
        files.remove(&format!("{PACKAGE}/{}", LOOPS[2]));
    });
    assert_eq!(check(&missing), Err("incomplete GPU wheel inventory"));
    let older = fixture(|files| {
        *files = std::mem::take(files)
            .into_iter()
            .map(|(name, text)| (name.replace(current, "0.9.9"), text))
            .collect();
    });
    assert_eq!(check(&older), Err("unexpected GPU wheel member"));
}

/// Raising the crate version drops the outgoing release from `VERSIONS` unless we add it.
/// `ACCEPTED_VERSIONS` is pinned by its own test, which fails at each new version until we
/// extend the list. So we require its releases here, not a list that we could forget.
#[test]
fn every_published_release_with_a_gpu_declaration_is_accepted() {
    let (_, list) = include_str!("../check_permissions.rs")
        .split_once("const ACCEPTED_VERSIONS: [&str; ")
        .unwrap();
    let (size, list) = list.split_once("] = [").unwrap();
    let (list, _) = list.split_once("];").unwrap();
    let accepted: Vec<_> = list
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(|entry| match entry {
            "env!(\"CARGO_PKG_VERSION\")" => env!("CARGO_PKG_VERSION"),
            literal => literal.trim_matches('"'),
        })
        .collect();
    assert_eq!(size.parse(), Ok(accepted.len()), "{accepted:?}");
    let first = accepted.iter().position(|version| *version == "0.9.5").unwrap();
    for version in &accepted[first..] {
        assert!(VERSIONS.contains(version), "the GPU gate refuses {version}");
    }
}

#[test]
fn manifest_must_declare_the_grid_kernel() {
    let manifest = format!("{PACKAGE}/{FILE}");
    let alignment = format!("{PACKAGE}/_alignment.py");
    // The grid kernel shipped under the six-kernel declaration.
    let understated = fixture(|files| {
        files.insert(manifest.clone(), WITHOUT_GRID.0.into());
    });
    assert_eq!(check(&understated), Err("undeclared CUDA kernel"));
    // The grid kernel declared but not shipped.
    let overstated = fixture(|files| {
        files.insert(alignment.clone(), "__global__ void walk(".into());
    });
    assert_eq!(check(&overstated), Err("missing or changed CUDA kernel"));
    // A product without it declares the six kernels it has.
    let earlier = fixture(|files| {
        files.insert(manifest, WITHOUT_GRID.0.into());
        files.insert(alignment, "__global__ void walk(".into());
        files.insert(format!("{PACKAGE}/_nsim.py"), "# fixture".into());
    });
    check(&earlier).unwrap();
}

#[test]
fn manifest_must_declare_the_sum_kernel() {
    let manifest = format!("{PACKAGE}/{FILE}");
    let similarity = format!("{PACKAGE}/_nsim.py");
    // The sum kernel shipped under the seven-kernel declaration.
    let understated = fixture(|files| {
        files.insert(manifest.clone(), WITHOUT_SUM.0.into());
    });
    assert_eq!(check(&understated), Err("undeclared CUDA kernel"));
    // The sum kernel declared but not shipped, or shipped in another module.
    // We read the modules in name order, so we meet the second one after `_nsim.py`. There the
    // similarity module keeps its kernels, and only the extra one can be at fault.
    for (elsewhere, kept) in [("_api.py", "# fixture"), ("_perceptual.py", SIMILARITY)] {
        let moved = fixture(|files| {
            files.insert(similarity.clone(), kept.into());
            files.insert(
                format!("{PACKAGE}/{elsewhere}"),
                "__global__ void trailing_sum(".into(),
            );
        });
        assert_eq!(check(&moved), Err("undeclared CUDA kernel"), "{elsewhere}");
    }
    let overstated = fixture(|files| {
        files.insert(similarity.clone(), "# fixture".into());
    });
    assert_eq!(check(&overstated), Err("missing or changed CUDA kernel"));
    // A product without it declares the seven kernels it has.
    let earlier = fixture(|files| {
        files.insert(manifest, WITHOUT_SUM.0.into());
        files.insert(similarity, "# fixture".into());
    });
    check(&earlier).unwrap();
}

#[test]
fn manifest_must_declare_the_repeat_kernel() {
    let manifest = format!("{PACKAGE}/{FILE}");
    let similarity = format!("{PACKAGE}/_nsim.py");
    let sum = "__global__ void trailing_sum(";
    // The repeat kernel shipped under the eight-kernel declaration.
    let understated = fixture(|files| {
        files.insert(manifest.clone(), WITHOUT_REPEAT.0.into());
    });
    assert_eq!(check(&understated), Err("undeclared CUDA kernel"));
    // The repeat kernel declared but not shipped.
    let overstated = fixture(|files| {
        files.insert(similarity.clone(), sum.into());
    });
    assert_eq!(check(&overstated), Err("missing or changed CUDA kernel"));
    // The published 0.9.6 wheel declares the eight kernels it has.
    let released = fixture(|files| {
        files.insert(manifest, WITHOUT_REPEAT.0.into());
        files.insert(similarity, sum.into());
        *files = std::mem::take(files)
            .into_iter()
            .filter(|(name, _)| !name.contains("_cpu_loops"))
            .map(|(name, text)| (name.replace(VERSIONS[0], "0.9.6"), text))
            .collect();
    });
    check(&released).unwrap();
}
