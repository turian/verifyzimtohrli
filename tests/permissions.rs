//! Tiny real ZIP and tar.gz archives. The suite notices are stand-in bytes,
//! never a release permissions decision.
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};
use support::Scratch;

const CHECKER: &str = env!("CARGO_BIN_EXE_holdout");
const PACK: &str = r#"
import io, stat, sys, tarfile, zipfile
from pathlib import Path
target, fault = sys.argv[1:]
wheel = target.endswith('.whl')
prefix = 'torchzimtohrli-0.9.0.dist-info/licenses/' if wheel else 'torchzimtohrli-0.9.0/'
files = [(name, Path(name).read_bytes()) for name in ('LICENSE', 'THIRD_PARTY_NOTICES.md')]
if fault == 'extra':
    files.append(('private.wav', b'restricted control'))
if fault == 'duplicate':
    files.append(files[-1])
if fault == 'changed':
    files[-1] = (files[-1][0], b'substituted notice')
if fault == 'missing':
    files.pop()
if fault == 'unsafe':
    files.append(('../private.wav', b'restricted control'))
if fault == 'nul':
    files[0] = ('LICENSE!hidden', files[0][1])
with zipfile.ZipFile(target, 'w') if wheel else tarfile.open(target, 'w:gz') as out:
    directories = [prefix]
    if fault == 'unexpected-dir':
        directories.append(prefix + 'unlisted/')
    if fault == 'duplicate-dir':
        directories.append(prefix)
    for directory in directories:
        if wheel:
            out.writestr(directory, b'')
        else:
            entry = tarfile.TarInfo(directory)
            entry.type = tarfile.DIRTYPE
            out.addfile(entry)
    for name, data in files:
        link = fault == 'link' and name == 'LICENSE'
        if wheel:
            entry = zipfile.ZipInfo(prefix + name)
            if link:
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
            out.writestr(entry, data)
        else:
            entry = tarfile.TarInfo(prefix + name)
            entry.size = len(data)
            if link:
                entry.type, entry.linkname, entry.size = tarfile.SYMTYPE, 'THIRD_PARTY_NOTICES.md', 0
            out.addfile(entry, io.BytesIO(data))
if fault == 'nul':
    # The writer would truncate at a NUL. Change both names after encoding.
    raw = Path(target).read_bytes()
    marker = (prefix + 'LICENSE!hidden').encode()
    assert raw.count(marker) == 2
    Path(target).write_bytes(raw.replace(marker, marker.replace(b'!', b'\0')))
if fault == 'local-dir':
    # The first entry is the directory. Leave its central name intact.
    raw = Path(target).read_bytes()
    name = prefix.encode()
    assert raw[30:30 + len(name)] == name
    Path(target).write_bytes(raw.replace(name, b'X' + name[1:], 1))
"#;

#[test]
fn private_archives_require_unique_regular_members_and_reviewed_notice_bytes() {
    let scratch = Scratch::new();
    for (destination, filename, prefix, invalid) in [
        (
            "wheel",
            "torchzimtohrli-0.9.0-py3-none-any.whl",
            "torchzimtohrli-0.9.0.dist-info/licenses/",
            "invalid ZIP member",
        ),
        (
            "sdist",
            "torchzimtohrli-0.9.0.tar.gz",
            "",
            "invalid tar member",
        ),
    ] {
        let archive = scratch.0.join(filename);
        let inventory = scratch.0.join("inventory.json");
        let mut list: Value = serde_json::from_str(include_str!("../rights/notices.json")).unwrap();
        list["destination"] = json!(destination);
        for file in list["files"].as_array_mut().unwrap() {
            file["path"] = json!(format!("{prefix}{}", file["path"].as_str().unwrap()));
        }
        let reviewed = serde_json::to_vec(&list).unwrap();
        let inventory_pin = format!("{:x}", Sha256::digest(&reviewed));
        fs::write(&inventory, &reviewed).unwrap();
        let pack = |fault: &str| {
            let output = Command::new("python3")
                .args(["-I", "-B", "-c", PACK])
                .arg(&archive)
                .arg(fault)
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
        };
        let probe = |checker: &str, path: &Path, pin: &str, error: Option<&str>| {
            let output = Command::new("python3")
                .args(["-I", "-B", "scripts/check_permissions.py", checker])
                .arg(path)
                .arg(pin)
                .arg(&inventory)
                .arg(&inventory_pin)
                .output()
                .unwrap();
            if let Some(reason) = error {
                assert_eq!(output.status.code(), Some(2), "{output:?}");
                assert_eq!(output.stderr, format!("BLOCKED {reason}\n").as_bytes());
                assert!(output.stdout.is_empty());
            } else {
                assert!(output.status.success(), "{output:?}");
                assert_eq!(
                    output.stdout,
                    format!("Matched private {destination} inventory\n").as_bytes()
                );
            }
        };
        pack("original");
        let original = fs::read(&archive).unwrap();
        let pin = format!("{:x}", Sha256::digest(&original));
        let baseline = || probe(CHECKER, &archive, &pin, None);
        baseline();
        // A zero exit with the Rust check disabled gives no positive evidence.
        probe("true", &archive, &pin, Some("private inventory check failed"));
        baseline();
        fs::write(&inventory, b"{}").unwrap();
        probe(CHECKER, &archive, &pin, Some("input digest mismatch"));
        fs::write(&inventory, &reviewed).unwrap();
        baseline();

        let renamed = scratch.0.join(format!("other-{filename}"));
        fs::rename(&archive, &renamed).unwrap();
        probe(CHECKER, &renamed, &pin, Some("unexpected distribution name"));
        fs::rename(&renamed, &archive).unwrap();
        baseline();

        // The same malformed bytes must fail at different layers when pinned.
        let damaged = b"invalid distribution";
        fs::write(&archive, damaged).unwrap();
        probe(CHECKER, &archive, &pin, Some("input digest mismatch"));
        fs::write(&archive, &original).unwrap();
        baseline();
        fs::write(&archive, damaged).unwrap();
        let damaged_pin = format!("{:x}", Sha256::digest(damaged));
        probe(
            CHECKER,
            &archive,
            &damaged_pin,
            Some("unreadable archive or inventory"),
        );
        fs::write(&archive, &original).unwrap();
        baseline();

        let reject = |fault: &str, reason: &str| {
            pack(fault);
            // Re-pin each changed archive so the membership check must run.
            let changed_pin = format!("{:x}", Sha256::digest(fs::read(&archive).unwrap()));
            probe(CHECKER, &archive, &changed_pin, Some(reason));
            fs::write(&archive, &original).unwrap();
            baseline();
        };
        for (fault, reason) in [
            ("extra", "unlisted member"),
            ("duplicate", "duplicate member"),
            ("duplicate-dir", "duplicate member"),
            ("unexpected-dir", "unexpected directory"),
            ("unsafe", "invalid member path"),
            ("link", invalid),
            ("missing", "private inventory check failed"),
            ("changed", "private inventory check failed"),
        ] {
            reject(fault, reason);
        }
        if destination == "wheel" {
            reject("nul", "invalid ZIP member");
            reject("local-dir", "invalid ZIP directory");
        }
    }
}
