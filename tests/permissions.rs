//! Tiny real ZIP and tar.gz archives. The suite notices are stand-in bytes,
//! never a release permissions decision.
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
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
with zipfile.ZipFile(target, 'w') if wheel else tarfile.open(target, 'w:gz') as out:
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
        let probe = |checker: &str, error: Option<&str>| {
            // Re-pin each changed archive so the membership check must run.
            let output = Command::new("python3")
                .args(["-I", "-B", "scripts/check_permissions.py", checker])
                .arg(&archive)
                .arg(format!("{:x}", Sha256::digest(fs::read(&archive).unwrap())))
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
        probe(CHECKER, None);
        // A zero exit with the Rust check disabled gives no positive evidence.
        probe("true", Some("private inventory check failed"));
        fs::write(&inventory, b"{}").unwrap();
        probe(CHECKER, Some("input digest mismatch"));
        fs::write(&inventory, &reviewed).unwrap();
        probe(CHECKER, None);
        for (fault, reason) in [
            ("extra", "unlisted member"),
            ("duplicate", "duplicate member"),
            ("link", invalid),
            ("changed", "private inventory check failed"),
        ] {
            pack(fault);
            probe(CHECKER, Some(reason));
            fs::write(&archive, &original).unwrap();
            probe(CHECKER, None);
        }
    }
}
