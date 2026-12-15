//! Tiny real ZIP and tar.gz archives. The suite notices are stand-in bytes,
//! never a release permissions decision.
mod support;

use flate2::{Compression, write::GzEncoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::{fs, path::Path, process::Command};
use support::Scratch;
use zip::{ZipWriter, write::SimpleFileOptions};

const CHECKER: &str = env!("CARGO_BIN_EXE_holdout");

// Zip merges duplicate names on write. Give the second member a distinct name
// and change both the local and central names after packing.
fn rename_zip_member(bytes: &mut [u8], from: &str, to: &str) {
    assert_eq!(from.len(), to.len());
    let positions: Vec<_> = bytes
        .windows(from.len())
        .enumerate()
        .filter_map(|(i, name)| (name == from.as_bytes()).then_some(i))
        .collect();
    assert_eq!(positions.len(), 2);
    for i in positions {
        bytes[i..i + from.len()].copy_from_slice(to.as_bytes());
    }
}

fn pack_archive(archive: &Path, fault: &str) {
    let wheel = archive.extension().unwrap() == "whl";
    let prefix = if wheel {
        "torchzimtohrli-0.9.0.dist-info/licenses/"
    } else {
        "torchzimtohrli-0.9.0/"
    };
    let license = include_bytes!("../LICENSE").as_slice();
    let mut entries: Vec<(String, &[u8])> = vec![(prefix.into(), b"")];
    let alias = prefix.replace("licenses/", "licensXX/");
    if fault == "unexpected-dir" {
        entries.push((format!("{prefix}unlisted/"), b""));
    }
    if fault == "duplicate-dir" {
        entries.push((alias.clone(), b""));
    }
    let name = if fault == "nul" {
        "LICENSE!hidden"
    } else {
        "LICENSE"
    };
    entries.push((format!("{prefix}{name}"), license));
    if fault != "missing" {
        let notice: &[u8] = if fault == "changed" {
            b"substituted notice"
        } else {
            include_bytes!("../THIRD_PARTY_NOTICES.md")
        };
        entries.push((format!("{prefix}THIRD_PARTY_NOTICES.md"), notice));
    }
    match fault {
        "extra" => entries.push((format!("{prefix}private.wav"), b"restricted control")),
        "unsafe" => entries.push((format!("{prefix}../private.wav"), b"restricted control")),
        "duplicate" => {
            let name = if wheel { "LICENSX" } else { "LICENSE" };
            entries.push((format!("{prefix}{name}"), license));
        }
        _ => (),
    }
    let link = |name: &str| fault == "link" && name.ends_with("/LICENSE");
    let bytes = if wheel {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default();
        for (name, data) in entries {
            if name.ends_with('/') {
                zip.add_directory(name, options).unwrap();
            } else if link(&name) {
                zip.add_symlink(name, "THIRD_PARTY_NOTICES.md", options)
                    .unwrap();
            } else {
                zip.start_file(name, options).unwrap();
                zip.write_all(data).unwrap();
            }
        }
        let mut raw = zip.finish().unwrap().into_inner();
        match fault {
            "duplicate" => rename_zip_member(&mut raw, "LICENSX", "LICENSE"),
            "duplicate-dir" => rename_zip_member(&mut raw, &alias, prefix),
            "nul" => rename_zip_member(&mut raw, "LICENSE!hidden", "LICENSE\0hidden"),
            "local-dir" => {
                assert_eq!(&raw[30..30 + prefix.len()], prefix.as_bytes());
                raw[30] = b'X';
            }
            _ => (),
        }
        raw
    } else {
        let mut tar = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
        for (name, mut data) in entries {
            let mut header = tar::Header::new_gnu();
            if name.ends_with('/') {
                header.set_entry_type(tar::EntryType::Directory);
            } else if link(&name) {
                header.set_entry_type(tar::EntryType::Symlink);
                header.set_link_name("THIRD_PARTY_NOTICES.md").unwrap();
                data = b"";
            }
            // The high-level path setter correctly refuses the traversal control.
            if name.contains("../") {
                header.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
            } else {
                header.set_path(&name).unwrap();
            }
            header.set_size(data.len() as u64);
            header.set_cksum();
            tar.append(&header, data).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap()
    };
    fs::write(archive, bytes).unwrap();
}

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
        let pack = |fault: &str| pack_archive(&archive, fault);
        let probe = |checker: &str, path: &Path, pin: &str, error: Option<&str>| {
            let output = Command::new(env!("CARGO_BIN_EXE_check_permissions"))
                .arg(checker)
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
        probe(
            "true",
            &archive,
            &pin,
            Some("private inventory check failed"),
        );
        baseline();
        fs::write(&inventory, b"{}").unwrap();
        probe(CHECKER, &archive, &pin, Some("input digest mismatch"));
        fs::write(&inventory, &reviewed).unwrap();
        baseline();

        let renamed = scratch.0.join(format!("other-{filename}"));
        fs::rename(&archive, &renamed).unwrap();
        probe(
            CHECKER,
            &renamed,
            &pin,
            Some("unexpected distribution name"),
        );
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
