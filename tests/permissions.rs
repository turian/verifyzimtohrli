//! Tiny real ZIP and tar.gz archives. The suite notices are stand-in bytes,
//! never a release permissions decision.
mod support;

use flate2::{Compression, GzBuilder, write::GzEncoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::{fs, path::Path, process::Command};
use support::Scratch;
use zip::{ZipWriter, write::SimpleFileOptions};

const CHECKER: &str = env!("CARGO_BIN_EXE_holdout");

// Zip merges duplicate names on write. Give the second member a distinct name
// and change both the local and central names after packing.
fn rename_zip_bytes(bytes: &mut [u8], from: &[u8], to: &[u8]) {
    assert_eq!(from.len(), to.len());
    let positions: Vec<_> = bytes
        .windows(from.len())
        .enumerate()
        .filter_map(|(i, name)| (name == from).then_some(i))
        .collect();
    assert_eq!(positions.len(), 2);
    for i in positions {
        bytes[i..i + from.len()].copy_from_slice(to);
    }
}

fn rename_zip_member(bytes: &mut [u8], from: &str, to: &str) {
    rename_zip_bytes(bytes, from.as_bytes(), to.as_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn find_zip_header(raw: &[u8], sig: &[u8; 4], name_offset: usize, name: &[u8]) -> usize {
    let positions: Vec<_> = raw
        .windows(name_offset + name.len())
        .enumerate()
        .filter_map(|(i, w)| (w.starts_with(sig) && &w[name_offset..] == name).then_some(i))
        .collect();
    assert_eq!(positions.len(), 1);
    positions[0]
}

fn append_cd_extra(raw: &mut Vec<u8>, pos: usize, name_len: usize, field: &[u8]) {
    let extra_len = u16::from_le_bytes(raw[pos + 30..pos + 32].try_into().unwrap()) as usize;
    let new_extra_len = (extra_len + field.len()) as u16;
    raw[pos + 30..pos + 32].copy_from_slice(&new_extra_len.to_le_bytes());
    let eocd = raw.len() - 22;
    assert_eq!(&raw[eocd..eocd + 4], b"PK\x05\x06");
    let cd_size = u32::from_le_bytes(raw[eocd + 12..eocd + 16].try_into().unwrap());
    raw[eocd + 12..eocd + 16].copy_from_slice(&(cd_size + field.len() as u32).to_le_bytes());
    let insert = pos + 46 + name_len + extra_len;
    raw.splice(insert..insert, field.iter().copied());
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
    let name = match fault {
        "nul" => "LICENSE!hidden",
        "non-utf8" => "LICENS!",
        _ => "LICENSE",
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
            "non-utf8" => rename_zip_bytes(&mut raw, b"LICENS!", b"LICENS\xff"),
            "prefix" => {
                raw.splice(0..0, b"prepended".iter().copied());
            }
            "shifted-prefix" => {
                let eocd = raw.len() - 22;
                assert_eq!(&raw[eocd..eocd + 4], b"PK\x05\x06");
                let cd_size =
                    u32::from_le_bytes(raw[eocd + 12..eocd + 16].try_into().unwrap()) as usize;
                let cd_offset =
                    u32::from_le_bytes(raw[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
                assert_eq!(cd_offset + cd_size, eocd);
                let pad = b"prepended";
                let shift = pad.len() as u32;
                let mut pos = cd_offset;
                while pos < eocd {
                    assert_eq!(&raw[pos..pos + 4], b"PK\x01\x02");
                    let rel = u32::from_le_bytes(raw[pos + 42..pos + 46].try_into().unwrap());
                    raw[pos + 42..pos + 46].copy_from_slice(&(rel + shift).to_le_bytes());
                    let name_len =
                        u16::from_le_bytes(raw[pos + 28..pos + 30].try_into().unwrap()) as usize;
                    let extra_len =
                        u16::from_le_bytes(raw[pos + 30..pos + 32].try_into().unwrap()) as usize;
                    let comment_len =
                        u16::from_le_bytes(raw[pos + 32..pos + 34].try_into().unwrap()) as usize;
                    pos += 46 + name_len + extra_len + comment_len;
                }
                assert_eq!(pos, eocd);
                raw[eocd + 16..eocd + 20]
                    .copy_from_slice(&(cd_offset as u32 + shift).to_le_bytes());
                raw.splice(0..0, pad.iter().copied());
            }
            "unicode-path" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x01\x02", 46, target.as_bytes());
                raw[pos + 46 + target.len() - 1] = 0xff;
                let cd_name = raw[pos + 46..pos + 46 + target.len()].to_vec();
                let mut field = Vec::with_capacity(9 + target.len());
                field.extend_from_slice(&0x7075u16.to_le_bytes());
                field.extend_from_slice(&((5 + target.len()) as u16).to_le_bytes());
                field.push(1);
                field.extend_from_slice(&crc32(&cd_name).to_le_bytes());
                field.extend_from_slice(target.as_bytes());
                append_cd_extra(&mut raw, pos, target.len(), &field);
            }
            "unicode-comment" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x01\x02", 46, target.as_bytes());
                let note = b"note";
                let mut field = Vec::with_capacity(9 + note.len());
                field.extend_from_slice(&0x6375u16.to_le_bytes());
                field.extend_from_slice(&((5 + note.len()) as u16).to_le_bytes());
                field.push(1);
                field.extend_from_slice(&crc32(b"").to_le_bytes());
                field.extend_from_slice(note);
                append_cd_extra(&mut raw, pos, target.len(), &field);
            }
            "extra-unknown" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x01\x02", 46, target.as_bytes());
                append_cd_extra(&mut raw, pos, target.len(), &[0xef, 0xbe, 0x02, 0x00, 1, 2]);
            }
            "zip64-offset" | "zip64-shape" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x01\x02", 46, target.as_bytes());
                let comp = u32::from_le_bytes(raw[pos + 20..pos + 24].try_into().unwrap());
                let uncomp = u32::from_le_bytes(raw[pos + 24..pos + 28].try_into().unwrap());
                let rel = u32::from_le_bytes(raw[pos + 42..pos + 46].try_into().unwrap());
                let stored_rel = if fault == "zip64-offset" {
                    rel ^ 1
                } else {
                    u32::MAX
                };
                raw[pos + 42..pos + 46].copy_from_slice(&stored_rel.to_le_bytes());
                let mut field = Vec::with_capacity(28);
                field.extend_from_slice(&0x0001u16.to_le_bytes());
                field.extend_from_slice(&24u16.to_le_bytes());
                field.extend_from_slice(&u64::from(uncomp).to_le_bytes());
                field.extend_from_slice(&u64::from(comp).to_le_bytes());
                field.extend_from_slice(&u64::from(rel).to_le_bytes());
                append_cd_extra(&mut raw, pos, target.len(), &field);
            }
            "entry-comment" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x01\x02", 46, target.as_bytes());
                let note = b"note";
                let extra_len =
                    u16::from_le_bytes(raw[pos + 30..pos + 32].try_into().unwrap()) as usize;
                let comment_len =
                    u16::from_le_bytes(raw[pos + 32..pos + 34].try_into().unwrap()) as usize;
                let new_comment_len = (comment_len + note.len()) as u16;
                raw[pos + 32..pos + 34].copy_from_slice(&new_comment_len.to_le_bytes());
                let eocd = raw.len() - 22;
                assert_eq!(&raw[eocd..eocd + 4], b"PK\x05\x06");
                let cd_size = u32::from_le_bytes(raw[eocd + 12..eocd + 16].try_into().unwrap());
                raw[eocd + 12..eocd + 16]
                    .copy_from_slice(&(cd_size + note.len() as u32).to_le_bytes());
                let insert = pos + 46 + target.len() + extra_len + comment_len;
                raw.splice(insert..insert, note.iter().copied());
            }
            "archive-comment" => {
                let eocd = raw.len() - 22;
                assert_eq!(&raw[eocd..eocd + 4], b"PK\x05\x06");
                let note = b"note";
                raw[eocd + 20..eocd + 22].copy_from_slice(&(note.len() as u16).to_le_bytes());
                raw.extend_from_slice(note);
            }
            "local-file" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x03\x04", 30, target.as_bytes());
                raw[pos + 30] = b'X';
            }
            "local-flags" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x03\x04", 30, target.as_bytes());
                raw[pos + 6] ^= 0x02;
            }
            "local-method" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x03\x04", 30, target.as_bytes());
                raw[pos + 8] ^= 0x08;
            }
            "local-crc" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x03\x04", 30, target.as_bytes());
                raw[pos + 14] ^= 0x01;
            }
            "local-comp-size" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x03\x04", 30, target.as_bytes());
                raw[pos + 18] ^= 0x01;
            }
            "local-uncomp-size" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x03\x04", 30, target.as_bytes());
                raw[pos + 22] ^= 0x01;
            }
            "dos-dir" => {
                let target = format!("{prefix}LICENSE");
                let pos = find_zip_header(&raw, b"PK\x01\x02", 46, target.as_bytes());
                raw[pos + 38..pos + 42].copy_from_slice(&0x10u32.to_le_bytes());
            }
            "trailing-cd" => {
                let eocd = raw.len() - 22;
                assert_eq!(&raw[eocd..eocd + 4], b"PK\x05\x06");
                let cd_size = u32::from_le_bytes(raw[eocd + 12..eocd + 16].try_into().unwrap());
                raw[eocd + 12..eocd + 16].copy_from_slice(&(cd_size + 16).to_le_bytes());
                raw.splice(eocd..eocd, [0u8; 16]);
            }
            "local-dir" => {
                assert_eq!(&raw[30..30 + prefix.len()], prefix.as_bytes());
                raw[30] = b'X';
            }
            _ => (),
        }
        raw
    } else {
        let mut tar = tar::Builder::new(Vec::new());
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
            if fault == "tar-header-padding" && name.ends_with("/LICENSE") {
                header.as_mut_bytes()[511] = 1;
            }
            header.set_cksum();
            tar.append(&header, data).unwrap();
        }
        if fault == "orphan-pax" {
            let mut pax = tar::Header::new_ustar();
            pax.set_entry_type(tar::EntryType::XHeader);
            pax.set_path("PaxHeaders/orphan").unwrap();
            let payload = b"13 comment=x\n";
            pax.set_size(payload.len() as u64);
            pax.set_cksum();
            tar.append(&pax, &payload[..]).unwrap();
        }
        let mut tar_bytes = tar.into_inner().unwrap();
        if fault == "tar-padding" {
            assert_ne!(license.len() % 512, 0);
            assert_eq!(&tar_bytes[1024..1024 + license.len()], license);
            assert_eq!(tar_bytes[1024 + license.len()], 0);
            tar_bytes[1024 + license.len()] = 1;
        }
        if fault == "trailing-tar" {
            tar_bytes.extend_from_slice(&[1; 512]);
        }
        let mut gz = match fault {
            "gzip-fextra" => GzBuilder::new()
                .extra(b"meta".as_slice())
                .write(Vec::new(), Compression::fast()),
            "gzip-fcomment" => GzBuilder::new()
                .comment(b"note".as_slice())
                .write(Vec::new(), Compression::fast()),
            "gzip-fname" => GzBuilder::new()
                .filename(b"archive.tar".as_slice())
                .write(Vec::new(), Compression::fast()),
            _ => GzEncoder::new(Vec::new(), Compression::fast()),
        };
        gz.write_all(&tar_bytes).unwrap();
        let mut bytes = gz.finish().unwrap();
        if fault == "concat-gzip" {
            let mut extra = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
            let mut header = tar::Header::new_gnu();
            let data = b"restricted control";
            header.set_path(format!("{prefix}restricted.wav")).unwrap();
            header.set_size(data.len() as u64);
            header.set_cksum();
            extra.append(&header, &data[..]).unwrap();
            bytes.extend(extra.into_inner().unwrap().finish().unwrap());
        }
        bytes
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
                assert_eq!(output.status.code(), Some(2), "{destination} {reason}: {output:?}");
                assert_eq!(
                    output.stderr,
                    format!("BLOCKED {reason}\n").as_bytes(),
                    "{destination} {reason}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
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
            reject("non-utf8", "invalid ZIP member");
            reject("unicode-path", "invalid ZIP member");
            reject("unicode-comment", "invalid ZIP member");
            reject("extra-unknown", "invalid ZIP member");
            reject("zip64-offset", "invalid ZIP member");
            reject("zip64-shape", "invalid ZIP member");
            reject("entry-comment", "invalid ZIP member");
            reject("local-file", "invalid ZIP member");
            reject("local-flags", "invalid ZIP member");
            reject("local-method", "invalid ZIP member");
            reject("local-crc", "invalid ZIP member");
            reject("local-comp-size", "invalid ZIP member");
            reject("local-uncomp-size", "invalid ZIP member");
            reject("dos-dir", "invalid ZIP member");
            reject("prefix", "invalid ZIP archive");
            reject("shifted-prefix", "invalid ZIP archive");
            reject("archive-comment", "invalid ZIP archive");
            reject("trailing-cd", "invalid ZIP archive");
            reject("local-dir", "invalid ZIP directory");
        } else {
            reject("concat-gzip", "trailing tar data");
            reject("trailing-tar", "trailing tar data");
            reject("tar-padding", "trailing tar data");
            reject("tar-header-padding", "invalid tar member");
            reject("gzip-fextra", "invalid gzip header");
            reject("gzip-fcomment", "invalid gzip header");
            reject("gzip-fname", "invalid gzip header");
            reject("orphan-pax", "unreadable archive or inventory");
        }
    }
}
