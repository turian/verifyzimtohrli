//! Tiny real ZIP and tar.gz archives. The suite notices are stand-in bytes,
//! never a release permissions decision.
mod support;

use flate2::{Compression, GzBuilder, write::GzEncoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::{fs, path::Path, process::Command};
use support::Scratch;
use zip::{
    ZipArchive, ZipWriter,
    write::{FullFileOptions, SimpleFileOptions},
};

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

fn append_local_extra(raw: &mut Vec<u8>, target: &[u8], field: &[u8]) {
    let local_pos = find_zip_header(raw, b"PK\x03\x04", 30, target);
    let extra_len =
        u16::from_le_bytes(raw[local_pos + 28..local_pos + 30].try_into().unwrap()) as usize;
    let new_extra_len = (extra_len + field.len()) as u16;
    raw[local_pos + 28..local_pos + 30].copy_from_slice(&new_extra_len.to_le_bytes());
    let shift = field.len() as u32;
    let eocd = raw.len() - 22;
    assert_eq!(&raw[eocd..eocd + 4], b"PK\x05\x06");
    let cd_offset = u32::from_le_bytes(raw[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
    let mut pos = cd_offset;
    while pos < eocd {
        assert_eq!(&raw[pos..pos + 4], b"PK\x01\x02");
        let rel = u32::from_le_bytes(raw[pos + 42..pos + 46].try_into().unwrap());
        if rel as usize > local_pos {
            raw[pos + 42..pos + 46].copy_from_slice(&(rel + shift).to_le_bytes());
        }
        let name_len = u16::from_le_bytes(raw[pos + 28..pos + 30].try_into().unwrap()) as usize;
        let cd_extra_len = u16::from_le_bytes(raw[pos + 30..pos + 32].try_into().unwrap()) as usize;
        let comment_len = u16::from_le_bytes(raw[pos + 32..pos + 34].try_into().unwrap()) as usize;
        pos += 46 + name_len + cd_extra_len + comment_len;
    }
    assert_eq!(pos, eocd);
    raw[eocd + 16..eocd + 20].copy_from_slice(&(cd_offset as u32 + shift).to_le_bytes());
    let insert = local_pos + 30 + target.len() + extra_len;
    raw.splice(insert..insert, field.iter().copied());
}

fn insert_zip_gap(raw: &[u8], split: usize, gap: &[u8]) -> Vec<u8> {
    let eocd = raw.len() - 22;
    assert_eq!(&raw[eocd..eocd + 4], b"PK\x05\x06");
    let cd_offset = u32::from_le_bytes(raw[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
    let shift = gap.len() as u32;
    let mut out = Vec::with_capacity(raw.len() + gap.len());
    out.extend_from_slice(&raw[..split]);
    out.extend_from_slice(gap);
    out.extend_from_slice(&raw[split..]);
    let new_eocd = eocd + gap.len();
    let mut pos = cd_offset + gap.len();
    while pos < new_eocd {
        assert_eq!(&out[pos..pos + 4], b"PK\x01\x02");
        let rel = u32::from_le_bytes(out[pos + 42..pos + 46].try_into().unwrap());
        if rel as usize >= split {
            out[pos + 42..pos + 46].copy_from_slice(&(rel + shift).to_le_bytes());
        }
        let name_len = u16::from_le_bytes(out[pos + 28..pos + 30].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(out[pos + 30..pos + 32].try_into().unwrap()) as usize;
        let comment_len = u16::from_le_bytes(out[pos + 32..pos + 34].try_into().unwrap()) as usize;
        pos += 46 + name_len + extra_len + comment_len;
    }
    assert_eq!(pos, new_eocd);
    out[new_eocd + 16..new_eocd + 20].copy_from_slice(&(cd_offset as u32 + shift).to_le_bytes());
    out
}

fn with_zip64_eocd(base: &[u8], sentinel_eocd32: bool) -> (Vec<u8>, usize, usize, u64) {
    let cd_end = base.len() - 22;
    assert_eq!(&base[cd_end..cd_end + 4], b"PK\x05\x06");
    assert_eq!(u16::from_le_bytes(base[cd_end + 20..cd_end + 22].try_into().unwrap()), 0);
    let entries = u64::from(u16::from_le_bytes(
        base[cd_end + 10..cd_end + 12].try_into().unwrap(),
    ));
    let cd_start =
        u32::from_le_bytes(base[cd_end + 16..cd_end + 20].try_into().unwrap()) as usize;
    let cd_size = cd_end - cd_start;
    let mut out = Vec::with_capacity(base.len() + 76);
    out.extend_from_slice(&base[..cd_end]);
    out.extend_from_slice(b"PK\x06\x06");
    out.extend_from_slice(&44_u64.to_le_bytes());
    out.extend_from_slice(&45_u16.to_le_bytes());
    out.extend_from_slice(&45_u16.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&entries.to_le_bytes());
    out.extend_from_slice(&entries.to_le_bytes());
    out.extend_from_slice(&(cd_size as u64).to_le_bytes());
    out.extend_from_slice(&(cd_start as u64).to_le_bytes());
    out.extend_from_slice(b"PK\x06\x07");
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&(cd_end as u64).to_le_bytes());
    out.extend_from_slice(&1_u32.to_le_bytes());
    let mut eocd = base[cd_end..].to_vec();
    if sentinel_eocd32 {
        eocd[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        eocd[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    out.extend_from_slice(&eocd);
    (out, cd_start, cd_end, entries)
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
        "absolute" => entries.push((format!("/{prefix}private.wav"), b"restricted control")),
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
            if name.contains("../") || name.starts_with('/') {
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
        if fault == "hard-link" || fault == "pax-global" {
            let mut header = tar::Header::new_ustar();
            header.set_entry_type(if fault == "hard-link" {
                tar::EntryType::Link
            } else {
                tar::EntryType::XGlobalHeader
            });
            header.set_path(format!("{prefix}extra")).unwrap();
            header.set_size(0);
            header.set_cksum();
            tar.append(&header, &b""[..]).unwrap();
        }
        if fault == "pax-nul" {
            tar.append_pax_extensions([("path", &b"LICENSE\0hidden"[..])])
                .unwrap();
            let mut header = tar::Header::new_ustar();
            header.set_path(format!("{prefix}extra")).unwrap();
            header.set_size(0);
            header.set_cksum();
            tar.append(&header, &b""[..]).unwrap();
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
            ("absolute", "invalid member path"),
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
            // An archive too short for a gzip header is refused, not indexed.
            fs::write(&archive, b"").unwrap();
            let empty = format!("{:x}", Sha256::digest(b""));
            probe(CHECKER, &archive, &empty, Some("unreadable archive or inventory"));
            reject("concat-gzip", "trailing tar data");
            reject("trailing-tar", "trailing tar data");
            reject("tar-padding", "trailing tar data");
            reject("tar-header-padding", "invalid tar member");
            reject("gzip-fextra", "invalid gzip header");
            reject("gzip-fcomment", "invalid gzip header");
            reject("gzip-fname", "invalid gzip header");
            reject("orphan-pax", "invalid tar member");
            reject("hard-link", "invalid tar member");
            reject("pax-global", "invalid tar member");
            reject("pax-nul", "invalid member path");
        }
    }
}

#[test]
fn wheel_extra_fields_zip64_and_end_records() {
    let scratch = Scratch::new();
    let prefix = "torchzimtohrli-0.9.0.dist-info/licenses/";
    let archive = scratch.0.join("torchzimtohrli-0.9.0-py3-none-any.whl");
    let inventory = scratch.0.join("inventory.json");
    let mut list: Value = serde_json::from_str(include_str!("../rights/notices.json")).unwrap();
    list["destination"] = json!("wheel");
    for file in list["files"].as_array_mut().unwrap() {
        file["path"] = json!(format!("{prefix}{}", file["path"].as_str().unwrap()));
    }
    let reviewed = serde_json::to_vec(&list).unwrap();
    let inventory_pin = format!("{:x}", Sha256::digest(&reviewed));
    fs::write(&inventory, &reviewed).unwrap();

    let run = |bytes: &[u8], expected_err: Option<&str>| {
        fs::write(&archive, bytes).unwrap();
        let pin = format!("{:x}", Sha256::digest(bytes));
        let output = Command::new(env!("CARGO_BIN_EXE_check_permissions"))
            .arg(CHECKER)
            .arg(&archive)
            .arg(&pin)
            .arg(&inventory)
            .arg(&inventory_pin)
            .output()
            .unwrap();
        if let Some(reason) = expected_err {
            assert_eq!(output.status.code(), Some(2), "{reason}: {output:?}");
            assert_eq!(
                output.stderr,
                format!("BLOCKED {reason}\n").as_bytes(),
                "{reason}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(output.stdout.is_empty());
        } else {
            assert!(
                output.status.success(),
                "{output:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(output.stdout, b"Matched private wheel inventory\n");
        }
    };

    let build_wheel = |license_opts: FullFileOptions<'_, '_>| -> Vec<u8> {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let default = SimpleFileOptions::default();
        zip.add_directory(prefix, default).unwrap();
        zip.start_file(format!("{prefix}LICENSE"), license_opts)
            .unwrap();
        zip.write_all(include_bytes!("../LICENSE")).unwrap();
        zip.start_file(format!("{prefix}THIRD_PARTY_NOTICES.md"), default)
            .unwrap();
        zip.write_all(include_bytes!("../THIRD_PARTY_NOTICES.md"))
            .unwrap();
        zip.finish().unwrap().into_inner()
    };

    let base = build_wheel(FullFileOptions::default());
    run(&base, None);

    // Directory entries are optional.
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in [
        ("LICENSE", include_bytes!("../LICENSE").as_slice()),
        ("THIRD_PARTY_NOTICES.md", include_bytes!("../THIRD_PARTY_NOTICES.md")),
    ] {
        zip.start_file(format!("{prefix}{name}"), SimpleFileOptions::default())
            .unwrap();
        zip.write_all(data).unwrap();
    }
    run(&zip.finish().unwrap().into_inner(), None);
    let target = format!("{prefix}LICENSE");

    // Positive controls: valid Extended Timestamp (0x5455), valid Info-ZIP Unix (0x7875),
    // and valid ZIP64 entry headers (large_file).
    let with_ut = build_wheel(
        FullFileOptions::default()
            .with_extended_timestamp(Some(1_700_000_000), Some(1_700_000_001), None)
            .unwrap(),
    );
    run(&with_ut, None);

    let mut with_ux = base.clone();
    let ux_local = [0x75, 0x78, 11, 0, 1, 4, 0, 0, 0, 0, 4, 0, 0, 0, 0];
    let ux_cd_empty = [0x75, 0x78, 0, 0];
    append_local_extra(&mut with_ux, target.as_bytes(), &ux_local);
    let cd_pos = find_zip_header(&with_ux, b"PK\x01\x02", 46, target.as_bytes());
    append_cd_extra(&mut with_ux, cd_pos, target.len(), &ux_cd_empty);
    run(&with_ux, None);

    let mut with_ux_full = base.clone();
    append_local_extra(&mut with_ux_full, target.as_bytes(), &ux_local);
    let cd_pos = find_zip_header(&with_ux_full, b"PK\x01\x02", 46, target.as_bytes());
    append_cd_extra(&mut with_ux_full, cd_pos, target.len(), &ux_local);
    run(&with_ux_full, None);

    let large = build_wheel(FullFileOptions::default().large_file(true));
    run(&large, None);

    // Unrequested ZIP64 extra field in central header (no 0xFFFFFFFF sentinel, valid offset).
    let mut unrequested_cd_zip64 = base.clone();
    let cd_pos = find_zip_header(&unrequested_cd_zip64, b"PK\x01\x02", 46, target.as_bytes());
    let comp = u32::from_le_bytes(unrequested_cd_zip64[cd_pos + 20..cd_pos + 24].try_into().unwrap());
    let uncomp = u32::from_le_bytes(unrequested_cd_zip64[cd_pos + 24..cd_pos + 28].try_into().unwrap());
    let rel = u32::from_le_bytes(unrequested_cd_zip64[cd_pos + 42..cd_pos + 46].try_into().unwrap());
    let mut zip64_24 = Vec::with_capacity(28);
    zip64_24.extend_from_slice(&0x0001_u16.to_le_bytes());
    zip64_24.extend_from_slice(&24_u16.to_le_bytes());
    zip64_24.extend_from_slice(&u64::from(uncomp).to_le_bytes());
    zip64_24.extend_from_slice(&u64::from(comp).to_le_bytes());
    zip64_24.extend_from_slice(&u64::from(rel).to_le_bytes());
    append_cd_extra(&mut unrequested_cd_zip64, cd_pos, target.len(), &zip64_24);
    ZipArchive::new(Cursor::new(&unrequested_cd_zip64))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&unrequested_cd_zip64, Some("invalid ZIP member"));

    // Unrequested ZIP64 extra field in local header (no 0xFFFFFFFF sentinel).
    let mut unrequested_local_zip64 = base.clone();
    let mut zip64_16 = Vec::with_capacity(20);
    zip64_16.extend_from_slice(&0x0001_u16.to_le_bytes());
    zip64_16.extend_from_slice(&16_u16.to_le_bytes());
    zip64_16.extend_from_slice(&u64::from(uncomp).to_le_bytes());
    zip64_16.extend_from_slice(&u64::from(comp).to_le_bytes());
    append_local_extra(&mut unrequested_local_zip64, target.as_bytes(), &zip64_16);
    ZipArchive::new(Cursor::new(&unrequested_local_zip64))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&unrequested_local_zip64, Some("invalid ZIP member"));

    // Oversized 0x5455 extra field in central header (flags=0x01 expects 5 bytes, given 9).
    let oversized_ut = [0x55, 0x54, 9, 0, 0x01, 0, 0, 0, 0, 1, 2, 3, 4];
    let mut bad_ut_cd = base.clone();
    let cd_pos = find_zip_header(&bad_ut_cd, b"PK\x01\x02", 46, target.as_bytes());
    append_cd_extra(&mut bad_ut_cd, cd_pos, target.len(), &oversized_ut);
    run(&bad_ut_cd, Some("invalid ZIP member"));

    // Oversized 0x5455 extra field in local header.
    let mut bad_ut_local = base.clone();
    append_local_extra(&mut bad_ut_local, target.as_bytes(), &oversized_ut);
    run(&bad_ut_local, Some("invalid ZIP member"));

    // Duplicate 0x5455 extra fields in central header.
    let valid_ut = [0x55, 0x54, 5, 0, 0x01, 0, 0, 0, 0];
    let mut dup_ut = base.clone();
    let cd_pos = find_zip_header(&dup_ut, b"PK\x01\x02", 46, target.as_bytes());
    append_cd_extra(&mut dup_ut, cd_pos, target.len(), &valid_ut);
    append_cd_extra(&mut dup_ut, cd_pos, target.len(), &valid_ut);
    run(&dup_ut, Some("invalid ZIP member"));

    // Oversized 0x7875 extra field in central and local headers (extra trailing bytes).
    let oversized_ux = [0x75, 0x78, 13, 0, 1, 4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0xaa, 0xbb];
    let mut bad_ux_cd = base.clone();
    let cd_pos = find_zip_header(&bad_ux_cd, b"PK\x01\x02", 46, target.as_bytes());
    append_cd_extra(&mut bad_ux_cd, cd_pos, target.len(), &oversized_ux);
    ZipArchive::new(Cursor::new(&bad_ux_cd))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&bad_ux_cd, Some("invalid ZIP member"));

    let mut bad_ux_local = base.clone();
    append_local_extra(&mut bad_ux_local, target.as_bytes(), &oversized_ux);
    ZipArchive::new(Cursor::new(&bad_ux_local))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&bad_ux_local, Some("invalid ZIP member"));

    // Asymmetric ZIP64 sentinel sizes: local stores 32-bit sizes while central keeps 0xFFFFFFFF.
    let mut asymmetric = large.clone();
    let local_pos = find_zip_header(&asymmetric, b"PK\x03\x04", 30, target.as_bytes());
    let (large_comp, large_uncomp) = {
        let mut z = ZipArchive::new(Cursor::new(&asymmetric)).unwrap();
        let f = z.by_name(&target).unwrap();
        (u32::try_from(f.compressed_size()).unwrap(), u32::try_from(f.size()).unwrap())
    };
    assert_eq!(
        u32::from_le_bytes(asymmetric[local_pos + 18..local_pos + 22].try_into().unwrap()),
        u32::MAX
    );
    assert_eq!(
        u32::from_le_bytes(asymmetric[local_pos + 22..local_pos + 26].try_into().unwrap()),
        u32::MAX
    );
    asymmetric[local_pos + 18..local_pos + 22].copy_from_slice(&large_comp.to_le_bytes());
    asymmetric[local_pos + 22..local_pos + 26].copy_from_slice(&large_uncomp.to_le_bytes());
    ZipArchive::new(Cursor::new(&asymmetric))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&asymmetric, Some("invalid ZIP member"));

    // Valid non-ASCII UTF-8 filename with UTF-8 flag bit (0x0800) unset so raw and CP437 differ.
    let mut raw_decoded = base.clone();
    rename_zip_bytes(&mut raw_decoded, b"LICENSE", b"LICEN\xc3\xa9");
    let local_pos = find_zip_header(
        &raw_decoded,
        b"PK\x03\x04",
        30,
        format!("{prefix}LICEN").as_bytes(),
    );
    let cd_pos = find_zip_header(
        &raw_decoded,
        b"PK\x01\x02",
        46,
        format!("{prefix}LICEN").as_bytes(),
    );
    let clear_utf8 = |buf: &mut [u8], off: usize| {
        let flags = u16::from_le_bytes(buf[off..off + 2].try_into().unwrap()) & !0x0800;
        buf[off..off + 2].copy_from_slice(&flags.to_le_bytes());
    };
    clear_utf8(&mut raw_decoded, local_pos + 6);
    clear_utf8(&mut raw_decoded, cd_pos + 8);
    run(&raw_decoded, Some("invalid ZIP member"));

    // Local-span gaps (between entries and before central directory).
    let second_local = find_zip_header(&base, b"PK\x03\x04", 30, target.as_bytes());
    let between_entries = insert_zip_gap(&base, second_local, b"GAP");
    run(&between_entries, Some("invalid ZIP archive"));
    let cd_start_base = u32::from_le_bytes(
        base[base.len() - 6..base.len() - 2].try_into().unwrap(),
    ) as usize;
    let before_cd = insert_zip_gap(&base, cd_start_base, b"GAP");
    run(&before_cd, Some("invalid ZIP archive"));

    // Positive controls: valid ZIP64 end records with both exact and sentinel EOCD32 fields.
    let (zip64_exact, cd_start, cd_end, entries) = with_zip64_eocd(&base, false);
    let cd_size = (cd_end - cd_start) as u64;
    run(&zip64_exact, None);

    let (zip64_sentinel, _, _, _) = with_zip64_eocd(&base, true);
    run(&zip64_sentinel, None);

    // Locator offset mutations (with exact EOCD32 so the crate opens cleanly).
    for bad_loc in [0_u64, (cd_end - 1) as u64] {
        let mut mutated = zip64_exact.clone();
        mutated[cd_end + 64..cd_end + 72].copy_from_slice(&bad_loc.to_le_bytes());
        run(&mutated, Some("invalid ZIP archive"));
    }

    // Mutated EOCD32 central-directory size while ZIP64 end record is present.
    let mut bad_eocd32_size = zip64_sentinel.clone();
    bad_eocd32_size[cd_end + 88..cd_end + 92]
        .copy_from_slice(&((cd_size + 1) as u32).to_le_bytes());
    ZipArchive::new(Cursor::new(&bad_eocd32_size))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&bad_eocd32_size, Some("invalid ZIP archive"));

    // Mutated EOCD32 disk-entry count while ZIP64 end record supplies total entries.
    let mut bad_eocd32_entries = zip64_sentinel.clone();
    bad_eocd32_entries[cd_end + 84..cd_end + 86]
        .copy_from_slice(&((entries + 1) as u16).to_le_bytes());
    bad_eocd32_entries[cd_end + 86..cd_end + 88].copy_from_slice(&u16::MAX.to_le_bytes());
    ZipArchive::new(Cursor::new(&bad_eocd32_entries))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&bad_eocd32_entries, Some("invalid ZIP archive"));

    // Mutated ZIP64 record entry counts (disk and total entries off by one).
    for offset in [24usize, 32] {
        let mut mutated = zip64_exact.clone();
        mutated[cd_end + offset..cd_end + offset + 8]
            .copy_from_slice(&(entries + 1).to_le_bytes());
        ZipArchive::new(Cursor::new(&mutated))
            .unwrap()
            .validate_header_consistency()
            .unwrap();
        run(&mutated, Some("invalid ZIP archive"));
    }

    // Mutated ZIP64 central-directory size and offset.
    let mut bad_zip64_size = zip64_sentinel.clone();
    bad_zip64_size[cd_end + 40..cd_end + 48].copy_from_slice(&(cd_size + 1).to_le_bytes());
    ZipArchive::new(Cursor::new(&bad_zip64_size))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&bad_zip64_size, Some("invalid ZIP archive"));

    let mut bad_zip64_offset = zip64_exact.clone();
    bad_zip64_offset[cd_end + 48..cd_end + 56]
        .copy_from_slice(&((cd_start + 1) as u64).to_le_bytes());
    ZipArchive::new(Cursor::new(&bad_zip64_offset))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&bad_zip64_offset, Some("invalid ZIP archive"));

    // Mutated ZIP64 locator total disk count.
    let mut bad_total_disks = zip64_exact;
    bad_total_disks[cd_end + 72..cd_end + 76].copy_from_slice(&2_u32.to_le_bytes());
    ZipArchive::new(Cursor::new(&bad_total_disks))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&bad_total_disks, Some("invalid ZIP archive"));

    // Trailing bytes after ZIP64 EOCD32.
    let mut trailing_zip64 = zip64_sentinel;
    trailing_zip64.extend_from_slice(b"TAIL");
    run(&trailing_zip64, Some("invalid ZIP archive"));

    // EOCD32 0xFFFFFFFF size sentinel without any ZIP64 end record.
    let mut fake_sentinel = base.clone();
    let eocd32 = fake_sentinel.len() - 22;
    fake_sentinel[eocd32 + 12..eocd32 + 16].copy_from_slice(&u32::MAX.to_le_bytes());
    ZipArchive::new(Cursor::new(&fake_sentinel))
        .unwrap()
        .validate_header_consistency()
        .unwrap();
    run(&fake_sentinel, Some("invalid ZIP archive"));

    // Unix entry kinds other than a regular file: FIFO, character and block device, socket.
    let kind_pos = find_zip_header(&base, b"PK\x01\x02", 46, target.as_bytes());
    for (kind, expected) in [
        (0o100000_u32, None),
        (0o010000, Some("invalid ZIP member")),
        (0o020000, Some("invalid ZIP member")),
        (0o060000, Some("invalid ZIP member")),
        (0o140000, Some("invalid ZIP member")),
    ] {
        let mut special = base.clone();
        special[kind_pos + 38..kind_pos + 42]
            .copy_from_slice(&((kind | 0o644) << 16).to_le_bytes());
        run(&special, expected);
    }

    // Forbidden encryption and data-descriptor flags (both headers and local-only / central-only).
    let local_pos = find_zip_header(&base, b"PK\x03\x04", 30, target.as_bytes());
    let cd_pos = find_zip_header(&base, b"PK\x01\x02", 46, target.as_bytes());
    for bit in [0x0001_u16, 0x0008, 0x0040, 0x2000] {
        let mut both = base.clone();
        let lf = u16::from_le_bytes(both[local_pos + 6..local_pos + 8].try_into().unwrap()) | bit;
        let cf = u16::from_le_bytes(both[cd_pos + 8..cd_pos + 10].try_into().unwrap()) | bit;
        both[local_pos + 6..local_pos + 8].copy_from_slice(&lf.to_le_bytes());
        both[cd_pos + 8..cd_pos + 10].copy_from_slice(&cf.to_le_bytes());
        run(&both, Some("invalid ZIP archive"));
    }
    let mut local_only_flag = base.clone();
    let lf =
        u16::from_le_bytes(local_only_flag[local_pos + 6..local_pos + 8].try_into().unwrap())
            | 0x0040;
    local_only_flag[local_pos + 6..local_pos + 8].copy_from_slice(&lf.to_le_bytes());
    run(&local_only_flag, Some("invalid ZIP archive"));

    let mut cd_only_flag = base.clone();
    let cf =
        u16::from_le_bytes(cd_only_flag[cd_pos + 8..cd_pos + 10].try_into().unwrap()) | 0x0040;
    cd_only_flag[cd_pos + 8..cd_pos + 10].copy_from_slice(&cf.to_le_bytes());
    run(&cd_only_flag, Some("invalid ZIP archive"));

    // Unsupported compression method matching in both local and central headers.
    let mut bad_method = base.clone();
    bad_method[local_pos + 8..local_pos + 10].copy_from_slice(&99_u16.to_le_bytes());
    bad_method[cd_pos + 10..cd_pos + 12].copy_from_slice(&99_u16.to_le_bytes());
    run(&bad_method, Some("invalid ZIP member"));

    // Single-field 32-bit ZIP64 sentinel mismatches (only cd_comp32 or only cd_uncomp32 is MAX).
    for (field_off, val) in [(20usize, comp), (24usize, uncomp)] {
        let mut single_sentinel = base.clone();
        let pos = find_zip_header(&single_sentinel, b"PK\x01\x02", 46, target.as_bytes());
        single_sentinel[pos + field_off..pos + field_off + 4]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        let mut z64_8 = Vec::with_capacity(12);
        z64_8.extend_from_slice(&0x0001_u16.to_le_bytes());
        z64_8.extend_from_slice(&8_u16.to_le_bytes());
        z64_8.extend_from_slice(&u64::from(val).to_le_bytes());
        append_cd_extra(&mut single_sentinel, pos, target.len(), &z64_8);
        ZipArchive::new(Cursor::new(&single_sentinel))
            .unwrap()
            .validate_header_consistency()
            .unwrap();
        run(&single_sentinel, Some("invalid ZIP member"));
    }

    // Mutate only the 64-bit uncompressed or compressed size in a local ZIP64 extra field.
    for z64_field_off in [4usize, 12] {
        let mut bad_local_z64 = large.clone();
        let pos = find_zip_header(&bad_local_z64, b"PK\x03\x04", 30, target.as_bytes());
        let extra_start = pos + 30 + target.len();
        assert_eq!(&bad_local_z64[extra_start..extra_start + 2], &0x0001_u16.to_le_bytes());
        let orig = u64::from_le_bytes(
            bad_local_z64[extra_start + z64_field_off..extra_start + z64_field_off + 8]
                .try_into()
                .unwrap(),
        );
        bad_local_z64[extra_start + z64_field_off..extra_start + z64_field_off + 8]
            .copy_from_slice(&(orig + 1).to_le_bytes());
        run(&bad_local_z64, Some("invalid ZIP member"));
    }
}

#[test]
fn accepts_0_9_1_through_0_9_7_and_0_9_9_and_0_9_10_distributions_and_rejects_unlisted_versions() {
    let scratch = Scratch::new();
    let license = include_bytes!("../LICENSE").as_slice();
    let notice = include_bytes!("../THIRD_PARTY_NOTICES.md").as_slice();
    let private = scratch.0.join("private");
    fs::create_dir(&private).unwrap();

    let run = |path: &Path,
               pin: &str,
               inventory: &Path,
               inventory_pin: &str,
               expected: Result<&str, &str>| {
        let output = Command::new(env!("CARGO_BIN_EXE_check_permissions"))
            .env("TMPDIR", &private)
            .arg(CHECKER)
            .arg(path)
            .arg(pin)
            .arg(inventory)
            .arg(inventory_pin)
            .output()
            .unwrap();
        assert_eq!(fs::read_dir(&private).unwrap().count(), 0, "left unpacked files behind");
        match expected {
            Ok(destination) => {
                assert!(
                    output.status.success(),
                    "{destination}: {output:?}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(
                    output.stdout,
                    format!("Matched private {destination} inventory\n").as_bytes()
                );
            }
            Err(reason) => {
                assert_eq!(output.status.code(), Some(2), "{reason}: {output:?}");
                assert_eq!(
                    output.stderr,
                    format!("BLOCKED {reason}\n").as_bytes(),
                    "{reason}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(output.stdout.is_empty());
            }
        }
    };

    let sdist_inventory = scratch.0.join("sdist-inventory.json");
    let mut sdist_list: Value =
        serde_json::from_str(include_str!("../rights/notices.json")).unwrap();
    sdist_list["destination"] = json!("sdist");
    let sdist_reviewed = serde_json::to_vec(&sdist_list).unwrap();
    let sdist_inv_pin = format!("{:x}", Sha256::digest(&sdist_reviewed));
    fs::write(&sdist_inventory, &sdist_reviewed).unwrap();

    let build_sdist = |prefix: &str| -> Vec<u8> {
        let mut tar = tar::Builder::new(Vec::new());
        let mut dir = tar::Header::new_gnu();
        dir.set_entry_type(tar::EntryType::Directory);
        dir.set_path(prefix).unwrap();
        dir.set_size(0);
        dir.set_cksum();
        tar.append(&dir, b"".as_slice()).unwrap();
        for (name, data) in [("LICENSE", license), ("THIRD_PARTY_NOTICES.md", notice)] {
            let mut header = tar::Header::new_gnu();
            header.set_path(format!("{prefix}{name}")).unwrap();
            header.set_size(data.len() as u64);
            header.set_cksum();
            tar.append(&header, data).unwrap();
        }
        let tar_bytes = tar.into_inner().unwrap();
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&tar_bytes).unwrap();
        gz.finish().unwrap()
    };

    let mut last = None;

    for (version, prior_version) in [
        ("0.9.1", "0.9.0"),
        ("0.9.2", "0.9.1"),
        ("0.9.3", "0.9.2"),
        ("0.9.4", "0.9.3"),
        ("0.9.5", "0.9.4"),
        ("0.9.6", "0.9.5"),
        ("0.9.7", "0.9.6"),
        ("0.9.9", "0.9.7"),
        ("0.9.10", "0.9.9"),
    ] {
        let wheel_prefix = format!("torchzimtohrli-{version}.dist-info/licenses/");
        let wheel_inventory = scratch.0.join(format!("wheel-inventory-{version}.json"));
        let mut wheel_list: Value =
            serde_json::from_str(include_str!("../rights/notices.json")).unwrap();
        wheel_list["destination"] = json!("wheel");
        for file in wheel_list["files"].as_array_mut().unwrap() {
            file["path"] = json!(format!("{wheel_prefix}{}", file["path"].as_str().unwrap()));
        }
        let wheel_reviewed = serde_json::to_vec(&wheel_list).unwrap();
        let wheel_inv_pin = format!("{:x}", Sha256::digest(&wheel_reviewed));
        fs::write(&wheel_inventory, &wheel_reviewed).unwrap();

        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default();
        zip.add_directory(&wheel_prefix, options).unwrap();
        for (name, data) in [("LICENSE", license), ("THIRD_PARTY_NOTICES.md", notice)] {
            zip.start_file(format!("{wheel_prefix}{name}"), options)
                .unwrap();
            zip.write_all(data).unwrap();
        }
        let wheel_bytes = zip.finish().unwrap().into_inner();
        let wheel_pin = format!("{:x}", Sha256::digest(&wheel_bytes));
        let wheel = scratch
            .0
            .join(format!("torchzimtohrli-{version}-py3-none-any.whl"));
        fs::write(&wheel, &wheel_bytes).unwrap();
        run(
            &wheel,
            &wheel_pin,
            &wheel_inventory,
            &wheel_inv_pin,
            Ok("wheel"),
        );

        let sdist_bytes = build_sdist(&format!("torchzimtohrli-{version}/"));
        let sdist_pin = format!("{:x}", Sha256::digest(&sdist_bytes));
        let sdist = scratch.0.join(format!("torchzimtohrli-{version}.tar.gz"));
        fs::write(&sdist, &sdist_bytes).unwrap();
        run(
            &sdist,
            &sdist_pin,
            &sdist_inventory,
            &sdist_inv_pin,
            Ok("sdist"),
        );

        let wrong_prefix_bytes = build_sdist(&format!("torchzimtohrli-{prior_version}/"));
        let wrong_prefix_pin = format!("{:x}", Sha256::digest(&wrong_prefix_bytes));
        fs::write(&sdist, &wrong_prefix_bytes).unwrap();
        run(
            &sdist,
            &wrong_prefix_pin,
            &sdist_inventory,
            &sdist_inv_pin,
            Err("unexpected directory"),
        );

        // Restore valid sdist and confirm recovery.
        fs::write(&sdist, &sdist_bytes).unwrap();
        run(
            &sdist,
            &sdist_pin,
            &sdist_inventory,
            &sdist_inv_pin,
            Ok("sdist"),
        );

        // The same wheel under the previous release's file name keeps this
        // release's `.dist-info`, so the reviewed inventory still matches it.
        let renamed = scratch
            .0
            .join(format!("torchzimtohrli-{prior_version}-py3-none-any.whl"));
        fs::write(&renamed, &wheel_bytes).unwrap();
        run(
            &renamed,
            &wheel_pin,
            &wheel_inventory,
            &wheel_inv_pin,
            Err("wheel name disagrees with its version"),
        );

        last = Some((
            wheel_bytes,
            wheel_pin,
            wheel_inventory,
            wheel_inv_pin,
            sdist_bytes,
            sdist_pin,
        ));
    }

    let (
        last_wheel_bytes,
        last_wheel_pin,
        last_wheel_inv,
        last_wheel_inv_pin,
        last_sdist_bytes,
        last_sdist_pin,
    ) = last.unwrap();

    // Negative unlisted, prerelease, and sentinel wheel and sdist controls.
    for bad_version in [
        "0.9.11", "0.9.10rc1", "0.9.9rc1", "0.9.8", "0.9.8rc1", "0.9.7rc1", "0.9.6rc1", "0.9.5rc1", "0.9.4rc1", "0.9.3rc1", "0.9.2rc1", "0.0.0",
    ] {
        let bad_wheel = scratch
            .0
            .join(format!("torchzimtohrli-{bad_version}-py3-none-any.whl"));
        fs::write(&bad_wheel, &last_wheel_bytes).unwrap();
        run(
            &bad_wheel,
            &last_wheel_pin,
            &last_wheel_inv,
            &last_wheel_inv_pin,
            Err("unexpected distribution name"),
        );

        let bad_sdist = scratch
            .0
            .join(format!("torchzimtohrli-{bad_version}.tar.gz"));
        fs::write(&bad_sdist, &last_sdist_bytes).unwrap();
        run(
            &bad_sdist,
            &last_sdist_pin,
            &sdist_inventory,
            &sdist_inv_pin,
            Err("unexpected distribution name"),
        );
    }
}
