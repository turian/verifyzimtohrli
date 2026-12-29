//! Consume the devbox pinned-archives v1 export in a fresh release scratch directory.
use super::devbox_receipt::{REPOSITORY, is_sha1, is_sha256};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::{parse_record, parse_unique_value};

#[path = "../verification/feed.rs"]
mod feed;
use feed::feed;

const MANIFEST: &[u8] = include_bytes!("../.devbox/pinned-archives.json");
const RECEIPT: &str = "pinned-archives.receipt.json";
const MAX_BYTES: u64 = 16 << 30;
type Check<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema_version: u32,
    repo: String,
    rev: String,
    manifest_path: String,
    manifest_sha256: String,
    total_bytes: u64,
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    name: String,
    kind: String,
    url: String,
    rev: Option<String>,
    tree: Option<String>,
    depth: Option<u32>,
    output_file: String,
    sha256: String,
    size_bytes: u64,
    parts_file: Option<String>,
    #[serde(default)]
    parts: Vec<Part>,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Part {
    file: String,
    sha256: String,
    size_bytes: u64,
}

fn digest(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

fn metadata(path: &Path) -> Check<Vec<u8>> {
    let info = fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !info.is_file() || info.len() > 1 << 20 {
        return Err(format!("invalid metadata file {}", path.display()).into());
    }
    Ok(fs::read(path)?)
}

fn manifest(bytes: &[u8]) -> Check<Vec<Value>> {
    let mut doc = parse_unique_value(bytes)?;
    if doc["schema_version"] != 1 {
        return Err("unsupported archive manifest".into());
    }
    let pins: Vec<Value> = serde_json::from_value(doc["entries"].take())?;
    let mut names = BTreeSet::new();
    if pins.is_empty() {
        return Err("empty archive manifest".into());
    }
    for pin in &pins {
        let name = pin["name"].as_str().ok_or("missing archive name")?;
        let valid = match pin["kind"].as_str() {
            Some("git") => {
                pin["tree"].as_str().is_some_and(is_sha1)
                    && pin["rev"].as_str().is_some_and(is_sha1)
            }
            Some("file") => pin["sha256"].as_str().is_some_and(is_sha256),
            _ => false,
        };
        if !valid
            || !name
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._+-".contains(&b))
            || !names.insert(name.to_ascii_lowercase())
        {
            return Err(format!("invalid or duplicate archive pin {name}").into());
        }
    }
    Ok(pins)
}

// The manifest can assign a local name different from the URL basename.
pub(super) fn file_name(url: &str) -> Result<String, String> {
    let pins = manifest(MANIFEST).map_err(|e| e.to_string())?;
    let mut files = pins
        .iter()
        .filter(|p| p["kind"] == "file" && p["url"] == url);
    let (Some(pin), None) = (files.next(), files.next()) else {
        return Err(format!("expected one staged file for {url}"));
    };
    Ok(pin["name"]
        .as_str()
        .ok_or("missing archive name")?
        .to_owned())
}

impl Entry {
    fn matches(&self, pin: &Value) -> bool {
        if pin["name"] != self.name
            || pin["url"] != self.url
            || pin["kind"] != self.kind
            || pin.get("size_bytes").is_some_and(|s| s != self.size_bytes)
        {
            return false;
        }
        match self.kind.as_str() {
            "file" => {
                self.output_file == self.name
                    && self.sha256 == pin["sha256"]
                    && self.depth.is_none()
                    && self.rev.is_none()
                    && self.tree.is_none()
            }
            "git" => {
                self.output_file == format!("{}.tar", self.name)
                    && self.depth == Some(1)
                    && self.rev.as_deref() == pin["rev"].as_str()
                    && self.tree.as_deref() == pin["tree"].as_str()
            }
            _ => false,
        }
    }

    fn join(&self, input: &Path, dest: &Path) -> Check<()> {
        let name = &self.output_file;
        let mut out = File::create_new(dest.join(name))?;
        let mut whole = Sha256::new();
        let mut copy = |file: &str, bytes: u64, sha: &str| -> Check<()> {
            let path = input.join(file);
            let info = fs::symlink_metadata(&path).map_err(|e| format!("{file}: {e}"))?;
            if !info.is_file() || info.len() != bytes {
                return Err(format!("invalid staged file or size for {file}").into());
            }
            let mut source = File::open(path)?;
            let mut part = Sha256::new();
            let mut buffer = [0; 64 * 1024];
            loop {
                let n = source.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                part.update(&buffer[..n]);
                whole.update(&buffer[..n]);
                out.write_all(&buffer[..n])?;
            }
            if to_hex(part.finalize()) != sha {
                return Err(format!("digest mismatch for {file}").into());
            }
            Ok(())
        };
        if self.parts.is_empty() && self.parts_file.is_none() {
            copy(name, self.size_bytes, &self.sha256)?;
        } else {
            let sidecar = format!("{name}.parts.json");
            if self.parts_file.as_ref() != Some(&sidecar)
                || self.parts.is_empty()
                || parse_unique_value(&metadata(&input.join(sidecar))?)?
                    != json!({
                        "schema_version": 1, "name": name, "size_bytes": self.size_bytes,
                        "sha256": self.sha256, "parts": self.parts
                    })
            {
                return Err(format!("invalid split archive metadata for {name}").into());
            }
            let mut remaining = self.size_bytes;
            for (i, part) in self.parts.iter().enumerate() {
                if part.file != format!("{name}.part-{:04}", i + 1) || part.size_bytes == 0 {
                    return Err(format!("invalid part sequence for {name}").into());
                }
                remaining = remaining
                    .checked_sub(part.size_bytes)
                    .ok_or("oversized parts")?;
                copy(&part.file, part.size_bytes, &part.sha256)?;
            }
        }
        if out.metadata()?.len() != self.size_bytes
            || to_hex(whole.finalize()) != self.sha256
        {
            return Err(format!("reassembled digest or size mismatch for {name}").into());
        }
        Ok(())
    }
}

fn stage(input: &Path, dest: &Path, head: &str, pins: &[u8]) -> Check<String> {
    let bytes = metadata(&input.join(RECEIPT))?;
    let receipt: Receipt = parse_record(&bytes)?;
    let entries = manifest(pins)?;
    if receipt.schema_version != 1
        || receipt.repo != REPOSITORY
        || !is_sha1(head)
        || receipt.rev != head
        || receipt.manifest_path != ".devbox/pinned-archives.json"
        || receipt.manifest_sha256 != digest(pins)
        || receipt.entries.len() != entries.len()
        || receipt.total_bytes > MAX_BYTES
        || receipt
            .entries
            .iter()
            .try_fold(0u64, |n, e| n.checked_add(e.size_bytes))
            != Some(receipt.total_bytes)
    {
        return Err("staged receipt differs from this revision, manifest or inventory".into());
    }
    fs::create_dir_all(dest)?;
    for (entry, pin) in receipt.entries.iter().zip(&entries) {
        if !entry.matches(pin) {
            return Err(format!("staged receipt differs from pin {}", pin["name"]).into());
        }
        entry.join(input, dest)?;
    }
    Ok(digest(&bytes))
}

pub fn prepare(input: &Path, dest: &Path, head: &str) -> Result<String, String> {
    stage(input, dest, head, MANIFEST).map_err(|e| format!("staged archives: {e}"))
}

// Reconstruct each clone exclusively from its pack data. In particular, neither
// the producer's Git configuration nor any loose working files become inputs.
fn checkout(archive: &Path, dir: &Path, pin: &Value) -> Check<()> {
    let rev = pin["rev"].as_str().ok_or("missing revision")?;
    let url = pin["url"].as_str().ok_or("missing origin")?;
    fs::create_dir(dir)?;
    let git = |args: &[&str]| -> Check<String> {
        let result = Command::new("git").current_dir(dir).args(args).output()?;
        if !result.status.success() {
            return Err(format!(
                "git {}: {}",
                args[0],
                String::from_utf8_lossy(&result.stderr)
            )
            .into());
        }
        Ok(String::from_utf8(result.stdout)?.trim().to_owned())
    };
    git(&["init", "-q", "--template="])?;
    let mut tar = tar::Archive::new(File::open(archive)?);
    for file in tar.entries()? {
        let mut file = file?;
        let path = file.path()?;
        if path.parent() != Some(Path::new(".git/objects/pack"))
            || path.extension().is_none_or(|ext| ext != "pack")
        {
            continue;
        }
        if !file.header().entry_type().is_file() {
            return Err("invalid Git pack entry".into());
        }
        let mut pack = Vec::new();
        file.read_to_end(&mut pack)?;
        let mut index = Command::new("git");
        index
            .current_dir(dir)
            .args(["index-pack", "--stdin"])
            .stdout(Stdio::null());
        if !feed(&mut index, &pack)?.status.success() {
            return Err("Git pack rejected".into());
        }
    }
    fs::write(dir.join(".git/shallow"), format!("{rev}\n"))?;
    git(&["fsck", "--full", "--no-reflogs", rev])?;
    if git(&["rev-parse", &format!("{rev}^{{tree}}")])? != pin["tree"] {
        return Err(format!("tree differs from pin for {}", pin["name"]).into());
    }
    git(&["remote", "add", "origin", url])?;
    git(&["checkout", "--quiet", "--detach", rev])?;
    if git(&["rev-parse", "HEAD"])? != rev {
        return Err("dependency checkout changed revision".into());
    }
    Ok(())
}

fn restore(dest: &Path, backend: &Path) -> Check<()> {
    let lake = parse_unique_value(&metadata(&backend.join("lake-manifest.json"))?)?;
    let packages = lake["packages"].as_array().ok_or("missing Lake packages")?;
    let pins = manifest(MANIFEST)?;
    let git_pins: Vec<_> = pins.iter().filter(|p| p["kind"] == "git").collect();
    if lake["packagesDir"] != ".lake/packages" || packages.len() != git_pins.len() {
        return Err("Lake dependency inventory has changed".into());
    }
    let root = backend.join(".lake/packages");
    fs::create_dir_all(&root)?;
    for pin in git_pins {
        let name = pin["name"].as_str().unwrap();
        if !packages.iter().any(|p| {
            p["name"] == name
                && p["type"] == "git"
                && p["url"] == pin["url"]
                && p["rev"] == pin["rev"]
        }) {
            return Err(format!("Lake pin differs for {name}").into());
        }
        checkout(&dest.join(format!("{name}.tar")), &root.join(name), pin)
            .map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}

pub fn install_packages(dest: &Path, backend: &Path) -> Result<(), String> {
    restore(dest, backend).map_err(|e| format!("staged Lake packages: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ScratchDir,
        devbox_receipt::{
            CFF_SCHEMA_SHA256, CFF_SCHEMA_URL, JSONSCHEMA_CLI_SHA256, JSONSCHEMA_CLI_URL, RepoPins,
        },
    };

    #[test]
    fn manifest_tracks_the_reference_and_toolchain_pins() {
        let pins = RepoPins::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        let inputs = manifest(MANIFEST).unwrap();
        let find = |name: &str| inputs.iter().find(|p| p["name"] == name).expect(name);
        let lean = &pins.lean_version;
        assert_eq!(
            find(&format!("lean-{lean}-linux.tar.zst"))["sha256"],
            pins.lean_archive_sha256
        );
        assert_eq!(
            find("aeneas-linux-x86_64.tar.gz")["sha256"],
            pins.aeneas_sha256
        );
        assert_eq!(find("mathlib")["rev"], pins.mathlib_revision);
        assert_eq!(
            find("charon-pin")["url"],
            format!(
                "https://raw.githubusercontent.com/AeneasVerif/aeneas/{}/charon-pin",
                pins.aeneas_revision
            )
        );
        let rust = format!("channel-rust-{}.toml", pins.rust_channel);
        assert_eq!(
            find(&rust)["url"],
            format!("https://static.rust-lang.org/dist/{rust}")
        );
        let date = pins.charon_rust.strip_prefix("nightly-").unwrap();
        assert_eq!(
            find(&format!("channel-rust-nightly-{date}.toml"))["url"],
            format!("https://static.rust-lang.org/dist/{date}/channel-rust-nightly.toml")
        );
        let refs = parse_unique_value(include_bytes!("../adapters/reference/pins.json")).unwrap();
        for key in ["google", "highway", "python"] {
            let source = &refs["downloads"][key];
            assert!(
                inputs
                    .iter()
                    .any(|p| p["url"] == source["url"] && p["sha256"] == source["sha256"]),
                "{key}"
            );
        }
        for (url, sha) in [
            (CFF_SCHEMA_URL, CFF_SCHEMA_SHA256),
            (JSONSCHEMA_CLI_URL, JSONSCHEMA_CLI_SHA256),
        ] {
            assert!(
                inputs.iter().any(|p| p["url"] == url && p["sha256"] == sha),
                "{url}"
            );
        }

        // Freeze the backend release hash and sorted dependency list observed in
        // backends/lean/lake-manifest.json, with trees from the staged clones.
        // install_packages also compares against the actual backend at run time.
        let mut rows: Vec<_> = inputs
            .iter()
            .filter(|p| p["kind"] == "git")
            .map(|pin| {
                ["name", "url", "rev", "tree"]
                    .map(|k| pin[k].as_str().unwrap())
                    .join("\t")
            })
            .collect();
        rows.sort();
        let snapshot = format!("{}\n{}\n", pins.aeneas_sha256, rows.join("\n"));
        assert_eq!(
            digest(snapshot.as_bytes()),
            "8bdfe0ba66c421412bed76e8b2236417efc8512d77f8ec73c8e6119ff276ca00"
        );
    }

    #[test]
    fn reassembly_binds_the_commit_manifest_and_each_byte() {
        let scratch = ScratchDir::new("archives").unwrap();
        let input = scratch.path();
        let head = "a".repeat(40);
        let pin = json!({"name":"archive","url":"https://github.com/example/pin","kind":"file","sha256":digest(b"abc")});
        let pins = serde_json::to_vec(&json!({"schema_version":1,"entries":[pin]})).unwrap();
        let mut item = pin;
        item["output_file"] = json!("archive");
        item["size_bytes"] = json!(3);
        item["parts_file"] = json!("archive.parts.json");
        item["parts"] = json!([
            {"file":"archive.part-0001","size_bytes":1,"sha256":digest(b"a")},
            {"file":"archive.part-0002","size_bytes":2,"sha256":digest(b"bc")}
        ]);
        let side = json!({"name":"archive","schema_version":1,"size_bytes":3,"sha256":item["sha256"],"parts":item["parts"]});
        let receipt = json!({"repo":REPOSITORY, "schema_version":1, "rev":head,
            "manifest_path":".devbox/pinned-archives.json","manifest_sha256":digest(&pins),"total_bytes":3,"entries":[item]});
        let save =
            |name: &str, data: &Value| fs::write(input.join(name), data.to_string()).unwrap();
        let run = |name: &str| stage(input, &input.join(name), &head, &pins);
        let mut single = receipt.clone();
        let record = single["entries"][0].as_object_mut().unwrap();
        record.remove("parts");
        record.remove("parts_file");
        save(RECEIPT, &single);
        fs::write(input.join("archive"), b"abc").unwrap();
        run("single").unwrap();
        fs::write(input.join("archive"), b"abcd").unwrap();
        assert!(run("overlong").is_err());
        fs::remove_file(input.join("archive")).unwrap();

        save(RECEIPT, &receipt);
        save("archive.parts.json", &side);
        fs::write(input.join("archive.part-0001"), b"a").unwrap();
        assert!(run("missing").is_err());
        fs::write(input.join("archive.part-0002"), b"bc").unwrap();
        assert_eq!(run("good").unwrap(), digest(receipt.to_string().as_bytes()));
        assert_eq!(fs::read(input.join("good/archive")).unwrap(), b"abc");
        assert!(stage(input, &input.join("wrong-head"), &"b".repeat(40), &pins).is_err());
        let mut drift = receipt.clone();
        drift["manifest_sha256"] = json!("b".repeat(64));
        save(RECEIPT, &drift);
        assert!(run("drift").is_err());
        save(RECEIPT, &receipt);
        fs::write(input.join("archive.part-0002"), b"cb").unwrap();
        assert!(run("part").is_err());

        // Updating both descriptions of the parts cannot change the whole-file pin.
        let mut altered = side;
        altered["parts"][1]["sha256"] = json!(digest(b"cb"));
        let mut forged = receipt;
        forged["entries"][0]["parts"] = altered["parts"].clone();
        save(RECEIPT, &forged);
        save("archive.parts.json", &altered);
        assert!(
            run("whole")
                .unwrap_err()
                .to_string()
                .contains("reassembled")
        );
        forged["entries"][0]["sha256"] = json!(digest(b"acb"));
        altered["sha256"] = json!(digest(b"acb"));
        save(RECEIPT, &forged);
        save("archive.parts.json", &altered);
        assert!(
            run("pin")
                .unwrap_err()
                .to_string()
                .contains("differs from pin")
        );
    }

    #[test]
    fn a_rejected_git_pack_is_reported_even_when_git_stops_reading_early() {
        let scratch = ScratchDir::new("rejected-pack").unwrap();
        let archive = scratch.path().join("dep.tar");
        // More bytes than a pipe holds, so Git stops before it has read them all.
        let junk = vec![b'x'; 1 << 20];
        let mut tar = tar::Builder::new(File::create_new(&archive).unwrap());
        let mut header = tar::Header::new_gnu();
        header.set_size(junk.len() as u64);
        header.set_mode(0o644);
        tar.append_data(&mut header, ".git/objects/pack/data.pack", junk.as_slice())
            .unwrap();
        tar.finish().unwrap();
        let pin = json!({"url":"https://github.com/example/dep","rev":"0","tree":"0"});
        let error = checkout(&archive, &scratch.path().join("dep"), &pin).unwrap_err();
        assert_eq!(error.to_string(), "Git pack rejected");
    }

    /// Git accepts this empty pack, so only the entry's type is wrong.
    #[test]
    fn a_git_pack_must_be_a_regular_file() {
        let scratch = ScratchDir::new("special-pack").unwrap();
        let pack = Command::new("git").args(["pack-objects", "--stdout"]).stdin(Stdio::null()).output().unwrap().stdout;
        assert!(pack.starts_with(b"PACK"));
        let pin = json!({"url":"https://github.com/example/dep","rev":"0","tree":"0"});
        for (kind, refused) in [(tar::EntryType::Regular, false), (tar::EntryType::Continuous, true), (tar::EntryType::Symlink, true)] {
            let archive = scratch.path().join(format!("{kind:?}.tar"));
            let mut tar = tar::Builder::new(File::create_new(&archive).unwrap());
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(kind);
            header.set_size(pack.len() as u64);
            header.set_mode(0o644);
            tar.append_data(&mut header, ".git/objects/pack/data.pack", pack.as_slice()).unwrap();
            tar.finish().unwrap();
            let error = checkout(&archive, &scratch.path().join(format!("{kind:?}")), &pin).unwrap_err();
            assert_eq!(error.to_string() == "invalid Git pack entry", refused, "{kind:?}: {error}");
        }
    }

    #[test]
    fn lake_checkout_uses_the_pinned_tree_and_ignores_other_tar_members() {
        let scratch = ScratchDir::new("lake-checkout").unwrap();
        let dir = scratch.path();
        let git = |args: &[&str]| {
            let out = Command::new("git")
                .current_dir(dir)
                .args(args)
                .output()
                .unwrap();
            assert!(out.status.success(), "git {args:?}");
            out.stdout
        };
        git(&["init", "-q", "--template="]);
        fs::write(dir.join("source"), "pinned").unwrap();
        git(&["add", "source"]);
        git(&[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ]);
        let packed = git(&["pack-objects", "--all", "--stdout"]);
        let archive = dir.join("dep.tar");
        let mut tar = tar::Builder::new(File::create_new(&archive).unwrap());
        for (path, data) in [
            (".git/objects/pack/data.pack", packed.as_slice()),
            ("source", b"wrong".as_slice()),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            tar.append_data(&mut header, path, data).unwrap();
        }
        tar.finish().unwrap();
        let hash = |refspec| {
            String::from_utf8(git(&["rev-parse", refspec]))
                .unwrap()
                .trim()
                .to_owned()
        };
        let mut pin = json!({"url":"https://github.com/example/dep","rev":hash("HEAD"),"tree":hash("HEAD^{tree}")});
        checkout(&archive, &dir.join("good"), &pin).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("good/source")).unwrap(),
            "pinned"
        );
        pin["tree"] = json!("0".repeat(40));
        assert!(
            checkout(&archive, &dir.join("bad"), &pin)
                .unwrap_err()
                .to_string()
                .contains("tree differs")
        );
    }
}
