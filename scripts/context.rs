//! Print selected audit sources together as UTF-8 text for private review.
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const REPO: &str = "verifyzimtohrli";
const OPTIONS: &str =
    "-h --help --paper --latex --core --reference --google --sources --repo --all";
const HELP: &str = "usage: context [-h] [--paper] [--latex] [--core] [--reference] [--sources]
               [--repo] [--all]

Print selected audit sources together as UTF-8 text for private review.

options:
  -h, --help            show this help message and exit
  --paper               arXiv v1 PDF text (needs pdftotext)
  --latex               original TeX and bibliography
  --core                only Google's zimtohrli.h and .cc
  --reference, --google
                        Google source and tests
  --sources             both paper formats and full source
  --repo                verifier files at the local Git HEAD
  --all                 combine --sources and --repo
";

// Drain stdout while feeding stdin. A PDF or a tar stream can fill both pipes.
fn output(cmd: &mut Command, data: &[u8]) -> Result<Vec<u8>> {
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let (out, written) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(data));
        (child.wait_with_output(), writer.join().unwrap())
    });
    let out = out?;
    if !out.status.success() {
        let args = std::iter::once(cmd.get_program())
            .chain(cmd.get_args())
            .map(|s| format!("'{}'", s.to_string_lossy()))
            .collect::<Vec<_>>()
            .join(", ");
        if let Some(code) = out.status.code() {
            return Err(
                format!("context: Command [{args}] returned non-zero exit status {code}.").into(),
            );
        }
        return Err(format!("context: {cmd:?} exited with {}", out.status).into());
    }
    written?;
    Ok(out.stdout)
}

fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>> {
    output(Command::new("git").current_dir(root).args(args), &[])
}

fn sha256(data: &[u8]) -> Result<String> {
    let hash = output(Command::new("shasum").args(["-a", "256"]), data)?;
    Ok(String::from_utf8(hash)?
        .split_whitespace()
        .next()
        .ok_or("Missing SHA-256")?
        .to_owned())
}

fn valid_source_pin(url: &str, digest: &str) -> bool {
    url.starts_with("https://")
        && digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn fetch_in(url: &str, digest: &str, cache: &Path) -> Result<Vec<u8>> {
    if !valid_source_pin(url, digest) {
        return Err("Invalid source pin".into());
    }
    let path = cache.join(digest);
    let cached = path.try_exists()?;
    let data = if cached {
        fs::read(&path)?
    } else {
        eprintln!("Fetching {url}");
        let mut curl = Command::new("curl");
        curl.args(["-q", "-fsSL", "--proto", "=https", "--max-time", "90"])
            .args(["--retry", "7", "--retry-max-time", "180", url]);
        output(&mut curl, &[])?
    };
    if sha256(&data)? != digest {
        return Err(format!(
            "SHA-256 mismatch for {url}. Check {} before retrying.",
            path.display()
        )
        .into());
    }
    if !cached {
        fs::create_dir_all(cache)?;
        fs::File::create_new(path)?.write_all(&data)?;
    }
    Ok(data)
}

fn fetch(url: &str, digest: &str) -> Result<Vec<u8>> {
    let cache = env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|p| p.join(".cache")))
        .ok_or("Missing cache directory")?
        .join(REPO);
    fetch_in(url, digest, &cache)
}

fn pdf(data: &[u8]) -> Result<String> {
    let text = output(
        Command::new("pdftotext").args(["-enc", "UTF-8", "-", "-"]),
        data,
    )?;
    if text.iter().all(|b| b.is_ascii_whitespace() || *b == 11) {
        return Err("No extractable PDF text".into());
    }
    Ok(String::from_utf8(text)?.replace('\x0c', "\n\n"))
}

fn notebook(data: &[u8]) -> Result<String> {
    // Source may be one string or an array of fragments. Never read saved outputs.
    str::from_utf8(data)?;
    let fields = output(
        Command::new("jq").args([
            "-j",
            r#".cells[] | .cell_type, "\u0000", (.source | strings, arrays[]), "\u0000""#,
        ]),
        data,
    )?;
    let mut cells = Vec::new();
    let mut fields = str::from_utf8(&fields)?.split_terminator('\0');
    while let Some(kind) = fields.next() {
        let source = fields.next().ok_or("Missing notebook cell source")?;
        cells.push(if kind == "code" {
            format!("# %%\n{source}")
        } else {
            format!("# %% [{kind}]\n# {}", source.replace('\n', "\n# "))
        });
    }
    Ok(cells.join("\n\n"))
}

// Ask tar for the names, regular-file sizes and concatenated bytes in archive
// order. Never extract paths onto disk. Only selected external notebooks change.
fn archive(data: &[u8], select: Option<&dyn Fn(&str) -> bool>) -> Result<String> {
    let tar = |mode: &str| {
        let mut cmd = Command::new("tar");
        cmd.arg("--numeric-owner");
        if data.starts_with(&[0x1f, 0x8b]) {
            cmd.arg("-z");
        }
        output(cmd.args([mode, "-"]), data)
    };
    let names = String::from_utf8(tar("-tf")?)?;
    let listing = String::from_utf8(tar("-tvf")?)?;
    let contents = tar("-xOf")?;
    let mut rest = contents.as_slice();
    let mut files = Vec::new();
    let mut rows = listing.lines();
    for name in names.lines() {
        let row = rows.next().ok_or("Incomplete tar listing")?;
        if !row.starts_with('-') {
            continue;
        }
        // GNU tar prints uid/gid, bsdtar prints link count, uid and gid.
        let mut fields = row.split_ascii_whitespace().skip(1);
        let owner = fields.next().ok_or("Missing tar owner")?;
        let size = fields
            .nth(if owner.contains('/') { 0 } else { 2 })
            .ok_or("Missing tar size")?
            .parse()?;
        let (bytes, next) = rest.split_at_checked(size).ok_or("Truncated archive")?;
        rest = next;
        if select.is_some_and(|matches| !matches(name)) {
            continue;
        }
        if select.is_some() && name.ends_with(".ipynb") {
            files.push(format!(
                "===== {name} (Python cells) =====\n{}",
                notebook(bytes)?
            ));
        } else {
            // The verifier follows the commit, including new directories and file types.
            // Keep binary fixtures visible without inserting bytes into the text stream.
            let body = match str::from_utf8(bytes) {
                Ok(text) if !bytes.contains(&0) => text.to_owned(),
                _ if select.is_none() => format!("[binary omitted, {size} bytes]"),
                _ => return Err(format!("Expected reference text in {name}").into()),
            };
            files.push(format!("===== {name} =====\n{body}"));
        }
    }
    if rows.next().is_some() || !rest.is_empty() {
        return Err("Inconsistent tar listing".into());
    }
    Ok(files.join("\n\n"))
}

fn section(
    title: &str,
    url: &str,
    digest: &str,
    render: impl FnOnce(&[u8]) -> Result<String>,
) -> Result<String> {
    let text = render(&fetch(url, digest)?)?;
    if text.trim().is_empty() {
        return Err(format!("No matching files in {url}").into());
    }
    Ok(format!(
        "===== {title} =====\n{url}\nSHA-256 {digest}\n\n{text}"
    ))
}

fn usage(message: String) -> ! {
    eprintln!(
        "{}\ncontext: error: {message}",
        HELP.split("\n\n").next().unwrap()
    );
    std::process::exit(2)
}

fn run() -> Result<String> {
    let mut flags = Vec::new();
    for arg in env::args().skip(1) {
        let (key, value) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(k, v)| (k, Some(v)));
        let options: Vec<_> = OPTIONS
            .split_ascii_whitespace()
            .filter(|o| *o == key || key.len() > 2 && key.starts_with("--") && o.starts_with(key))
            .collect();
        let option = match options.as_slice() {
            ["--help" | "-h"] => return Ok(HELP.into()),
            [option] => *option,
            [] => usage(format!("unrecognized arguments: {arg}")),
            _ => usage(format!(
                "ambiguous option: {key} could match {}",
                options.join(", ")
            )),
        };

        if let Some(value) = value {
            usage(format!(
                "argument {option}: ignored explicit argument '{value}'"
            ));
        }
        flags.push(option);
    }
    if flags.is_empty() {
        return Ok(HELP.into());
    }
    let has = |name: &str| flags.contains(&name);
    let sources = has("--sources") || has("--all");
    // Compile with an absolute source path. Leave the caller's cwd unchanged.
    let root = Path::new(file!())
        .ancestors()
        .nth(2)
        .unwrap()
        .canonicalize()?;
    let revision = if has("--repo") || has("--all") {
        let top = String::from_utf8(git(&root, &["rev-parse", "--show-toplevel"])?)?;
        if Path::new(top.trim()).canonicalize()? != root {
            return Err("Run context from the verifier checkout".into());
        }
        Some(
            String::from_utf8(git(&root, &["rev-parse", "HEAD"])?)?
                .trim()
                .to_owned(),
        )
    } else {
        None
    };
    let mut parts = Vec::new();

    if has("--paper") || sources {
        parts.push(section(
            "Alakuijala et al. · Zimtohrli v1 · CC BY 4.0 · extracted PDF text",
            "https://arxiv.org/pdf/2509.26133v1",
            "6c77ff65c63dd5206f4e887531d63b37829e366530332370fef3443802ebe7e5",
            pdf,
        )?);
    }
    if has("--latex") || sources {
        parts.push(section(
            "Alakuijala et al. · Zimtohrli v1 · CC BY 4.0 · LaTeX",
            "https://arxiv.org/src/2509.26133v1",
            "0facedb054827c86b7fe8a991697c819fb1ce564088f33ae28653421656319f5",
            |data| {
                archive(
                    data,
                    Some(&|n| n.ends_with(".tex") || n.ends_with(".bbl") || n == "refs.bib"),
                )
            },
        )?);
    }
    let full = has("--reference") || has("--google") || sources;
    if has("--core") || full {
        const PINS: &str = "adapters/reference/pins.json";
        let raw = match &revision {
            Some(rev) => git(&root, &["show", &format!("{rev}:{PINS}")])?,
            None => fs::read(root.join(PINS))?,
        };
        let pin = String::from_utf8(output(
            Command::new("jq").args(["-er", ".downloads.google | .url, .sha256"]),
            &raw,
        )?)?;
        let fields: Vec<_> = pin.lines().collect();
        let [url, digest] = fields.as_slice() else {
            return Err("Invalid source pin".into());
        };
        let suffixes = if full {
            ".cc .h .go .py .sh .cmake .ipynb .md /CMakeLists.txt /LICENSE /pyproject.toml /go.mod /MANIFEST.in"
        } else {
            "/cpp/zimt/zimtohrli.h /cpp/zimt/zimtohrli.cc"
        };
        parts.push(section(
            "Google Zimtohrli · Apache-2.0",
            url,
            digest,
            |data| {
                archive(
                    data,
                    Some(&|n| {
                        suffixes
                            .split_ascii_whitespace()
                            .any(|suffix| n.ends_with(suffix))
                    }),
                )
            },
        )?);
    }

    let mut sections = Vec::new();
    let wrap = |label: &str, text: String| {
        format!(
            "========== BEGIN {label} ==========\n\n{text}\n\n========== END {label} ==========\n"
        )
    };
    if !parts.is_empty() {
        sections.push(wrap("REFERENCE MATERIAL", parts.join("\n\n")));
    }
    if let Some(rev) = revision {
        let files = archive(&git(&root, &["archive", "--format=tar", &rev])?, None)?;
        sections.push(wrap(
            &format!("VERIFIER UNDER REVIEW · turian/{REPO} @ {rev}"),
            files,
        ));
    }
    let text = sections.join("\n");
    let mut count = text.chars().count().to_string();
    let digits = count.len();
    for offset in (3..digits).step_by(3) {
        count.insert(digits - offset, ',');
    }
    eprintln!("{count} characters");
    Ok(text)
}

fn main() {
    let result = run().and_then(
        |text| match io::stdout().lock().write_all(text.as_bytes()) {
            Err(e) if e.kind() != io::ErrorKind::BrokenPipe => Err(e.into()),
            _ => Ok(()),
        },
    );
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[test]
fn notebook_keeps_only_ordered_sources() {
    let data = br#"{"cells":[{"cell_type":"markdown","source":["one\n","two\n"]},{"cell_type":"code","source":"x","outputs":["hidden"]}]}"#;
    assert_eq!(
        notebook(data).unwrap(),
        "# %% [markdown]\n# one\n# two\n# \n\n# %%\nx"
    );
}

#[test]
fn repo_follows_the_tree_without_a_file_list() {
    let temp = env::temp_dir().join(format!("context-test-{}", std::process::id()));
    fs::create_dir(&temp).unwrap();
    fs::create_dir(temp.join("future")).unwrap();
    fs::write(temp.join("future/new extension.unknown"), "first").unwrap();
    fs::write(temp.join("future/wave"), [0, 42]).unwrap();
    fs::write(temp.join("future/data.bin"), [255]).unwrap();
    let tar = output(
        Command::new("tar")
            .current_dir(&temp)
            .args(["-cf", "-", "future"]),
        &[],
    )
    .unwrap();
    fs::remove_dir_all(temp).unwrap();
    let files = archive(&tar, None).unwrap();
    assert!(files.contains("===== future/new extension.unknown =====\nfirst"));
    assert!(files.contains("===== future/wave =====\n[binary omitted, 2 bytes]"));
    assert!(files.contains("===== future/data.bin =====\n[binary omitted, 1 bytes]"));
}

#[test]
fn fetch_rejects_uppercase_short_long_and_non_hex_digests() {
    let url = "https://127.0.0.1:1/unreachable";
    let witness = "A196681577a501e38f36abd377261940a2abb882103283c705cfff1c62870d59";
    let valid_x = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881";
    let upper_x = valid_x.to_uppercase();
    let short = &valid_x[..63];
    let long = format!("{valid_x}0");
    let non_hex = format!("g{}", &valid_x[1..]);

    // A cache of our own, so a regression cannot read or write the real one.
    let temp = env::temp_dir().join(format!("context-fetch-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(&temp).unwrap();

    for bad in [witness, upper_x.as_str(), "", short, long.as_str(), non_hex.as_str()] {
        assert_eq!(
            fetch_in(url, bad, &temp).unwrap_err().to_string(),
            "Invalid source pin",
            "digest={bad:?}"
        );
    }
    assert_eq!(
        fetch_in("http://127.0.0.1:1/unreachable", valid_x, &temp)
            .unwrap_err()
            .to_string(),
        "Invalid source pin"
    );

    // Plant cached files for both the valid lowercase digest and the uppercase
    // witness: the valid digest loads from cache, while the uppercase witness
    // is rejected as "Invalid source pin" before any cache lookup or hashing.
    fs::write(temp.join(valid_x), b"x").unwrap();
    fs::write(temp.join(witness), b"x").unwrap();
    let ok = fetch_in(url, valid_x, &temp).unwrap();
    let rejected = fetch_in(url, witness, &temp).unwrap_err().to_string();
    fs::remove_dir_all(&temp).unwrap();
    assert_eq!(ok, b"x");
    assert_eq!(rejected, "Invalid source pin");
}
