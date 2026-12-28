//! The sources that `./context` prints for this verifier. `scripts/context.rs` fetches,
//! checks and prints them, and is the same in turian/verify2fmodel.
use super::{Request, Result, archive, git, output, pdf, section};
use std::fs;
use std::process::Command;

pub const OPTIONS: &str =
    "-h --help --paper --latex --core --reference --google --sources --repo --all";
pub const HELP: &str = "usage: context [-h] [--paper] [--latex] [--core] [--reference] [--sources]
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

/// The option that takes a value.
pub const VALUED: Option<&str> = None;

pub fn parts(request: &Request) -> Result<Vec<String>> {
    let mut parts = Vec::new();
    if request.has("--paper") || request.sources {
        parts.push(section(
            "Alakuijala et al. · Zimtohrli v1 · CC BY 4.0 · extracted PDF text",
            "https://arxiv.org/pdf/2509.26133v1",
            "6c77ff65c63dd5206f4e887531d63b37829e366530332370fef3443802ebe7e5",
            pdf,
        )?);
    }
    if request.has("--latex") || request.sources {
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
    let full = request.has("--reference") || request.has("--google") || request.sources;
    if request.has("--core") || full {
        const PINS: &str = "adapters/reference/pins.json";
        let raw = match &request.revision {
            Some(rev) => git(request.root, &["show", &format!("{rev}:{PINS}")])?,
            None => fs::read(request.root.join(PINS))?,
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
    Ok(parts)
}
