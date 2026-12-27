//! Stage pinned Google Zimtohrli and Highway sources, verify SHA-256 digests,
//! and replay alignment probes, synthetic fixtures, boundary sweeps and chunked
//! streaming under AddressSanitizer and UndefinedBehaviorSanitizer in the
//! offline pinned GCC container. Diagnostic-only; never a source of scores.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const RECEIPT_SCHEMA: &str = "verifyzimtohrli/reference-sanitizer-v1";
const INVENTORY_PATH: &str = "fixtures/synthetic/v1.json";
const INVENTORY_SHA256: &str = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee";
const ASAN_OPTIONS: &str = "detect_leaks=0:halt_on_error=1:strict_string_checks=1:check_initialization_order=1:strict_init_order=1";
const UBSAN_OPTIONS: &str = "halt_on_error=1:print_stacktrace=1";
const EXPECTED_BOUNDARY_LENGTHS: usize = 625;
const EXPECTED_BOUNDARY_PAIRS: usize = 2509;
const EXPECTED_CHUNKED_REPLAYS: usize = 120;
const EXPECTED_ALIGNMENT_MODES: usize = 7;
const MAX_REPORT_BYTES: usize = 4096;

// --- Minimal FIPS 180-4 SHA-256 ---

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let next = [a, b, c, d, e, f, g, hh];
        for (slot, delta) in h.iter_mut().zip(next) {
            *slot = slot.wrapping_add(delta);
        }
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

fn is_lower_hex(s: &str, width: usize) -> bool {
    s.len() == width
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

// --- Minimal strict RFC 8259 JSON parser (rejects duplicate keys) ---

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    True,
    False,
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    fn as_str(&self) -> Result<&str> {
        match self {
            Json::Str(s) => Ok(s),
            _ => Err("expected JSON string".into()),
        }
    }

    fn as_arr(&self) -> Result<&[Json]> {
        match self {
            Json::Arr(a) => Ok(a),
            _ => Err("expected JSON array".into()),
        }
    }

    fn as_obj(&self) -> Result<&BTreeMap<String, Json>> {
        match self {
            Json::Obj(o) => Ok(o),
            _ => Err("expected JSON object".into()),
        }
    }

    fn as_u64(&self) -> Result<u64> {
        match self {
            Json::Num(n) => Ok(n.parse::<u64>()?),
            _ => Err("expected JSON unsigned integer".into()),
        }
    }

    fn as_i64(&self) -> Result<i64> {
        match self {
            Json::Num(n) => Ok(n.parse::<i64>()?),
            _ => Err("expected JSON integer".into()),
        }
    }

    fn field(&self, key: &str) -> Result<&Json> {
        self.as_obj()?
            .get(key)
            .ok_or_else(|| format!("missing JSON field {key:?}").into())
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn take(&mut self) -> Result<u8> {
        let b = self.peek().ok_or("unexpected end of JSON")?;
        self.pos += 1;
        Ok(b)
    }

    fn expect(&mut self, expected: &[u8]) -> Result<()> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!("unexpected JSON token at byte {}", self.pos).into())
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or("truncated JSON unicode escape")?;
        if !slice.iter().all(u8::is_ascii_hexdigit) {
            return Err("invalid JSON unicode escape".into());
        }
        self.pos += 4;
        let text = std::str::from_utf8(slice)?;
        Ok(u16::from_str_radix(text, 16)?)
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.take()? != b'"' {
            return Err("expected '\"'".into());
        }
        let mut out = String::new();
        loop {
            let b = self.take()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => match self.take()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            self.expect(b"\\u")?;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid JSON surrogate pair".into());
                            }
                            let scalar = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            char::from_u32(scalar).ok_or("invalid JSON scalar")?
                        } else {
                            char::from_u32(code as u32).ok_or("invalid JSON unicode escape")?
                        };
                        out.push(ch);
                    }
                    _ => return Err("invalid JSON escape".into()),
                },
                0x00..=0x1F => return Err("unescaped control character in JSON string".into()),
                _ => {
                    let start = self.pos - 1;
                    while let Some(&next) = self.bytes.get(self.pos) {
                        if next == b'"' || next == b'\\' || next < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.bytes[start..self.pos])?);
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON number".into()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON fraction".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON exponent".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(std::str::from_utf8(&self.bytes[start..self.pos])?.to_owned())
    }

    fn parse_value(&mut self) -> Result<Json> {
        self.skip_ws();
        match self.peek().ok_or("unexpected end of JSON")? {
            b'n' => {
                self.expect(b"null")?;
                Ok(Json::Null)
            }
            b't' => {
                self.expect(b"true")?;
                Ok(Json::True)
            }
            b'f' => {
                self.expect(b"false")?;
                Ok(Json::False)
            }
            b'"' => Ok(Json::Str(self.parse_string()?)),
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(Json::Arr(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    self.skip_ws();
                    match self.take()? {
                        b',' => continue,
                        b']' => return Ok(Json::Arr(items)),
                        _ => return Err("expected ',' or ']' in JSON array".into()),
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(Json::Obj(map));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_string()?;
                    self.skip_ws();
                    if self.take()? != b':' {
                        return Err("expected ':' in JSON object".into());
                    }
                    let val = self.parse_value()?;
                    if map.insert(key.clone(), val).is_some() {
                        return Err(format!("duplicate JSON key {key:?}").into());
                    }
                    self.skip_ws();
                    match self.take()? {
                        b',' => continue,
                        b'}' => return Ok(Json::Obj(map)),
                        _ => return Err("expected ',' or '}' in JSON object".into()),
                    }
                }
            }
            b'-' | b'0'..=b'9' => Ok(Json::Num(self.parse_number()?)),
            _ => Err(format!("unexpected JSON character at byte {}", self.pos).into()),
        }
    }
}

fn parse_json(text: &str) -> Result<Json> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err("trailing characters after JSON document".into());
    }
    Ok(val)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_str(value: Option<&str>) -> String {
    match value {
        Some(s) => json_escape(s),
        None => "null".to_owned(),
    }
}

fn json_str_array(items: &[String]) -> String {
    let parts: Vec<_> = items.iter().map(|s| json_escape(s)).collect();
    format!("[{}]", parts.join(", "))
}

// --- Pin & source helpers ---

#[derive(Debug, Clone)]
struct Pins {
    image: String,
    sanitizer_cxxflags: Vec<String>,
    google_url: String,
    google_sha256: String,
    highway_url: String,
    highway_sha256: String,
    zimtohrli_cc_sha256: String,
    zimtohrli_h_sha256: String,
    setup_py_sha256: String,
}

fn derive_sanitizer_cxxflags(base_cxxflags: &str) -> Result<Vec<String>> {
    let tokens: Vec<_> = base_cxxflags.split_ascii_whitespace().collect();
    for required in [
        "-O3",
        "-march=x86-64",
        "-ffp-contract=off",
        "-DHWY_COMPILE_ONLY_STATIC",
    ] {
        if !tokens.contains(&required) {
            return Err(format!("missing expected cxxflag {required}").into());
        }
    }
    if tokens.iter().filter(|&&t| t == "-O3").count() != 1 {
        return Err("expected exactly one -O3 flag in pins.json".into());
    }
    let mut flags = vec!["-std=c++17".to_owned()];
    for token in tokens {
        if token == "-O3" {
            flags.push("-O1".to_owned());
        } else {
            flags.push(token.to_owned());
        }
    }
    for extra in [
        "-g",
        "-fno-omit-frame-pointer",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
    ] {
        flags.push(extra.to_owned());
    }
    Ok(flags)
}

fn validate_https_pin(name: &str, url: &str, sha256: &str) -> Result<()> {
    if !url.starts_with("https://") {
        return Err(format!("{name}: URL must use https").into());
    }
    if !is_lower_hex(sha256, 64) {
        return Err(format!("{name}: invalid SHA-256 pin").into());
    }
    Ok(())
}

fn load_pins(pins_text: &str, provenance_text: &str) -> Result<Pins> {
    let pins = parse_json(pins_text)?;
    let prov = parse_json(provenance_text)?;

    let image = pins.field("image")?.as_str()?.to_owned();
    let Some((_, digest)) = image.rsplit_once("@sha256:") else {
        return Err("image pin must contain @sha256:<digest>".into());
    };
    if !is_lower_hex(digest, 64) {
        return Err("image pin has invalid sha256 digest".into());
    }

    let sanitizer_cxxflags = derive_sanitizer_cxxflags(pins.field("cxxflags")?.as_str()?)?;

    let downloads = pins.field("downloads")?;
    let google = downloads.field("google")?;
    let highway = downloads.field("highway")?;
    let google_url = google.field("url")?.as_str()?.to_owned();
    let google_sha256 = google.field("sha256")?.as_str()?.to_owned();
    let highway_url = highway.field("url")?.as_str()?.to_owned();
    let highway_sha256 = highway.field("sha256")?.as_str()?.to_owned();
    validate_https_pin("google", &google_url, &google_sha256)?;
    validate_https_pin("highway", &highway_url, &highway_sha256)?;

    let prov_google = prov.field("google")?;
    if prov_google.field("archive_sha256")?.as_str()? != google_sha256 {
        return Err("provenance google archive_sha256 disagrees with pins.json".into());
    }
    let files = prov_google.field("files")?;
    let zimtohrli_cc_sha256 = files.field("cpp/zimt/zimtohrli.cc")?.as_str()?.to_owned();
    let zimtohrli_h_sha256 = files.field("cpp/zimt/zimtohrli.h")?.as_str()?.to_owned();
    let setup_py_sha256 = files.field("setup.py")?.as_str()?.to_owned();
    for (name, sha) in [
        ("zimtohrli.cc", &zimtohrli_cc_sha256),
        ("zimtohrli.h", &zimtohrli_h_sha256),
        ("setup.py", &setup_py_sha256),
    ] {
        if !is_lower_hex(sha, 64) {
            return Err(format!("invalid provenance digest for {name}").into());
        }
    }

    Ok(Pins {
        image,
        sanitizer_cxxflags,
        google_url,
        google_sha256,
        highway_url,
        highway_sha256,
        zimtohrli_cc_sha256,
        zimtohrli_h_sha256,
        setup_py_sha256,
    })
}

fn check_file_sha256(path: &Path, label: &str, expected: &str) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() {
        return Err(format!("{label}: expected regular file at {}", path.display()).into());
    }
    let bytes = fs::read(path)?;
    let actual = sha256_hex(&bytes);
    if actual != expected {
        return Err(format!("{label}: SHA-256 {actual}, expected {expected}").into());
    }
    Ok(bytes)
}

fn parse_setup_sources(setup_py: &str) -> Result<Vec<String>> {
    let (_, rest) = setup_py
        .split_once("sources=[")
        .ok_or("setup.py missing sources=[")?;
    let (block, _) = rest
        .split_once(']')
        .ok_or("setup.py unclosed sources=[...]")?;

    let mut all = Vec::new();
    let bytes = block.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let quote = bytes[i];
        if quote == b'\'' || quote == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            if i >= bytes.len() {
                return Err("unterminated quote in setup.py sources".into());
            }
            let entry = std::str::from_utf8(&bytes[start..i])?.to_owned();
            if !entry.ends_with(".cc")
                || entry.contains("..")
                || entry.starts_with('/')
                || entry.contains('\\')
            {
                return Err(format!("unexpected source entry in setup.py: {entry}").into());
            }
            all.push(entry);
            i += 1;
        } else {
            i += 1;
        }
    }

    let pyohrli_count = all.iter().filter(|s| s.as_str() == "cpp/zimt/pyohrli.cc").count();
    if pyohrli_count != 1 {
        return Err(format!("expected one cpp/zimt/pyohrli.cc in setup.py, got {pyohrli_count}").into());
    }
    let mut pristine: Vec<String> = all
        .into_iter()
        .filter(|s| s != "cpp/zimt/pyohrli.cc")
        .collect();
    pristine.sort_unstable();
    pristine.dedup();
    if pristine.len() != 11 || !pristine.iter().any(|s| s == "cpp/zimt/zimtohrli.cc") {
        return Err(format!(
            "expected 11 pristine source files including cpp/zimt/zimtohrli.cc, got {}",
            pristine.len()
        )
        .into());
    }
    Ok(pristine)
}

fn extract_dispatch_sites(source: &str) -> Result<Vec<String>> {
    const MARKER: &str = "HWY_DYNAMIC_DISPATCH(";
    let mut sites = Vec::new();
    let mut rest = source;
    while let Some((_, tail)) = rest.split_once(MARKER) {
        let end = tail
            .bytes()
            .position(|b| !(b.is_ascii_alphanumeric() || b == b'_'))
            .ok_or("unterminated HWY_DYNAMIC_DISPATCH")?;
        if end == 0 || tail.as_bytes().get(end) != Some(&b')') {
            return Err("invalid HWY_DYNAMIC_DISPATCH site".into());
        }
        sites.push(tail[..end].to_owned());
        rest = &tail[end + 1..];
    }
    if sites.len() != 8 {
        return Err(format!("expected 8 HWY_DYNAMIC_DISPATCH sites, found {}", sites.len()).into());
    }
    Ok(sites)
}

fn verify_preprocessed_sse2(preprocessed: &str, sites: &[String]) -> Result<()> {
    let site_set: BTreeSet<&str> = sites.iter().map(String::as_str).collect();
    let bytes = preprocessed.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut found = Vec::new();
    let mut i = 0;

    while i + 2 < bytes.len() {
        if bytes[i] == b'N'
            && bytes[i + 1] == b'_'
            && (i == 0 || !is_ident(bytes[i - 1]))
        {
            let target_start = i + 2;
            let mut j = target_start;
            while j < bytes.len()
                && (bytes[j].is_ascii_uppercase()
                    || bytes[j].is_ascii_digit()
                    || bytes[j] == b'_')
            {
                j += 1;
            }
            if j > target_start {
                let target = &preprocessed[target_start..j];
                let mut k = j;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k + 1 < bytes.len() && bytes[k] == b':' && bytes[k + 1] == b':' {
                    k += 2;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    let name_start = k;
                    while k < bytes.len() && is_ident(bytes[k]) {
                        k += 1;
                    }
                    if k > name_start {
                        let name = &preprocessed[name_start..k];
                        let mut m = k;
                        while m < bytes.len() && bytes[m].is_ascii_whitespace() {
                            m += 1;
                        }
                        if m < bytes.len() && bytes[m] == b'(' && site_set.contains(name) {
                            found.push((target.to_owned(), name.to_owned()));
                            i = m + 1;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }

    let names: Vec<_> = found.iter().map(|(_, n)| n.as_str()).collect();
    let expected: Vec<_> = sites.iter().map(String::as_str).collect();
    if names != expected {
        return Err(format!(
            "missing, indirect or reordered Highway dispatch calls: expected {expected:?}, found {names:?}"
        )
        .into());
    }
    let targets: BTreeSet<_> = found.iter().map(|(t, _)| t.as_str()).collect();
    if targets != BTreeSet::from(["SSE2"]) {
        return Err(format!("expected only static SSE2 dispatch target, found {targets:?}").into());
    }
    Ok(())
}

// --- Synthetic corpus verification & binary packing ---

fn decode_waveform_array(
    array: &Json,
    expected_shape: [usize; 2],
    expected_sha256: &str,
    label: &str,
) -> Result<Vec<u8>> {
    if array.field("dtype")?.as_str()? != "f32" {
        return Err(format!("{label}: expected f32 dtype").into());
    }
    let axes: Vec<&str> = array
        .field("axes")?
        .as_arr()?
        .iter()
        .map(Json::as_str)
        .collect::<Result<_>>()?;
    if axes != ["channel", "sample"] {
        return Err(format!("{label}: unexpected axes").into());
    }
    let origin: Vec<i64> = array
        .field("origin")?
        .as_arr()?
        .iter()
        .map(Json::as_i64)
        .collect::<Result<_>>()?;
    if origin != [0, 0] {
        return Err(format!("{label}: unexpected origin").into());
    }
    let parse_shape = |key: &str| -> Result<[usize; 2]> {
        let items = array.field(key)?.as_arr()?;
        if items.len() != 2 {
            return Err(format!("{label}: expected rank-2 {key}").into());
        }
        Ok([
            usize::try_from(items[0].as_u64()?)?,
            usize::try_from(items[1].as_u64()?)?,
        ])
    };
    let shape = parse_shape("shape")?;
    let valid = parse_shape("valid")?;
    if shape != expected_shape || valid != expected_shape {
        return Err(format!("{label}: shape or valid mismatch").into());
    }
    let total = shape[0]
        .checked_mul(shape[1])
        .ok_or("waveform shape overflow")?;
    let words = array.field("words")?.as_arr()?;
    if words.len() != total {
        return Err(format!("{label}: word count mismatch").into());
    }

    let mut raw = Vec::with_capacity(total * 4);
    for (idx, word) in words.iter().enumerate() {
        let hex = word.as_str()?;
        if !is_lower_hex(hex, 8) {
            return Err(format!("{label}: invalid hex word at {idx}").into());
        }
        let bits = u32::from_str_radix(hex, 16)?;
        let value = f32::from_bits(bits);
        if !value.is_finite() || value.abs() > 1.0 {
            return Err(format!("{label}: out-of-range sample at {idx}").into());
        }
        raw.extend_from_slice(&bits.to_le_bytes());
    }

    let actual = sha256_hex(&raw);
    if array.field("sha256")?.as_str()? != actual || actual != expected_sha256 {
        return Err(format!("{label}: waveform SHA-256 mismatch").into());
    }
    Ok(raw)
}

fn pack_synthetic_corpus(
    inventory_path: &Path,
    fixtures_dir: &Path,
    out_path: &Path,
) -> Result<(String, String, usize, usize)> {
    let inv_bytes = check_file_sha256(inventory_path, INVENTORY_PATH, INVENTORY_SHA256)?;
    let inv_text = std::str::from_utf8(&inv_bytes)?;
    let inv = parse_json(inv_text)?;
    let entries = inv.as_arr()?;
    if entries.is_empty() {
        return Err("empty synthetic inventory".into());
    }

    let mut expected_files = BTreeSet::new();
    for entry in entries {
        let id = entry.field("id")?.as_str()?;
        if id.is_empty() || id.contains(['/', '\\', '\0', '\n', '\r']) {
            return Err(format!("invalid synthetic case id {id:?}").into());
        }
        if !expected_files.insert(format!("{id}.json")) {
            return Err(format!("duplicate synthetic case id {id:?}").into());
        }
    }

    let mut actual_files = BTreeSet::new();
    for entry in fs::read_dir(fixtures_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            return Err(format!("non-regular fixture entry {:?}", entry.file_name()).into());
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| "non-UTF-8 fixture filename")?;
        actual_files.insert(name);
    }
    if actual_files != expected_files {
        return Err("exported synthetic fixture directory does not match inventory".into());
    }

    let mut blob = Vec::new();
    blob.extend_from_slice(b"ZSAN0001");
    blob.extend_from_slice(&u32::try_from(entries.len())?.to_le_bytes());

    let mut total_channels = 0usize;
    for entry in entries {
        let id = entry.field("id")?.as_str()?;
        let shape_arr = entry.field("shape")?.as_arr()?;
        if shape_arr.len() != 2 {
            return Err(format!("{id}: invalid inventory shape").into());
        }
        let channels = usize::try_from(shape_arr[0].as_u64()?)?;
        let samples = usize::try_from(shape_arr[1].as_u64()?)?;
        if !(1..=2).contains(&channels) || samples == 0 {
            return Err(format!("{id}: unsupported channel or sample count").into());
        }
        let ref_sha = entry.field("reference_sha256")?.as_str()?;
        let est_sha = entry.field("estimate_sha256")?.as_str()?;

        let fixture_path = fixtures_dir.join(format!("{id}.json"));
        let fixture_text = fs::read_to_string(&fixture_path)?;
        let fixture = parse_json(&fixture_text)?;
        if fixture.field("recipe")?.as_str()? != format!("synthetic-v1/{id}")
            || fixture.field("sample_rate")?.as_u64()? != 48_000
            || fixture.field("units")?.as_str()? != "normalized"
        {
            return Err(format!("{id}: unexpected fixture header").into());
        }
        let ref_raw = decode_waveform_array(
            fixture.field("reference")?,
            [channels, samples],
            ref_sha,
            &format!("{id}/reference"),
        )?;
        let est_raw = decode_waveform_array(
            fixture.field("estimate")?,
            [channels, samples],
            est_sha,
            &format!("{id}/estimate"),
        )?;

        blob.extend_from_slice(&u32::try_from(id.len())?.to_le_bytes());
        blob.extend_from_slice(id.as_bytes());
        blob.extend_from_slice(&u32::try_from(channels)?.to_le_bytes());
        blob.extend_from_slice(&u32::try_from(samples)?.to_le_bytes());
        blob.extend_from_slice(&ref_raw);
        blob.extend_from_slice(&est_raw);
        total_channels += channels;
    }

    let corpus_sha256 = sha256_hex(&blob);
    File::create_new(out_path)?.write_all(&blob)?;
    Ok((
        INVENTORY_SHA256.to_owned(),
        corpus_sha256,
        entries.len(),
        total_channels,
    ))
}

// --- Command helpers ---

fn run_status(cmd: &mut Command, label: &str) -> Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{label} failed with {status}").into());
    }
    Ok(())
}

fn run_stdout(cmd: &mut Command, label: &str) -> Result<String> {
    let output = cmd.stderr(Stdio::inherit()).output()?;
    if !output.status.success() {
        return Err(format!("{label} failed with {}", output.status).into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

fn last_case_line(stdout: &str) -> Option<String> {
    stdout
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix("CASE "))
        .map(str::to_owned)
}

fn bound_report(text: &str) -> String {
    if text.len() <= MAX_REPORT_BYTES {
        return text.to_owned();
    }
    let mut end = MAX_REPORT_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...[truncated]", &text[..end])
}

fn parse_summary_kv<'a>(stdout: &'a str, prefix: &str) -> Result<BTreeMap<&'a str, usize>> {
    let line = stdout
        .lines()
        .rev()
        .find(|line| line.starts_with(prefix))
        .ok_or_else(|| format!("missing summary line starting with {prefix:?}"))?;
    let mut map = BTreeMap::new();
    for token in line[prefix.len()..].split_ascii_whitespace() {
        let (k, v) = token
            .split_once('=')
            .ok_or_else(|| format!("invalid summary token {token:?}"))?;
        map.insert(k, v.parse::<usize>()?);
    }
    Ok(map)
}

// --- Receipt formatting ---

struct ReceiptData {
    verdict: &'static str,
    image: String,
    compiler: String,
    cxxflags: Vec<String>,
    hwy_dispatch_sites: usize,
    google_archive_sha256: String,
    highway_archive_sha256: String,
    zimtohrli_cc_sha256: String,
    zimtohrli_h_sha256: String,
    setup_py_sha256: String,
    object_count: usize,
    inventory_sha256: String,
    corpus_sha256: String,
    alignment_probe_modes: usize,
    synthetic_pairs: usize,
    synthetic_channels: usize,
    boundary_lengths: usize,
    boundary_pairs: usize,
    chunked_replays: usize,
    first_failing_input: Option<String>,
    first_report: Option<String>,
}

fn format_receipt(r: &ReceiptData) -> String {
    let total_replays =
        r.alignment_probe_modes + r.synthetic_channels + r.boundary_pairs + r.chunked_replays;
    format!(
        "{{\n\
         \x20\x20\"schema\": {},\n\
         \x20\x20\"purpose\": \"diagnostic-only; never a source of comparison or qualification scores\",\n\
         \x20\x20\"scope_limit\": \"clean replay is evidence only for the replayed inputs, pinned sources, compiler and static HWY_SSE2 target; ASan does not detect uninitialized reads and UBSan does not check floating-point exceptions unless enabled\",\n\
         \x20\x20\"verdict\": {},\n\
         \x20\x20\"image\": {},\n\
         \x20\x20\"compiler\": {},\n\
         \x20\x20\"cxxflags\": {},\n\
         \x20\x20\"asan_options\": {},\n\
         \x20\x20\"ubsan_options\": {},\n\
         \x20\x20\"hwy_targets\": \"HWY_SSE2\",\n\
         \x20\x20\"hwy_dispatch_sites\": {},\n\
         \x20\x20\"hwy_negative_control\": \"PASS (rejected -mssse3)\",\n\
         \x20\x20\"sanitizer_negative_controls\": {{\n\
         \x20\x20\x20\x20\"asan_heap_buffer_overflow\": \"PASS (halted non-zero with AddressSanitizer heap-buffer-overflow)\",\n\
         \x20\x20\x20\x20\"ubsan_signed_integer_overflow\": \"PASS (halted non-zero with UBSan signed integer overflow)\"\n\
         \x20\x20}},\n\
         \x20\x20\"sources\": {{\n\
         \x20\x20\x20\x20\"google_archive_sha256\": {},\n\
         \x20\x20\x20\x20\"highway_archive_sha256\": {},\n\
         \x20\x20\x20\x20\"zimtohrli_cc_sha256\": {},\n\
         \x20\x20\x20\x20\"zimtohrli_h_sha256\": {},\n\
         \x20\x20\x20\x20\"setup_py_sha256\": {},\n\
         \x20\x20\x20\x20\"object_count\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"fixtures\": {{\n\
         \x20\x20\x20\x20\"inventory_path\": {},\n\
         \x20\x20\x20\x20\"inventory_sha256\": {},\n\
         \x20\x20\x20\x20\"corpus_sha256\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"inputs\": {{\n\
         \x20\x20\x20\x20\"alignment_probe_modes\": {},\n\
         \x20\x20\x20\x20\"synthetic_pairs\": {},\n\
         \x20\x20\x20\x20\"synthetic_channels\": {},\n\
         \x20\x20\x20\x20\"boundary_lengths\": {},\n\
         \x20\x20\x20\x20\"boundary_pairs\": {},\n\
         \x20\x20\x20\x20\"chunked_replays\": {},\n\
         \x20\x20\x20\x20\"total_replays\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"first_failing_input\": {},\n\
         \x20\x20\"first_report\": {}\n\
         }}\n",
        json_escape(RECEIPT_SCHEMA),
        json_escape(r.verdict),
        json_escape(&r.image),
        json_escape(&r.compiler),
        json_str_array(&r.cxxflags),
        json_escape(ASAN_OPTIONS),
        json_escape(UBSAN_OPTIONS),
        r.hwy_dispatch_sites,
        json_escape(&r.google_archive_sha256),
        json_escape(&r.highway_archive_sha256),
        json_escape(&r.zimtohrli_cc_sha256),
        json_escape(&r.zimtohrli_h_sha256),
        json_escape(&r.setup_py_sha256),
        r.object_count,
        json_escape(INVENTORY_PATH),
        json_escape(&r.inventory_sha256),
        json_escape(&r.corpus_sha256),
        r.alignment_probe_modes,
        r.synthetic_pairs,
        r.synthetic_channels,
        r.boundary_lengths,
        r.boundary_pairs,
        r.chunked_replays,
        total_replays,
        json_opt_str(r.first_failing_input.as_deref()),
        json_opt_str(r.first_report.as_deref()),
    )
}

// --- Inside-container build, controls and replay ---

fn run_sanitized(
    program: &str,
    args: &[&str],
    fallback_input: &str,
) -> std::result::Result<String, (String, String)> {
    let output = Command::new(program)
        .args(args)
        .env("ASAN_OPTIONS", ASAN_OPTIONS)
        .env("UBSAN_OPTIONS", UBSAN_OPTIONS)
        .output()
        .map_err(|e| (fallback_input.to_owned(), format!("spawn error: {e}")))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if output.status.success() && stderr.trim().is_empty() {
        return Ok(stdout);
    }
    let failing_input = last_case_line(&stdout).unwrap_or_else(|| fallback_input.to_owned());
    let report = if stderr.trim().is_empty() {
        format!("exited with {} without stderr diagnostics", output.status)
    } else {
        bound_report(stderr.trim())
    };
    Err((failing_input, report))
}

fn check_hwy_target(flags: &[String]) -> Result<usize> {
    let snippet = b"#include \"hwy/detect_targets.h\"\nstatic_assert(HWY_TARGETS == HWY_SSE2);\n";
    let run_probe = |extra: Option<&str>| -> Result<bool> {
        let mut cmd = Command::new("g++");
        cmd.args(flags)
            .args(["-Icpp", "-Ithird_party/highway"])
            .args(extra)
            .args(["-x", "c++", "-fsyntax-only", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn()?;
        child.stdin.take().unwrap().write_all(snippet)?;
        let out = child.wait_with_output()?;
        Ok(out.status.success())
    };
    if !run_probe(None)? {
        return Err("static_assert(HWY_TARGETS == HWY_SSE2) failed".into());
    }
    if run_probe(Some("-mssse3"))? {
        return Err("HWY_TARGETS negative control unexpectedly accepted -mssse3".into());
    }

    let source = fs::read_to_string("cpp/zimt/zimtohrli.cc")?;
    let sites = extract_dispatch_sites(&source)?;
    let preprocessed = run_stdout(
        Command::new("g++")
            .args(flags)
            .args(["-Icpp", "-Ithird_party/highway", "-E", "-P", "cpp/zimt/zimtohrli.cc"]),
        "g++ preprocess zimtohrli.cc",
    )?;
    verify_preprocessed_sse2(&preprocessed, &sites)?;
    Ok(sites.len())
}

fn check_sanitizer_negative_controls(flags: &[String], build_dir: &Path) -> Result<()> {
    let probes = [
        (
            "neg_asan",
            r#"#include <cstdlib>
int main(int argc, char**) {
  int* volatile p = static_cast<int*>(std::malloc(2 * sizeof(int)));
  if (!p) return 0;
  p[0] = 1;
  p[1] = 2;
  volatile int x = p[argc + 1];
  std::free(p);
  return x == 0 ? 0 : 0;
}
"#,
            &["AddressSanitizer", "heap-buffer-overflow"][..],
        ),
        (
            "neg_ubsan",
            r#"#include <climits>
int main(int argc, char**) {
  volatile int a = INT_MAX;
  volatile int b = a + argc;
  return b == 0 ? 0 : 0;
}
"#,
            &["runtime error:", "signed integer overflow"][..],
        ),
    ];

    for (name, code, expected_tokens) in probes {
        let src = build_dir.join(format!("{name}.cc"));
        let bin = build_dir.join(name);
        fs::write(&src, code)?;
        run_status(
            Command::new("g++").args(flags).arg(&src).arg("-o").arg(&bin),
            &format!("compile {name}"),
        )?;
        let output = Command::new(&bin)
            .env("ASAN_OPTIONS", ASAN_OPTIONS)
            .env("UBSAN_OPTIONS", UBSAN_OPTIONS)
            .output()?;
        if output.status.success() {
            return Err(format!("sanitizer negative control {name} unexpectedly exited 0").into());
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        for token in expected_tokens {
            if !stderr.contains(token) {
                return Err(format!(
                    "sanitizer negative control {name} missed expected diagnostic {token:?}: {stderr}"
                )
                .into());
            }
        }
    }
    Ok(())
}

fn inside() -> Result<ExitCode> {
    let config_text = fs::read_to_string("/stage/config.json")?;
    let cfg = parse_json(&config_text)?;
    let image = cfg.field("image")?.as_str()?.to_owned();
    let cxxflags: Vec<String> = cfg
        .field("cxxflags")?
        .as_arr()?
        .iter()
        .map(|v| -> Result<String> { Ok(v.as_str()?.to_owned()) })
        .collect::<Result<_>>()?;
    let google_archive_sha256 = cfg.field("google_archive_sha256")?.as_str()?.to_owned();
    let highway_archive_sha256 = cfg.field("highway_archive_sha256")?.as_str()?.to_owned();
    let zimtohrli_cc_sha256 = cfg.field("zimtohrli_cc_sha256")?.as_str()?.to_owned();
    let zimtohrli_h_sha256 = cfg.field("zimtohrli_h_sha256")?.as_str()?.to_owned();
    let setup_py_sha256 = cfg.field("setup_py_sha256")?.as_str()?.to_owned();
    let inventory_sha256 = cfg.field("inventory_sha256")?.as_str()?.to_owned();
    let corpus_sha256 = cfg.field("corpus_sha256")?.as_str()?.to_owned();
    let expected_synthetic_pairs = usize::try_from(cfg.field("synthetic_pairs")?.as_u64()?)?;
    let expected_synthetic_channels = usize::try_from(cfg.field("synthetic_channels")?.as_u64()?)?;

    // Re-check pristine source files and packed corpus inside the offline container.
    check_file_sha256(
        Path::new("cpp/zimt/zimtohrli.cc"),
        "cpp/zimt/zimtohrli.cc",
        &zimtohrli_cc_sha256,
    )?;
    check_file_sha256(
        Path::new("cpp/zimt/zimtohrli.h"),
        "cpp/zimt/zimtohrli.h",
        &zimtohrli_h_sha256,
    )?;
    let setup_bytes = check_file_sha256(Path::new("setup.py"), "setup.py", &setup_py_sha256)?;
    check_file_sha256(
        Path::new("/stage/synthetic.bin"),
        "/stage/synthetic.bin",
        &corpus_sha256,
    )?;

    let compiler_version = run_stdout(Command::new("g++").arg("--version"), "g++ --version")?;
    let compiler = compiler_version
        .lines()
        .next()
        .ok_or("missing g++ version line")?
        .trim()
        .to_owned();

    let hwy_dispatch_sites = check_hwy_target(&cxxflags)?;

    let build_dir = Path::new("/tmp/build");
    fs::create_dir_all(build_dir)?;
    check_sanitizer_negative_controls(&cxxflags, build_dir)?;

    let sources = parse_setup_sources(std::str::from_utf8(&setup_bytes)?)?;
    let mut objects = Vec::with_capacity(sources.len());
    for (idx, src) in sources.iter().enumerate() {
        let obj = build_dir.join(format!("obj_{idx:02}.o"));
        run_status(
            Command::new("g++")
                .args(&cxxflags)
                .args(["-Icpp", "-Ithird_party/highway", "-c", src, "-o"])
                .arg(&obj),
            &format!("compile {src}"),
        )?;
        objects.push(obj);
    }

    let alignment_bin = build_dir.join("alignment_native");
    run_status(
        Command::new("g++")
            .args(&cxxflags)
            .args(["-Icpp", "-Ithird_party/highway", "/alignment_native.cc"])
            .args(&objects)
            .arg("-o")
            .arg(&alignment_bin),
        "link alignment_native",
    )?;

    let driver_bin = build_dir.join("sanitizer_driver");
    run_status(
        Command::new("g++")
            .args(&cxxflags)
            .args(["-Icpp", "-Ithird_party/highway", "/sanitizer.cc"])
            .args(&objects)
            .arg("-o")
            .arg(&driver_bin),
        "link sanitizer_driver",
    )?;

    let mut alignment_modes_done = 0usize;
    let mut synthetic_pairs_done = 0usize;
    let mut synthetic_channels_done = 0usize;
    let mut boundary_lengths_done = 0usize;
    let mut boundary_pairs_done = 0usize;
    let mut chunked_replays_done = 0usize;
    let mut first_failure: Option<(String, String)> = None;

    let alignment_modes: [(&str, &[&str]); EXPECTED_ALIGNMENT_MODES] = [
        ("alignment:default", &[]),
        ("alignment:--zero-tie", &["--zero-tie"]),
        ("alignment:--near-tie", &["--near-tie"]),
        ("alignment:--axial", &["--axial"]),
        ("alignment:--zip-a", &["--zip-a"]),
        ("alignment:--structure-floor", &["--structure-floor"]),
        ("alignment:--peaks", &["--peaks"]),
    ];
    for (label, args) in alignment_modes {
        match run_sanitized(alignment_bin.to_str().unwrap(), args, label) {
            Ok(_) => alignment_modes_done += 1,
            Err(fail) => {
                first_failure = Some(fail);
                break;
            }
        }
    }

    if first_failure.is_none() {
        match run_sanitized(
            driver_bin.to_str().unwrap(),
            &["--synthetic", "/stage/synthetic.bin"],
            "synthetic:startup",
        ) {
            Ok(stdout) => {
                let kv = parse_summary_kv(&stdout, "SUMMARY synthetic ")?;
                let pairs = *kv.get("pairs").ok_or("missing synthetic pairs summary")?;
                let channels = *kv
                    .get("channels")
                    .ok_or("missing synthetic channels summary")?;
                if pairs != expected_synthetic_pairs || channels != expected_synthetic_channels {
                    return Err(format!(
                        "synthetic replay count mismatch: got ({pairs}, {channels}), expected ({expected_synthetic_pairs}, {expected_synthetic_channels})"
                    )
                    .into());
                }
                synthetic_pairs_done = pairs;
                synthetic_channels_done = channels;
            }
            Err(fail) => first_failure = Some(fail),
        }
    }

    if first_failure.is_none() {
        match run_sanitized(
            driver_bin.to_str().unwrap(),
            &["--boundary"],
            "boundary:startup",
        ) {
            Ok(stdout) => {
                let kv = parse_summary_kv(&stdout, "SUMMARY boundary ")?;
                let lengths = *kv.get("lengths").ok_or("missing boundary lengths summary")?;
                let pairs = *kv.get("pairs").ok_or("missing boundary pairs summary")?;
                if lengths != EXPECTED_BOUNDARY_LENGTHS || pairs != EXPECTED_BOUNDARY_PAIRS {
                    return Err(format!(
                        "boundary replay count mismatch: got ({lengths}, {pairs}), expected ({EXPECTED_BOUNDARY_LENGTHS}, {EXPECTED_BOUNDARY_PAIRS})"
                    )
                    .into());
                }
                boundary_lengths_done = lengths;
                boundary_pairs_done = pairs;
            }
            Err(fail) => first_failure = Some(fail),
        }
    }

    if first_failure.is_none() {
        match run_sanitized(
            driver_bin.to_str().unwrap(),
            &["--chunked"],
            "chunked:startup",
        ) {
            Ok(stdout) => {
                let kv = parse_summary_kv(&stdout, "SUMMARY chunked ")?;
                let replays = *kv.get("replays").ok_or("missing chunked replays summary")?;
                if replays != EXPECTED_CHUNKED_REPLAYS {
                    return Err(format!(
                        "chunked replay count mismatch: got {replays}, expected {EXPECTED_CHUNKED_REPLAYS}"
                    )
                    .into());
                }
                chunked_replays_done = replays;
            }
            Err(fail) => first_failure = Some(fail),
        }
    }

    let passed = first_failure.is_none();
    let (first_failing_input, first_report) = match first_failure {
        Some((input, report)) => (Some(input), Some(report)),
        None => (None, None),
    };

    let receipt = ReceiptData {
        verdict: if passed { "PASS" } else { "FAIL" },
        image,
        compiler,
        cxxflags,
        hwy_dispatch_sites,
        google_archive_sha256,
        highway_archive_sha256,
        zimtohrli_cc_sha256,
        zimtohrli_h_sha256,
        setup_py_sha256,
        object_count: objects.len(),
        inventory_sha256,
        corpus_sha256,
        alignment_probe_modes: alignment_modes_done,
        synthetic_pairs: synthetic_pairs_done,
        synthetic_channels: synthetic_channels_done,
        boundary_lengths: boundary_lengths_done,
        boundary_pairs: boundary_pairs_done,
        chunked_replays: chunked_replays_done,
        first_failing_input,
        first_report,
    };

    let json_text = format_receipt(&receipt);
    parse_json(&json_text)?;
    print!("{json_text}");
    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

// --- Host orchestration ---

fn fetch_and_unpack(url: &str, sha256: &str, archive: &Path, dest: &Path, label: &str) -> Result<()> {
    run_status(
        Command::new("curl").args([
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--retry",
            "7",
            "--retry-max-time",
            "180",
            "--max-time",
            "120",
            "-o",
            archive.to_str().ok_or("non-UTF-8 archive path")?,
            url,
        ]),
        &format!("curl {label}"),
    )?;
    check_file_sha256(archive, label, sha256)?;
    fs::create_dir_all(dest)?;
    run_status(
        Command::new("tar").args([
            "-xzf",
            archive.to_str().ok_or("non-UTF-8 archive path")?,
            "-C",
            dest.to_str().ok_or("non-UTF-8 unpack path")?,
            "--strip-components=1",
            "--no-same-owner",
        ]),
        &format!("tar {label}"),
    )?;
    Ok(())
}

fn host(stage_arg: &Path, fixtures_arg: &Path, receipt_out: Option<&Path>) -> Result<ExitCode> {
    let root = env::current_dir()?.canonicalize()?;
    let pins = load_pins(
        &fs::read_to_string(root.join("adapters/reference/pins.json"))?,
        &fs::read_to_string(root.join("provenance/source.json"))?,
    )?;
    let fixtures_dir = fs::canonicalize(fixtures_arg)?;

    fs::DirBuilder::new().mode(0o700).create(stage_arg)?;
    let stage = fs::canonicalize(stage_arg)?;

    let source_dir = stage.join("source");
    fetch_and_unpack(
        &pins.google_url,
        &pins.google_sha256,
        &stage.join("google.tar.gz"),
        &source_dir,
        "google",
    )?;
    fetch_and_unpack(
        &pins.highway_url,
        &pins.highway_sha256,
        &stage.join("highway.tar.gz"),
        &source_dir.join("third_party/highway"),
        "highway",
    )?;

    check_file_sha256(
        &source_dir.join("cpp/zimt/zimtohrli.cc"),
        "cpp/zimt/zimtohrli.cc",
        &pins.zimtohrli_cc_sha256,
    )?;
    check_file_sha256(
        &source_dir.join("cpp/zimt/zimtohrli.h"),
        "cpp/zimt/zimtohrli.h",
        &pins.zimtohrli_h_sha256,
    )?;
    check_file_sha256(
        &source_dir.join("setup.py"),
        "setup.py",
        &pins.setup_py_sha256,
    )?;

    let (inventory_sha256, corpus_sha256, synthetic_pairs, synthetic_channels) =
        pack_synthetic_corpus(
            &root.join(INVENTORY_PATH),
            &fixtures_dir,
            &stage.join("synthetic.bin"),
        )?;

    let config_json = format!(
        "{{\n\
         \x20\x20\"image\": {},\n\
         \x20\x20\"cxxflags\": {},\n\
         \x20\x20\"google_archive_sha256\": {},\n\
         \x20\x20\"highway_archive_sha256\": {},\n\
         \x20\x20\"zimtohrli_cc_sha256\": {},\n\
         \x20\x20\"zimtohrli_h_sha256\": {},\n\
         \x20\x20\"setup_py_sha256\": {},\n\
         \x20\x20\"inventory_sha256\": {},\n\
         \x20\x20\"corpus_sha256\": {},\n\
         \x20\x20\"synthetic_pairs\": {},\n\
         \x20\x20\"synthetic_channels\": {}\n\
         }}\n",
        json_escape(&pins.image),
        json_str_array(&pins.sanitizer_cxxflags),
        json_escape(&pins.google_sha256),
        json_escape(&pins.highway_sha256),
        json_escape(&pins.zimtohrli_cc_sha256),
        json_escape(&pins.zimtohrli_h_sha256),
        json_escape(&pins.setup_py_sha256),
        json_escape(&inventory_sha256),
        json_escape(&corpus_sha256),
        synthetic_pairs,
        synthetic_channels,
    );
    parse_json(&config_json)?;
    File::create_new(stage.join("config.json"))?.write_all(config_json.as_bytes())?;

    let uid = run_stdout(Command::new("id").arg("-u"), "id -u")?
        .trim()
        .to_owned();
    let gid = run_stdout(Command::new("id").arg("-g"), "id -g")?
        .trim()
        .to_owned();
    if uid == "0" {
        return Err("refusing to run sanitizer container as uid 0".into());
    }

    run_status(
        Command::new("docker")
            .args(["pull", "-q", &pins.image])
            .stdout(Stdio::null()),
        "docker pull pinned gcc image",
    )?;

    let self_exe = env::current_exe()?.canonicalize()?;
    let sanitizer_cc = root.join("adapters/reference/sanitizer.cc").canonicalize()?;
    let alignment_cc = root.join("fixtures/alignment/native.cc").canonicalize()?;

    let mount = |src: &Path, dst: &str| -> Result<String> {
        Ok(format!(
            "type=bind,src={},dst={dst},readonly",
            src.to_str().ok_or("non-UTF-8 mount path")?
        ))
    };

    let output = Command::new("docker")
        .args([
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
            &format!("{uid}:{gid}"),
            "--tmpfs",
            "/tmp:rw,exec,nosuid,nodev,mode=1777",
            "-w",
            "/stage/source",
            "-e",
            "HOME=/tmp",
            "--mount",
            &mount(&stage, "/stage")?,
            "--mount",
            &mount(&sanitizer_cc, "/sanitizer.cc")?,
            "--mount",
            &mount(&alignment_cc, "/alignment_native.cc")?,
            "--mount",
            &mount(&self_exe, "/sanitizer_run")?,
            &pins.image,
            "/sanitizer_run",
            "--inside",
        ])
        .stderr(Stdio::inherit())
        .output()?;

    let stdout = String::from_utf8(output.stdout)?;
    if let Some(out_path) = receipt_out
        && !stdout.is_empty()
    {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(out_path)?
            .write_all(stdout.as_bytes())?;
    }
    print!("{stdout}");

    if stdout.trim().is_empty() {
        return Err(format!("sanitizer container emitted no receipt ({})", output.status).into());
    }
    let receipt = parse_json(&stdout)?;
    let schema = receipt.field("schema")?.as_str()?;
    let verdict = receipt.field("verdict")?.as_str()?;
    if schema != RECEIPT_SCHEMA {
        return Err(format!("unexpected receipt schema {schema:?}").into());
    }
    if output.status.success() && verdict == "PASS" {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().collect();
    let result = if args.len() == 2
        && args[0].as_os_str() == "/sanitizer_run"
        && args[1].as_os_str() == "--inside"
    {
        inside()
    } else if args.len() == 3 || args.len() == 4 {
        let stage = PathBuf::from(&args[1]);
        let fixtures = PathBuf::from(&args[2]);
        let receipt = args.get(3).map(PathBuf::from);
        host(&stage, &fixtures, receipt.as_deref())
    } else {
        Err("usage: sanitizer_run NEW_STAGE_DIR FIXTURES_DIR [RECEIPT_JSON]".into())
    };
    match result {
        Ok(code) => code,
        Err(error) => {
            eprintln!("sanitizer_run: {error}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn json_parser_handles_nested_values_and_rejects_duplicate_keys() {
        let doc = parse_json(r#"{"a": [1, true, null, "x\"y\n\u0041"], "b": {"c": -0}}"#).unwrap();
        assert_eq!(doc.field("a").unwrap().as_arr().unwrap()[3].as_str().unwrap(), "x\"y\nA");
        assert!(parse_json(r#"{"a": 1, "a": 2}"#).is_err());
        assert!(parse_json(r#"{"a": 1} trailing"#).is_err());
    }

    #[test]
    fn json_parser_rejects_signed_and_non_hex_unicode_escapes() {
        // Exact #316 witness and related invalid RFC 8259 4HEXDIG escapes.
        for bad in [
            r#""\u+000""#,
            r#""\u+041""#,
            r#""\u-000""#,
            r#""\u 041""#,
            r#""\u004g""#,
            r#""\u004""#,
            r#""\uD83D\u+C00""#,
        ] {
            assert!(parse_json(bad).is_err(), "unexpectedly accepted {bad}");
        }
        // Positive controls: uppercase/lowercase 4HEXDIG and surrogate pairs.
        assert_eq!(
            parse_json(r#""\u0000\u0041\u004a\u004A""#).unwrap(),
            Json::Str("\0AJJ".into())
        );
        assert_eq!(
            parse_json(r#""\uD83D\uDE00""#).unwrap(),
            Json::Str("\u{1F600}".into())
        );
    }

    #[test]
    fn sanitizer_flags_replace_o3_and_preserve_sse2_static_pins() {
        let flags = derive_sanitizer_cxxflags(
            "-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC",
        )
        .unwrap();
        assert_eq!(
            flags,
            vec![
                "-std=c++17",
                "-O1",
                "-march=x86-64",
                "-ffp-contract=off",
                "-DHWY_COMPILE_ONLY_STATIC",
                "-g",
                "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
            ]
        );
        assert!(derive_sanitizer_cxxflags("-O3 -march=x86-64").is_err());
    }

    #[test]
    fn setup_sources_excludes_only_pyohrli_and_requires_eleven_objects() {
        let sample = r#"
            sources=[
                'cpp/zimt/pyohrli.cc',
                'cpp/zimt/zimtohrli.cc',
                'third_party/highway/hwy/abort.cc',
                'third_party/highway/hwy/aligned_allocator.cc',
                'third_party/highway/hwy/nanobenchmark.cc',
                'third_party/highway/hwy/per_target.cc',
                'third_party/highway/hwy/perf_counters.cc',
                'third_party/highway/hwy/print.cc',
                'third_party/highway/hwy/profiler.cc',
                'third_party/highway/hwy/stats.cc',
                'third_party/highway/hwy/targets.cc',
                'third_party/highway/hwy/timer.cc',
            ],
        "#;
        let parsed = parse_setup_sources(sample).unwrap();
        assert_eq!(parsed.len(), 11);
        assert_eq!(parsed[0], "cpp/zimt/zimtohrli.cc");
        assert!(!parsed.iter().any(|s| s.contains("pyohrli")));
        assert!(parse_setup_sources(&sample.replace("'cpp/zimt/pyohrli.cc',", "")).is_err());
        assert!(parse_setup_sources(&sample.replace("'third_party/highway/hwy/timer.cc',", "")).is_err());
    }

    #[test]
    fn dispatch_scanner_accepts_static_sse2_and_rejects_other_targets() {
        let src = "
            HWY_DYNAMIC_DISPATCH(Dot32)(a, b);
            HWY_DYNAMIC_DISPATCH(IncrementAndAccumulateRotators)(x);
            HWY_DYNAMIC_DISPATCH(RenormalizePhasors)(x);
            HWY_DYNAMIC_DISPATCH(SpectrogramMax)(x);
            HWY_DYNAMIC_DISPATCH(RescaleSpectrogram)(x);
            HWY_DYNAMIC_DISPATCH(NSIMImpl)(x);
            HWY_DYNAMIC_DISPATCH(NSIMImpl)(y);
            HWY_DYNAMIC_DISPATCH(delta_norm)(z);
        ";
        let sites = extract_dispatch_sites(src).unwrap();
        assert_eq!(sites.len(), 8);

        let sse2 = "
            N_SSE2::Dot32(a, b);
            N_SSE2::IncrementAndAccumulateRotators(x);
            N_SSE2::RenormalizePhasors(x);
            N_SSE2::SpectrogramMax(x);
            N_SSE2::RescaleSpectrogram(x);
            N_SSE2::NSIMImpl(x);
            N_SSE2::NSIMImpl(y);
            N_SSE2::delta_norm(z);
        ";
        verify_preprocessed_sse2(sse2, &sites).unwrap();
        assert!(verify_preprocessed_sse2(&sse2.replace("N_SSE2", "N_SSSE3"), &sites).is_err());
        assert!(verify_preprocessed_sse2(&sse2.replacen("N_SSE2::delta_norm(z);", "", 1), &sites).is_err());
    }

    #[test]
    fn receipt_formats_valid_pass_and_fail_json() {
        let mut r = ReceiptData {
            verdict: "PASS",
            image: "docker.io/library/gcc@sha256:".to_owned() + &"a".repeat(64),
            compiler: "g++ (GCC) 14.2.0".into(),
            cxxflags: vec!["-std=c++17".into(), "-O1".into()],
            hwy_dispatch_sites: 8,
            google_archive_sha256: "b".repeat(64),
            highway_archive_sha256: "c".repeat(64),
            zimtohrli_cc_sha256: "d".repeat(64),
            zimtohrli_h_sha256: "e".repeat(64),
            setup_py_sha256: "f".repeat(64),
            object_count: 11,
            inventory_sha256: INVENTORY_SHA256.into(),
            corpus_sha256: "0".repeat(64),
            alignment_probe_modes: 7,
            synthetic_pairs: 129,
            synthetic_channels: 154,
            boundary_lengths: 625,
            boundary_pairs: 2509,
            chunked_replays: 120,
            first_failing_input: None,
            first_report: None,
        };
        let pass_doc = parse_json(&format_receipt(&r)).unwrap();
        assert_eq!(pass_doc.field("verdict").unwrap().as_str().unwrap(), "PASS");
        assert_eq!(pass_doc.field("first_report").unwrap(), &Json::Null);

        r.verdict = "FAIL";
        r.first_failing_input = Some("boundary:len=32:impulse_first".into());
        r.first_report = Some("ERROR: AddressSanitizer: heap-buffer-overflow\n\"quoted\"".into());
        let fail_doc = parse_json(&format_receipt(&r)).unwrap();
        assert_eq!(fail_doc.field("verdict").unwrap().as_str().unwrap(), "FAIL");
        assert_eq!(
            fail_doc.field("first_failing_input").unwrap().as_str().unwrap(),
            "boundary:len=32:impulse_first"
        );
    }

    #[test]
    fn pins_and_provenance_checked_in_files_load_cleanly() {
        let root = Path::new(file!()).ancestors().nth(3).unwrap();
        let pins = fs::read_to_string(root.join("adapters/reference/pins.json")).unwrap();
        let prov = fs::read_to_string(root.join("provenance/source.json")).unwrap();
        let loaded = load_pins(&pins, &prov).unwrap();
        assert_eq!(loaded.google_sha256.len(), 64);
        assert_eq!(loaded.highway_sha256.len(), 64);
        assert!(loaded.sanitizer_cxxflags.iter().any(|f| f == "-fsanitize=address,undefined"));
        assert!(load_pins(&pins.replace("https://", "http://"), &prov).is_err());
        assert!(load_pins(&pins, &prov.replace(&loaded.google_sha256, &"0".repeat(64))).is_err());
    }
}
