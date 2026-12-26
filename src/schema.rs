//! Portable observation records. Structural validity says nothing about
//! agreement or coverage. The trusted comparison policy makes those decisions.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub version: u32,
    pub profile: String,
    pub source_revision: String,
    pub policy_id: String,
    pub policy_sha256: String,
    pub execution: String,
    pub redistribution: String,
    pub cases: Vec<Case>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub id: String,
    pub fixture: Fixture,
    pub trace: Vec<Field>,
    pub result: Vec<Field>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    pub recipe: String,
    pub sample_rate: u32,
    pub units: String,
    pub reference: Array,
    pub estimate: Array,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    pub name: String,
    pub authority: Authority,
    pub required: bool,
    pub data: Option<Array>,
    pub reason: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Authority {
    Measured,
    Derived,
    Predicted,
    Unavailable,
    Failed,
    Skipped,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    F32,
    F64,
    U32,
    I32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Array {
    pub dtype: Dtype,
    pub axes: Vec<String>,
    pub shape: Vec<usize>,
    pub origin: Vec<i64>,
    pub valid: Vec<usize>,
    pub words: Vec<String>,
    pub sha256: String,
}

/// Rust's `from_str_radix` also takes capitals and a leading plus sign, so check a word first.
pub fn lower_hex(s: &str, width: usize) -> bool {
    s.len() == width && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Decode one word. NaN and infinity have no value, so no comparison sees them.
fn finite_value(dtype: Dtype, bits: u64) -> Option<f64> {
    let value = match dtype {
        Dtype::F32 => f64::from(f32::from_bits(bits as u32)),
        Dtype::F64 => f64::from_bits(bits),
        Dtype::U32 => f64::from(bits as u32),
        Dtype::I32 => f64::from(bits as i32),
    };
    value.is_finite().then_some(value)
}

impl Array {
    pub fn waveform(channels: usize, samples: &[f32]) -> Result<Self, String> {
        if !(1..=2).contains(&channels) || samples.is_empty() || samples.len() % channels != 0 {
            return Err("expected a nonempty rectangular mono or stereo waveform".into());
        }
        if samples.iter().any(|v| !(-1.0..=1.0).contains(v)) {
            return Err("expected finite normalized samples".into());
        }
        let shape = vec![channels, samples.len() / channels];
        let mut a = Self {
            dtype: Dtype::F32,
            axes: vec!["channel".into(), "sample".into()],
            valid: shape.clone(),
            shape,
            origin: vec![0, 0],
            words: samples.iter().map(|v| format!("{:08x}", v.to_bits())).collect(),
            sha256: String::new(),
        };
        a.rehash()?;
        Ok(a)
    }

    fn bits(&self, index: usize) -> Result<u64, String> {
        let word = &self.words[index];
        let width = if self.dtype == Dtype::F64 { 16 } else { 8 };
        if !lower_hex(word, width) {
            return Err(format!("word {index} must have {width} lowercase hexadecimal digits"));
        }
        u64::from_str_radix(word, 16).map_err(|e| e.to_string())
    }

    fn digest(&self) -> Result<String, String> {
        let width = if self.dtype == Dtype::F64 { 8 } else { 4 };
        let mut hash = Sha256::new();
        for i in 0..self.words.len() {
            hash.update(&self.bits(i)?.to_le_bytes()[..width]);
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    /// For producers only. Consumers must validate the supplied digest.
    pub fn rehash(&mut self) -> Result<(), String> {
        self.sha256 = self.digest()?;
        Ok(())
    }

    fn value(&self, index: usize) -> Result<f64, String> {
        let bits = self.bits(index)?;
        finite_value(self.dtype, bits).ok_or_else(|| format!("nonfinite word {index}"))
    }

    /// Decode in storage order. Call validate first to check integrity and layout.
    pub fn values(&self) -> Result<Vec<f64>, String> {
        (0..self.words.len()).map(|i| self.value(i)).collect()
    }

    /// True for an observed word, false outside the rectangular valid prefix.
    /// Call only on a validated array.
    pub fn is_valid_index(&self, mut index: usize) -> bool {
        if index >= self.words.len() {
            return false;
        }
        for (&size, &valid) in self.shape.iter().zip(&self.valid).rev() {
            if size == 0 || index % size >= valid {
                return false;
            }
            index /= size;
        }
        true
    }

    pub fn validate(&self) -> Result<(), String> {
        let rank = self.shape.len();
        if self.axes.len() != rank || self.origin.len() != rank || self.valid.len() != rank {
            return Err("rank differs across axes, origin, shape and valid lengths".into());
        }
        let mut names = HashSet::new();
        let mut count = 1usize;
        for (i, name) in self.axes.iter().enumerate() {
            if name.trim().is_empty() || !names.insert(name) {
                return Err(format!("missing or duplicate axis at {i}"));
            }
            if self.valid[i] > self.shape[i] {
                return Err(format!("valid length exceeds shape on {name}"));
            }
            count = count.checked_mul(self.shape[i]).ok_or("shape overflow")?;
            let last = i64::try_from(self.shape[i].saturating_sub(1)).map_err(|_| "axis too long")?;
            self.origin[i].checked_add(last).ok_or("axis coordinate overflow")?;
        }
        if count != self.words.len() {
            return Err(format!("shape requires {count} words, got {}", self.words.len()));
        }
        if self.digest()? != self.sha256 {
            return Err("sha256 mismatch".into());
        }
        let padded = self.valid != self.shape;
        for i in 0..count {
            self.value(i)?;
            if padded && !self.is_valid_index(i) && self.bits(i)? != 0 {
                return Err(format!("nonzero padding at word {i}"));
            }
        }
        Ok(())
    }

    fn validate_waveform(&self) -> Result<(), String> {
        self.validate()?;
        if self.dtype != Dtype::F32
            || self.axes != ["channel", "sample"]
            || self.origin != [0, 0]
            || self.valid != self.shape
            || !(1..=2).contains(&self.shape[0])
            || self.shape[1] == 0
        {
            return Err("expected f32 waveform with axes [channel, sample], full lengths and zero origin".into());
        }
        for i in 0..self.words.len() {
            if self.value(i)?.abs() > 1.0 {
                return Err(format!("unnormalized sample at word {i}"));
            }
        }
        Ok(())
    }
}

impl Fixture {
    pub fn new(
        recipe: String,
        channels: usize,
        reference: &[f32],
        estimate: &[f32],
    ) -> Result<Self, String> {
        if recipe.trim().is_empty() || reference.len() != estimate.len() {
            return Err("missing recipe or mismatched sample counts".into());
        }
        Ok(Self {
            recipe,
            sample_rate: 48_000,
            units: "normalized".into(),
            reference: Array::waveform(channels, reference)?,
            estimate: Array::waveform(channels, estimate)?,
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.sample_rate != 48_000 || self.units != "normalized" || self.recipe.trim().is_empty() {
            return Err("expected a recipe and normalized 48000 Hz samples".into());
        }
        self.reference.validate_waveform().map_err(|e| format!("reference: {e}"))?;
        self.estimate.validate_waveform().map_err(|e| format!("estimate: {e}"))?;
        if self.reference.shape != self.estimate.shape {
            return Err("reference and estimate shapes differ".into());
        }
        Ok(())
    }
}

impl Field {
    fn validate(&self) -> Result<(), String> {
        use Authority::*;
        match (&self.authority, &self.data, &self.reason) {
            (Measured | Derived | Predicted, Some(a), None) => {
                a.validate()?;
                if (self.name == "path" || self.name.ends_with(".path"))
                    && (a.dtype != Dtype::U32
                        || a.axes != ["step", "coordinate"]
                        || a.origin != [0, 0]
                        || a.shape[1] != 2
                        || a.valid[1] != 2)
                {
                    return Err("expected ordered u32 [step, coordinate] pairs".into());
                }
                Ok(())
            }
            (Unavailable | Failed | Skipped | Unsupported, None, Some(s)) if !s.trim().is_empty() => {
                Ok(())
            }
            _ => Err("authority disagrees with data or reason".into()),
        }
    }
}

impl Bundle {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("unsupported schema version {}", self.version));
        }
        if [&self.profile, &self.source_revision, &self.policy_id, &self.execution]
            .iter()
            .any(|s| s.trim().is_empty())
            || !lower_hex(&self.policy_sha256, 64)
            || !matches!(self.redistribution.as_str(), "private" | "restricted" | "cleared")
        {
            return Err("missing or invalid profile, revision, policy, execution or rights".into());
        }
        if self.cases.is_empty() {
            return Err("empty case inventory".into());
        }
        let mut ids = HashSet::new();
        for case in &self.cases {
            if case.id.trim().is_empty() || !ids.insert(&case.id) {
                return Err(format!("empty or duplicate case id {:?}", case.id));
            }
            case.fixture.validate().map_err(|e| format!("{}: {e}", case.id))?;
            let mut names = HashSet::new();
            for field in case.trace.iter().chain(&case.result) {
                if field.name.trim().is_empty() || !names.insert(&field.name) {
                    return Err(format!("{}: empty or duplicate field {:?}", case.id, field.name));
                }
                field.validate().map_err(|e| format!("{} / {}: {e}", case.id, field.name))?;
            }
        }
        Ok(())
    }
}

#[cfg(kani)]
#[path = "proofs/schema.rs"]
mod proofs;
