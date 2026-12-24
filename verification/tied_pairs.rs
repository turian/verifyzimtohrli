//! Recordings whose quiet frames give equal alignment costs, so one low bit picks the path.
//! `tests/tied_path.rs` checks the alignment. `score-laws` checks an installed wheel.

/// Digits index one frame each: silence, the quiet level, twice that level, and
/// the quiet level 157 samples later. Remaining frames are silent.
pub struct TiedPair {
    pub name: &'static str,
    pub frames: usize,
    pub quiet: u32,
    pub reference: &'static str,
    pub estimate: &'static str,
    /// Google's score, then the score from releases 0.9.0 to 0.9.5 when they take the wrong path.
    pub google: f64,
    pub wrong: f64,
}

pub const TIED_PAIRS: [TiedPair; 3] = [
    TiedPair {
        name: "tied_batch",
        frames: 16,
        quiet: 0x361f_0aa6,
        reference: "000011",
        estimate: "0002",
        google: 0.03376489877700806,
        wrong: 0.032555222511291504,
    },
    TiedPair {
        name: "tied_alone_avx2",
        frames: 16,
        quiet: 0x3592_149c,
        reference: "000002",
        estimate: "000111",
        google: 0.032555222511291504,
        wrong: 0.03138148784637451,
    },
    TiedPair {
        name: "tied_alone_avx512",
        frames: 24,
        quiet: 0x35af_827e,
        reference: "00022222222",
        estimate: "00113333011111",
        google: 0.021184206008911133,
        wrong: 0.01970618963241577,
    },
];

impl TiedPair {
    /// The reference, then the estimate. A loud impulse follows the quiet frames,
    /// and only the reference continues with smaller ones.
    pub fn waves(&self) -> [Vec<f32>; 2] {
        let quiet = f32::from_bits(self.quiet);
        [self.reference, self.estimate].map(|levels| {
            let mut wave = vec![0.0; 564 * self.frames];
            for (frame, level) in levels.bytes().enumerate() {
                let (offset, value) = match level {
                    b'0' => continue,
                    b'1' => (0, quiet),
                    b'2' => (0, 2.0 * quiet),
                    b'3' => (157, quiet),
                    _ => unreachable!("unknown level"),
                };
                wave[564 * frame + offset] = value;
            }
            let loud = self.frames - 9;
            wave[564 * loud + 31] = 1.0;
            if levels == self.reference {
                for frame in loud + 1..self.frames {
                    wave[564 * frame + 31] = 0.25;
                }
            }
            wave
        })
    }
}
