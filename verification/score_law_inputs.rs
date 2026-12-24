//! Mono witnesses shared between the pinned C++ and installed CPU wheel probes.

// Fixed before replay. This reporting threshold is not an error bound for the ideal score.
pub const MARGIN: f64 = 1e-5;
pub const GRID: [(usize, f32); 7] = [
    (15, 0.25),
    (15, 0.0),
    (14, 0.25),
    (14, 0.5),
    (14, -0.25),
    (15, 0.125),
    (15, 0.5),
];

pub fn triangles() -> [Vec<f32>; 7] {
    GRID.map(|(block, amplitude)| {
        let mut samples = vec![0.0; 16 * 564];
        samples[31] = 1.0;
        samples[block * 564 + 31] = amplitude;
        samples
    })
}

pub fn padding(n: usize) -> [Vec<f32>; 2] {
    let x = [3158.0 / 32768.0, 27247.0 / 32768.0, 0.0];
    [x[..n].to_vec(), vec![0.0; n]]
}

pub fn preference(quiet: f32) -> [Vec<f32>; 3] {
    [(564, 13, 0.001), (1128, 13, 0.0625), (0, 5, 0.5)].map(|(marker, first, gain)| {
        let mut x = vec![0.0; 20 * 564];
        if marker != 0 {
            x[marker] = quiet;
        }
        x[first * 564 + 31] = 1.0;
        for i in first + 1..20 {
            x[i * 564 + 31] = gain;
        }
        x
    })
}

/// One binary32 step below one, and the frozen channel distance budget.
pub const STEP: f64 = 1.0 / 16_777_216.0;

/// Clips whose exact zeros and triangle excess differ between builds.
/// <https://github.com/turian/verifyzimtohrli/issues/242>
// The score-laws binary reads only the Torch matrices.
#[allow(dead_code)]
pub struct Classified {
    pub name: &'static str,
    pub waves: Vec<Vec<f32>>,
    /// SHA-256 of each clip as little-endian binary32.
    pub sha256: &'static [&'static str],
    /// Distances in `STEP`s, by reference row then estimate column.
    pub google: &'static [&'static [u32]],
    pub torch: &'static [&'static [u32]],
}

// One 96-sample frame: a two-sample pulse in each of eight 12-sample blocks.
fn pulses(gain: i16) -> Vec<f32> {
    let mut block = [0.0; 12];
    block[0] = f32::from(gain) / 32768.0;
    block[1] = -block[0];
    block.repeat(8)
}

pub fn classified() -> [Classified; 3] {
    const PCM: [i16; 45] = [
        -17617, 32767, 3095, -20502, 329, 10603, -2692, -6274, 1956, 2774, -1948, -1595, 1084, 503,
        -887, -305, 418, -5, -330, -22, 126, -61, -107, 14, 27, -39, -31, 9, 1, -18, -8, 3, -3, -7,
        -2, 0, -2, -3, -1, 0, -1, -1, 0, 0, -1,
    ];
    let mut pcm: Vec<f32> = PCM.iter().map(|&x| f32::from(x) / 32768.0).collect();
    pcm.resize(128, 0.0);
    [
        Classified {
            name: "gain_triple",
            waves: [16560, 16896, 17232].map(pulses).to_vec(),
            sha256: &[
                "9030b118b5b0bc8a7ba7a69148f5e295c3f887a1301fdde21079b0ed133c77ec",
                "47aef1aae04d70c80ec29f4732e5dd1e7af23228ecdceebb2ce97d97edd4d556",
                "88b85e453d7f4701e0357dc506eeece650656e352429741978b5d03d14a56356",
            ],
            google: &[&[0, 1, 8], &[1, 0, 1], &[8, 1, 0]],
            torch: &[&[0, 0, 9], &[0, 0, 0], &[9, 0, 0]],
        },
        Classified {
            name: "gain_pair",
            waves: [11520, 11776].map(pulses).to_vec(),
            sha256: &[
                "ccde6029b9cd537eaabf93bde58f9e0b5bf6c584495433e39ac9fbc9c58b7af4",
                "c167c84870303cfc2afec7e6bd03cb755d31732faba4b375cadd3200e260c9fc",
            ],
            google: &[&[0, 3], &[3, 0]],
            torch: &[&[0, 0], &[0, 0]],
        },
        Classified {
            name: "pcm_128",
            waves: vec![vec![0.0; 128], pcm],
            sha256: &[
                "076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
                "c249bf2f825d86ba771416a4e0e4ec7f1dfc7f0f130e33adce6c5fecc3318966",
            ],
            google: &[&[0, 1], &[1, 0]],
            torch: &[&[0, 0], &[0, 0]],
        },
    ]
}

/// The numerical comparison. It cannot tell a zero from one `STEP`.
pub fn within_budget(observed: &[Vec<f64>], steps: &[&[u32]]) -> bool {
    observed.len() == steps.len()
        && observed.iter().zip(steps).all(|(row, want)| {
            row.len() == want.len()
                && row.iter().zip(*want).all(|(x, &n)| (x - f64::from(n) * STEP).abs() <= STEP)
        })
}

/// The classifications, with no tolerance: which directed scores are zero,
/// and by how much each ordered triple of distinct clips exceeds the triangle bound.
pub fn classes(d: &[Vec<f64>]) -> (Vec<Vec<bool>>, Vec<f64>) {
    let zeros = d.iter().map(|row| row.iter().map(|&x| x == 0.0).collect()).collect();
    let n = d.len();
    let mut excess = vec![];
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                if x != y && y != z && x != z {
                    excess.push((d[x][z] - (d[x][y] + d[y][z])).max(0.0));
                }
            }
        }
    }
    (zeros, excess)
}

/// Require the frozen classifications and then the exact frozen scores.
pub fn check_classified(observed: &[Vec<f64>], steps: &[&[u32]]) -> Result<(), String> {
    let want: Vec<Vec<f64>> =
        steps.iter().map(|row| row.iter().map(|&n| f64::from(n) * STEP).collect()).collect();
    // Shape and budget first, so `classes` only sees a square matrix.
    if !within_budget(observed, steps) {
        return Err(format!("scores {observed:?} exceed the budget around {want:?}"));
    }
    if classes(observed) != classes(&want) {
        return Err(format!("zero or triangle classes of {observed:?} differ from {want:?}"));
    }
    if observed != want {
        return Err(format!("scores {observed:?} differ from {want:?}"));
    }
    Ok(())
}
