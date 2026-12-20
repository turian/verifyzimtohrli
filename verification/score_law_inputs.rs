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
