//! Tiny, inspectable scalar probes of the pinned Google alignment and NSIM equations.
//! These are predictions on supplied operands, never traces of a native executable.
//! Constants from Zimtohrli (Copyright 2025 The Zimtohrli Authors, Apache-2.0).
//! We use independent scalar enumeration and direct sums instead of Highway and prefix windows.

use crate::alignment_step::{order_key, walk as walk_keys};
use serde::Serialize;

pub type Position = (usize, usize);
pub type Frames = [Vec<f32>];
const DISCOUNT: f64 = 0.90394786214451761;
const POWER: f32 = 0.32264042946823823;
const MAX_CELLS: usize = 4096;

#[derive(Debug, Serialize)]
pub struct Cell {
    pub at: Position,
    pub local: f64,
    // Weighted predecessor totals in diagonal, A-only, B-only order.
    pub incoming: [f64; 3],
}

#[derive(Debug, Serialize)]
pub struct Decision {
    pub at: Position,
    // Stored successor costs in diagonal, A-only, B-only order.
    pub costs: [f64; 3],
    pub selected: Position,
    pub margin: f64,
}

#[derive(Debug, Serialize)]
pub struct Alignment {
    pub prefix: Vec<Vec<f64>>,
    pub cells: Vec<Cell>,
    pub walk: Vec<Decision>,
    pub path: Vec<Position>,
}

fn check_grid(rows: usize, cols: usize) -> Result<(), &'static str> {
    if rows == 0 || cols == 0 {
        return Err("empty axis: Distance returns 1 before DTW");
    }
    if rows.saturating_mul(cols) > MAX_CELLS {
        return Err("probe exceeds 4096 cells");
    }
    Ok(())
}

fn bands(a: &Frames, b: &Frames) -> Result<usize, &'static str> {
    check_grid(a.len(), b.len())?;
    let width = a[0].len();
    check_grid(a.len().max(b.len()), width)?;
    if a.iter().chain(b).any(|frame| {
        frame.len() != width || frame.iter().any(|value| !value.is_finite())
    }) {
        return Err("mismatched bands or nonfinite input");
    }
    Ok(width)
}

/// Supply already pair-scaled frames. Compute binary32 differences before promotion.
pub fn align(a: &Frames, b: &Frames) -> Result<Alignment, &'static str> {
    bands(a, b)?;
    let mut local = Vec::new();
    for reference in &a[1..] {
        for estimate in &b[1..] {
            let squared: f64 = reference
                .iter()
                .zip(estimate)
                .map(|(&x, &y)| {
                    let diff = f64::from(x - y);
                    diff * diff
                })
                .sum();
            local.push(squared.powf(f64::from(POWER)));
        }
    }
    from_costs(a.len(), b.len(), &local)
}

/// Supply row-major *interior* local costs. The origin and the two unreachable
/// borders are fixed. Keep the native maximum finite sentinel distinct from zero.
pub fn from_costs(rows: usize, cols: usize, interior: &[f64]) -> Result<Alignment, &'static str> {
    check_grid(rows, cols)?;
    if interior.len() != (rows - 1) * (cols - 1) {
        return Err("incorrect interior length");
    }
    let mut prefix = vec![vec![f64::MAX; cols]; rows];
    prefix[0][0] = 0.0;
    let mut cells = Vec::new();
    for i in 1..rows {
        for j in 1..cols {
            let local = interior[cells.len()];
            // At this bound adding to the border still rounds to the sentinel.
            if !local.is_finite() || !(0.0..=1e100).contains(&local) {
                return Err("outside the nonnegative probe cost domain");
            }
            let incoming = [
                prefix[i - 1][j - 1] + DISCOUNT * local,
                prefix[i - 1][j] + local,
                prefix[i][j - 1] + local,
            ];
            prefix[i][j] = incoming[0].min(incoming[1]).min(incoming[2]);
            cells.push(Cell {
                at: (i, j),
                local,
                incoming,
            });
        }
    }

    // check_grid bounds both nonempty axes by 4096, so all indices fit u32.
    let (a, b) = ((rows - 1) as u32, (cols - 1) as u32);
    let keys: Vec<Vec<u64>> = prefix
        .iter()
        .map(|row| row.iter().copied().map(order_key).collect())
        .collect();
    let path: Vec<Position> = walk_keys(&keys, a, b)
        .into_iter()
        .map(|(i, j)| (i as usize, j as usize))
        .collect();
    assert!(valid_path(rows, cols, &path), "invalid walk {path:?}");
    let mut walk = Vec::new();
    for pair in path.windows(2) {
        let [(i, j), selected] = [pair[0], pair[1]];
        let next = [(i + 1, j + 1), (i + 1, j), (i, j + 1)];
        let costs = next.map(|(r, c)| prefix[r][c]);
        // Independently check tie priority on the costs while finding the runner-up.
        let mut order = [0_usize, 1, 2];
        order.sort_by(|&x, &y| costs[x].partial_cmp(&costs[y]).unwrap());
        assert_eq!(
            selected, next[order[0]],
            "walk at ({i}, {j}), costs {costs:?}"
        );
        walk.push(Decision {
            at: (i, j),
            costs,
            selected,
            margin: costs[order[1]] - costs[order[0]],
        });
    }
    Ok(Alignment {
        prefix,
        cells,
        walk,
        path,
    })
}

/// Structural predicate only. A well-formed route can still select the wrong branch.
pub fn valid_path(rows: usize, cols: usize, path: &[Position]) -> bool {
    if rows == 0 || cols == 0 || path.first() != Some(&(0, 0)) {
        return false;
    }
    for pair in path.windows(2) {
        let [(i, j), (r, c)] = [pair[0], pair[1]];
        if i >= rows - 1
            || j >= cols - 1
            || !matches!(
                (r.checked_sub(i), c.checked_sub(j)),
                (Some(1), Some(1)) | (Some(1), Some(0)) | (Some(0), Some(1))
            )
        {
            return false;
        }
    }
    path.last().is_some_and(|&(i, j)| i == rows - 1 || j == cols - 1)
}

#[derive(Debug, Serialize)]
pub struct Window {
    pub sample: [f32; 2],
    pub mean: [f32; 2],
    pub variance: [f32; 2],
    pub covariance: f32,
    pub intensity_denominator: f32,
    pub intensity: f32,
    pub structure_denominator: f32,
    pub structure_base: f32,
    pub structure: f32,
}

#[derive(Debug, Serialize)]
pub struct Similarity {
    pub shape: [usize; 2],
    pub window: [usize; 2],
    pub cells: Vec<Window>,
    pub similarity: f32,
    pub distance: f32,
}

/// Scalar NSIM on a caller-supplied route. We deliberately permit counterfactual
/// paths, with only bounds checks, to isolate the effect of alignment on similarity.
pub fn nsim(a: &Frames, b: &Frames, path: &[Position]) -> Result<Similarity, &'static str> {
    let width = bands(a, b)?;
    check_grid(path.len(), width)?;
    if a.iter()
        .chain(b)
        .any(|frame| frame.iter().any(|v| !(0.0..=1e15).contains(v)))
    {
        return Err("outside the nonnegative NSIM probe domain");
    }
    let height = path.len();
    let (steps, channels) = (height.min(8), width.min(5));
    let factor = (1.0 / (steps * channels) as f64) as f32;
    let mut samples = Vec::new();
    for &(i, j) in path {
        if i >= a.len() || j >= b.len() {
            return Err("path outside spectrogram");
        }
        for (&x, &y) in a[i].iter().zip(&b[j]) {
            samples.push([x, y]);
        }
    }

    // Each deviation uses the mean at its own position, including positions
    // inside a later window. The initial partial windows retain the full divisor.
    let mut residuals = Vec::new();
    let mut cells = Vec::new();
    let mut sum = 0.0;
    for (index, &sample) in samples.iter().enumerate() {
        let (t, k) = (index / width, index % width);
        let indices = || {
            ((t + 1).saturating_sub(steps)..=t).flat_map(move |s| {
                ((k + 1).saturating_sub(channels)..=k).map(move |c| s * width + c)
            })
        };
        let mean = [0_usize, 1].map(|side| factor * indices().map(|i| samples[i][side]).sum::<f32>());
        residuals.push([sample[0] - mean[0], sample[1] - mean[1]]);
        let moment = |x: usize, y: usize| {
            factor * indices().map(|i| residuals[i][x] * residuals[i][y]).sum::<f32>()
        };
        let variance = [moment(0, 0), moment(1, 1)];
        let covariance = moment(0, 1);
        let [u, v] = mean;
        let c1 = 26.426389124321354_f32;
        let c3 = 1.9522719384622791_f32;
        let intensity_denominator = u.abs() + v.abs() + c1;
        let intensity = ((2.0 * (u * v).sqrt() + c1) / intensity_denominator)
            .powf(1.0500187278772866);
        let structure_denominator = variance[0].sqrt() * variance[1].sqrt() + c3;
        let structure_base = (covariance + c3) / structure_denominator;
        let structure = structure_base.max(0.6325126087671703).powf(0.25808223975919764);
        sum += f64::from(intensity) * f64::from(structure);
        cells.push(Window {
            sample,
            mean,
            variance,
            covariance,
            intensity_denominator,
            intensity,
            structure_denominator,
            structure_base,
            structure,
        });
    }
    let similarity = ((sum / cells.len() as f64) as f32).clamp(0.0, 1.0);
    Ok(Similarity {
        shape: [height, width],
        window: [steps, channels],
        cells,
        similarity,
        distance: 1.0 - similarity,
    })
}
