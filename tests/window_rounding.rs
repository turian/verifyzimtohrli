//! Predictions for supplied NSIM frames, without a native build observation.

use verifyzimtohrli::alignment::nsim;

// Google bca3c9cd, cpp/zimt/zimtohrli.h:387-481 (WindowMean). With one
// singleton axis and one eviction, the outgoing prefix is the first value.
fn prefix_means(values: &[f32], width: usize) -> Vec<f32> {
    assert_eq!(values.len(), width + 1);
    let scale = 1.0 / width as f32;
    let mut prefix = 0.0_f32;
    let mut means = Vec::new();
    for (i, &value) in values.iter().enumerate() {
        prefix += value;
        let outgoing = if i == width { values[0] } else { 0.0 };
        means.push((prefix - outgoing) * scale);
    }
    means
}

#[test]
fn first_eviction_changes_the_mean_by_one_ulp_on_each_axis() {
    // Time: 80 + 2^-18 rounds to 80, while 48 + 2^-18 is exact.
    // Bands: 94 + 2^-19 rounds to 94, while 30 + 2^-19 is exact.
    for (window, first, delta, total, variance_ulps) in [
        ([8, 1], 32.0, 1.0_f32 / 262_144.0, 80.0, 0),
        ([1, 5], 64.0, 1.0_f32 / 524_288.0, 94.0, 3),
    ] {
        let width = window[0] * window[1];
        let mut values = vec![6.0_f32; width + 1];
        values[0] = first;
        let bands = if window[1] == 1 { 1 } else { width + 1 };
        let score = |samples: &[f32]| {
            let a: Vec<_> = samples.chunks(bands).map(<[f32]>::to_vec).collect();
            let b = vec![vec![0.0; bands]; a.len()];
            let path: Vec<_> = (0..a.len()).map(|i| (i, i)).collect();
            nsim(&a, &b, &path).unwrap()
        };
        let control = score(&values);
        values[width] += delta;
        let direct = score(&values);
        assert_eq!(direct.window, window);
        assert_eq!(values.iter().sum::<f32>(), total);
        assert_eq!(values[1..].iter().sum::<f32>(), (total - first) + delta);

        let means = prefix_means(&values, width);
        for (i, &mean) in means.iter().enumerate() {
            assert_eq!(control.cells[i].mean, [mean, 0.0]);
            if i < width {
                assert_eq!(direct.cells[i].mean, [mean, 0.0]);
            }
        }
        let last = &direct.cells[width];
        assert_eq!(means[width], 6.0);
        assert_eq!(last.mean[0].to_bits(), 6.0_f32.to_bits() + 1);

        let squares: Vec<_> = values
            .iter()
            .zip(means)
            .map(|(&x, mean)| (x - mean) * (x - mean))
            .collect();
        let variance = prefix_means(&squares, width)[width];
        assert_eq!(last.variance[0].to_bits(), variance.to_bits() + variance_ulps);

        // Against zero, covariance and B variance vanish, so structure is
        // one regardless of A variance. The control has the prefix means.
        // Adding the intensity offset absorbs the final mean difference.
        assert_eq!(last.covariance, 0.0);
        assert_eq!(last.variance[1], 0.0);
        assert_eq!(last.structure, 1.0);
        let baseline = &control.cells[width];
        assert_eq!(last.intensity_denominator, baseline.intensity_denominator);
        assert_eq!(last.intensity, baseline.intensity);
        assert_eq!(direct.similarity, control.similarity);
        assert_eq!(direct.distance, control.distance);
    }
}

// https://github.com/turian/verifyzimtohrli/issues/183
// The last window holds seven 6s and 6 + 2^-18. A larger expired value lifts the
// running prefix into a binade whose tie spacing drops the last bit.
#[test]
fn expired_prefix_drops_the_last_bit_on_either_axis() {
    use verifyzimtohrli::budgets::{direct_window_means, prefix_sum_window_means};

    let last = 6.0 + 2.0_f32.powi(-18);
    assert!(last > 6.0);
    let means = |first: f32, len: usize, window: usize| {
        let mut values = vec![6.0; len];
        values[0] = first;
        values[len - 1] = last;
        [
            prefix_sum_window_means(&values, window)[len - 1].to_bits(),
            direct_window_means(&values, window)[len - 1].to_bits(),
        ]
    };
    // Eight steps: the direct mean is one binary32 step above 6.
    let six = 6.0_f32.to_bits();
    assert_eq!(means(32.0, 9, 8), [six, six + 1]);
    // Five channels: an expired 32 keeps the bit and an expired 64 drops it.
    assert_eq!(means(32.0, 6, 5), [six + 2; 2]);
    assert_eq!(means(64.0, 6, 5), [six, six + 2]);
}
