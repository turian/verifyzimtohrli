//! What one drive sample leaves in Google's three cascaded accumulators.
//!
//! The pinned loop (`cpp/zimt/zimtohrli.cc`, `bca3c9cd`, lines 157-181) decays each
//! accumulator, adds the updated one before it, reads the third, and only then adds the
//! new drive to the first. So `k` samples after a unit drive the third holds
//! `T(k) d^k`, where `T(k) = k (k + 1) / 2` and `d` is the decay. The current drive
//! has no share in the current energy. See `docs/filter.md`.
//!
//! We work in exact integers for one real component, with the phasor factored into the
//! drive. Binary32 rounding, the phasor recurrence and its renormalization are outside.

/// Third accumulator at each sample. `drive_first` plants the wrong update order.
fn cascade(decay: i128, drive: &[i128], drive_first: bool) -> Vec<i128> {
    let [mut first, mut second, mut third] = [0_i128; 3];
    drive
        .iter()
        .map(|&u| {
            first *= decay;
            if drive_first {
                first += u;
            }
            second = second * decay + first;
            third = third * decay + second;
            if !drive_first {
                first += u;
            }
            third
        })
        .collect()
}

/// The closed form: each earlier drive `u[s]` leaves `T(n - s) d^(n - s) u[s]` at `n`.
fn oracle(decay: i128, drive: &[i128]) -> Vec<i128> {
    (0..drive.len())
        .map(|n| {
            (0..n)
                .map(|s| {
                    let k = u32::try_from(n - s).unwrap();
                    i128::from(k) * i128::from(k + 1) / 2 * decay.pow(k) * drive[s]
                })
                .sum()
        })
        .collect()
}

#[test]
fn each_early_impulse_leaves_triangular_coefficients_and_decay_powers() {
    for decay in [-3, 1, 2, 3, 7] {
        for position in 0..8 {
            let mut drive = [0_i128; 24];
            drive[position] = 1;
            let expected = oracle(decay, &drive);
            assert_eq!(cascade(decay, &drive, false), expected);
            assert_eq!(expected[position], 0);
            assert_eq!(expected[position + 1], decay);
            assert_eq!(expected[position + 2], 3 * decay * decay);
        }
    }
}

#[test]
fn several_drives_add_and_the_wrong_update_order_differs() {
    let drive = [5, -3, 0, 7, 1, -11, 4, 0, 0, 2];
    assert_eq!(cascade(3, &drive, false), oracle(3, &drive));
    // Driving the first accumulator early shifts every coefficient by one sample.
    let impulse = [1, 0, 0, 0];
    assert_eq!(cascade(2, &impulse, false), [0, 2, 12, 48]);
    assert_eq!(cascade(2, &impulse, true), [1, 6, 24, 80]);
}
