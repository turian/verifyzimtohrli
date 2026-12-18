#![forbid(unsafe_code)]
//! Deterministic executable claim and planted flush-to-zero negative control
//! for the binary32 ear-drum resonator subnormal limit cycle.
//!
//! Authority:
//! - Pinned `google/zimtohrli` `bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`
//!   (`cpp/zimt/zimtohrli.h` `Resonator::Update` and `reso_kernel[0]`), under
//!   the pinned `-ffp-contract=off` C++ build (GCC's default FP contraction on
//!   FMA-capable targets could fuse `kMul0 * acc0 + kMul1 * acc1`).
//! - Pinned `torchzimtohrli` `v0.9.3` (`3bfe4d3f4282052256942e57eb884c85b37d80ca`,
//!   `src/torchzimtohrli/_resonator.py` and `docs/filterbank.md`).
//! - Root-cause trace and erratum recorded in
//!   https://github.com/turian/torchzimtohrli/issues/208 and
//!   https://github.com/turian/torchzimtohrli/pull/337.

const MUL0: f32 = f32::from_bits(0x3f78_5e2d);
const MUL1: f32 = f32::from_bits(0xbcb4_fca2);
const RESONATOR_0: f32 = f32::from_bits(0xbbf9_d8ad);
const LINEAR_0: f32 = -0.19947158175459692_f32;

const SAMPLES: usize = 48_000;
const FIRST_SUBNORMAL_SAMPLE: usize = 5_086;
const SUBNORMAL_DRIVE_COUNT: usize = 42_592;
const CYCLE_START: usize = 6_319;
const CYCLE_PERIOD: usize = 44;

fn flush_subnormal(v: f32) -> f32 {
    if v.is_subnormal() {
        0.0_f32.copysign(v)
    } else {
        v
    }
}

fn subnormal_units(v: f32) -> i32 {
    let bits = v.to_bits();
    let mag = (bits & 0x7fff_ffff) as i32;
    assert!(
        mag < 0x0080_0000,
        "expected zero or binary32 subnormal, got 0x{bits:08x}"
    );
    if (bits & 0x8000_0000) != 0 {
        -mag
    } else {
        mag
    }
}

struct ReplaySummary {
    first_subnormal: Option<usize>,
    subnormal_drive_count: usize,
    nonzero_drive_count: usize,
    states: Vec<(f32, f32)>,
}

fn replay_unit_impulse(ftz: bool) -> ReplaySummary {
    let mut x = 0.0_f32;
    let mut y = 0.0_f32;
    let mut first_subnormal = None;
    let mut subnormal_drive_count = 0usize;
    let mut nonzero_drive_count = 0usize;
    let mut states = Vec::with_capacity(SAMPLES);

    for t in 0..SAMPLES {
        // For a 48,000-sample leading unit impulse [1, 0, ..., 0], window t = 0
        // multiplies only tap 0 of the 32-tap resonator and linear FIR kernels,
        // and all subsequent windows t >= 1 are identically zero.
        let u = if t == 0 { RESONATOR_0 } else { 0.0_f32 };
        let lin = if t == 0 { LINEAR_0 } else { 0.0_f32 };
        let drive = if ftz {
            let ax = flush_subnormal(MUL0 * flush_subnormal(x));
            let by = flush_subnormal(MUL1 * flush_subnormal(y));
            let sum = flush_subnormal(ax + by);
            x = flush_subnormal(sum + flush_subnormal(u));
            y = flush_subnormal(flush_subnormal(y) + x);
            flush_subnormal(x + flush_subnormal(lin))
        } else {
            // Bit-equivalent to C++ `Resonator::Update` under the pinned
            // `-ffp-contract=off` build (separate binary32 multiply and add).
            x = (MUL0 * x + MUL1 * y) + u;
            y += x;
            x + lin
        };
        if drive != 0.0_f32 {
            nonzero_drive_count += 1;
        }
        if drive.is_subnormal() {
            if first_subnormal.is_none() {
                first_subnormal = Some(t);
            }
            subnormal_drive_count += 1;
        }
        states.push((x, y));
    }

    ReplaySummary {
        first_subnormal,
        subnormal_drive_count,
        nonzero_drive_count,
        states,
    }
}

#[test]
fn resonator_binary32_subnormal_limit_cycle_and_ftz_negative_control() {
    // Verify the exact bit-level constants match the pinned decimal literals.
    assert_eq!(MUL0.to_bits(), (0.97018703367139569_f32).to_bits());
    assert_eq!(MUL1.to_bits(), (-0.02209312182872265_f32).to_bits());
    assert_eq!(RESONATOR_0.to_bits(), (-0.0076247065632976318_f32).to_bits());

    let standard = replay_unit_impulse(false);
    assert_eq!(standard.first_subnormal, Some(FIRST_SUBNORMAL_SAMPLE));
    assert_eq!(standard.subnormal_drive_count, SUBNORMAL_DRIVE_COUNT);
    let pct = (standard.subnormal_drive_count as f64) * 100.0 / (SAMPLES as f64);
    assert!(
        (pct - 88.733_333_333_333_33).abs() < 1e-9,
        "expected 88.733% subnormal drive samples, got {pct}"
    );

    let state_bits = |t: usize| (standard.states[t].0.to_bits(), standard.states[t].1.to_bits());

    // Exact entry into the 44-sample binary32 subnormal limit cycle at sample 6,319.
    assert_eq!(state_bits(CYCLE_START), state_bits(CYCLE_START + CYCLE_PERIOD));
    assert_ne!(
        state_bits(CYCLE_START - 1),
        state_bits(CYCLE_START - 1 + CYCLE_PERIOD)
    );
    for k in 1..CYCLE_PERIOD {
        assert_ne!(
            state_bits(CYCLE_START + k),
            state_bits(CYCLE_START),
            "unexpected sub-period {k}"
        );
    }
    for t in CYCLE_START..(SAMPLES - CYCLE_PERIOD) {
        assert_eq!(
            state_bits(t + CYCLE_PERIOD),
            state_bits(t),
            "limit cycle drifted at sample {t}"
        );
    }

    // Exact full-cycle extrema in signed units of 2^-149 across samples 6,319..6,363.
    let mut acc0_min = i32::MAX;
    let mut acc0_max = i32::MIN;
    let mut acc1_min = i32::MAX;
    let mut acc1_max = i32::MIN;
    for t in CYCLE_START..(CYCLE_START + CYCLE_PERIOD) {
        let (x, y) = standard.states[t];
        let u0 = subnormal_units(x);
        let u1 = subnormal_units(y);
        acc0_min = acc0_min.min(u0);
        acc0_max = acc0_max.max(u0);
        acc1_min = acc1_min.min(u1);
        acc1_max = acc1_max.max(u1);
    }
    assert_eq!((acc0_min, acc0_max), (-16, 16));
    assert_eq!((acc1_min, acc1_max), (-108, 112));

    // Planted flush-to-zero (FTZ) negative control: flushing subnormals preserves
    // bit-identical `(acc0, acc1)` states throughout the normal transient before
    // sample 5,086, yet completely eliminates subnormal drive samples and
    // collapses the 44-sample limit cycle into a period-1 fixed point with exact
    // zero `acc0` / `drive` and a frozen normal `acc1` below the `2^-126 / |MUL1|`
    // flush threshold (so `ftz(MUL1 * acc1) == 0.0`).
    let ftz = replay_unit_impulse(true);
    assert_eq!(ftz.first_subnormal, None);
    assert_eq!(ftz.subnormal_drive_count, 0);
    assert!(ftz.nonzero_drive_count > 4_000);
    for t in 0..FIRST_SUBNORMAL_SAMPLE {
        assert_eq!(
            (ftz.states[t].0.to_bits(), ftz.states[t].1.to_bits()),
            state_bits(t),
            "FTZ diverged from standard IEEE-754 before first subnormal at sample {t}"
        );
    }
    let ftz_fixed_y = ftz.states[CYCLE_START].1;
    assert!(!ftz_fixed_y.is_subnormal());
    assert!(ftz_fixed_y.abs() < f32::MIN_POSITIVE / MUL1.abs());
    assert_eq!(flush_subnormal(MUL1 * ftz_fixed_y), 0.0_f32);
    for t in CYCLE_START..SAMPLES {
        let (x, y) = ftz.states[t];
        assert_eq!(x, 0.0_f32, "expected exact zero acc0 under FTZ at sample {t}");
        assert!(
            !y.is_subnormal() && y.to_bits() == ftz_fixed_y.to_bits(),
            "expected frozen non-subnormal acc1 under FTZ at sample {t}, got {y}"
        );
    }
}
