//! Predictions for the first resonator Dot32, before the direct path.
//! Google bca3c9cd, cpp/zimt/zimtohrli.cc:91-100,492-494 and zimtohrli.h:335-338.

#[test]
fn tap_one_survives_only_in_a_separate_lane_without_contraction() {
    // reso_kernel words at 0, 1 and 4 (also in src/bin/resonator.rs).
    let [h0, h1, h4] = [0xbbf9_d8ad, 0x3b80_22f1, 0xbb37_0d54].map(f32::from_bits);
    let tiny = f32::from_bits(0x2b80_0000); // 2^-40
    let reduce = |x1: f32, mac: fn(f32, f32, f32) -> f32| {
        // All other inputs in the 32-sample window are zero.
        let mut scalar = 0.0;
        let mut lanes = [0.0; 4];
        for (i, x, h) in [(0_usize, h4, h0), (1, x1, h1), (4, -h0, h4)] {
            scalar = mac(x, h, scalar);
            let lane = &mut lanes[i % 4];
            *lane = mac(x, h, *lane);
        }
        // Highway 7fff3c66, generic_ops-inl.h:1149-1155 (Reverse4, Reverse2).
        let [a, b, c, d] = lanes;
        (scalar.to_bits(), ((a + d) + (b + c)).to_bits())
    };

    // SSE2 MulAdd (x86_128-inl.h:7313-7320), -ffp-contract=off.
    let separate = |x: f32, h: f32, sum: f32| x * h + sum;
    // Scaling h1 subtracts 40 from its exponent. This is below half an
    // ulp at the first product, so the scalar loses it before cancellation.
    let first = h4 * h0;
    assert_eq!(first.to_bits(), 0x37b2_a6e6);
    assert_eq!(separate(tiny, h1, first).to_bits(), first.to_bits());
    assert_eq!(reduce(tiny, separate), (0, 0x2780_22f1));
    assert_eq!(reduce(0.0, separate), (0, 0));

    // Fusing tap 4 exposes round(h4*h0) - h4*h0 in both orders.
    assert_eq!(reduce(tiny, f32::mul_add), (0x2b32_3c78, 0x2b33_3cbe));
}
