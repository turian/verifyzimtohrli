//! No stored word decodes to NaN or infinity.
use super::{Dtype, finite_value};

#[kani::proof]
fn decoded_words_are_finite() {
    let dtype = match kani::any::<u8>() % 4 {
        0 => Dtype::F32,
        1 => Dtype::F64,
        2 => Dtype::U32,
        _ => Dtype::I32,
    };
    let bits: u64 = kani::any();
    let value = finite_value(dtype, bits);
    let special = match dtype {
        Dtype::F32 => (bits as u32) & 0x7f80_0000 == 0x7f80_0000,
        Dtype::F64 => bits & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000,
        Dtype::U32 | Dtype::I32 => false,
    };
    assert!(value.is_none() == special);
    if let Some(v) = value {
        assert!(v.is_finite());
    }
    kani::cover!(value.is_none());
    // Subnormal words are ordinary values.
    kani::cover!(matches!(value, Some(v) if v > 0.0 && v < f64::MIN_POSITIVE));
}
