//! Build RECORD-valid single-fault controls from the exact published archive.
use super::{Result, VERSION, WHEEL_PIN, sha256};

#[path = "wheel_edit.rs"]
mod wheel_edit;

#[derive(Clone, Copy, Debug)]
pub enum Fault {
    RightOnTie,
    NarrowExp,
    NarrowSqrt,
    DirectWindow,
}

impl Fault {
    pub const ALL: [Self; 4] = [
        Self::RightOnTie,
        Self::NarrowExp,
        Self::NarrowSqrt,
        Self::DirectWindow,
    ];

    fn edit(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::RightOnTie => (
                "torchzimtohrli/_alignment.py",
                "down_only = (down < diagonal) & (down <= right)\n        right_only = (right < diagonal) & (right < down)",
                "down_only = (down < diagonal) & (down < right)\n        right_only = (right < diagonal) & (right <= down)",
            ),
            Self::NarrowExp => (
                "torchzimtohrli/_filterbank.py",
                "return value.double().exp().float()",
                "return value.exp()",
            ),
            Self::NarrowSqrt => (
                "torchzimtohrli/_nsim.py",
                "return values.double().sqrt().float()",
                "return values.sqrt()",
            ),
            Self::DirectWindow => (
                "torchzimtohrli/_nsim.py",
                "return torch.cat((head, tail - past), dim=dim)",
                "return _window_sum(values, width, dim, leading=False)",
            ),
        }
    }
}

pub fn mutate(original: &[u8], fault: Fault) -> Result<Vec<u8>> {
    wheel_edit::rewrite(original, WHEEL_PIN, VERSION, fault.edit())
}
