//! Compare the actual discrete decision to an independently ordered oracle.
#![forbid(unsafe_code)]
#[allow(dead_code)]
#[path = "../../src/alignment_step.rs"]
mod model;

pub fn check([i, j, a, b, d, r, e]: [u32; 7]) {
    let expected = if i >= a || j >= b {
        (i, j)
    } else {
        let choices = [(d, 0, (i + 1, j + 1)), (r, 1, (i + 1, j)), (e, 2, (i, j + 1))];
        choices.into_iter().min().unwrap().2
    };
    assert_eq!(model::step(i, j, a, b, r < d, e < r, e < d), expected);
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn distinguishes_an_axial_move_on_a_three_way_tie() {
        check([0, 0, 1, 1, 0, 0, 0]);
        assert_ne!(model::step(0, 0, 1, 1, false, false, false), (1, 0));
        check([u32::MAX - 1, 0, u32::MAX, 1, 1, 2, 3]);
    }

    proptest! {
        #[test]
        fn selector(mut words in any::<[u32; 7]>(), ties in any::<bool>()) {
            if ties {
                for word in &mut words[4..] {
                    *word %= 3;
                }
            }
            check(words);
        }
    }
}
