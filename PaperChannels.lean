import Std

/-!
In §3.3 of arXiv:2509.26133v1 the command-line tools can combine channel
distances by L2. We test the 3 and 4 example from docs/publication/predictions.md in src/bin/odaq.rs.
We work in squared units and clear denominators. Integers represent distances
on a common exact scale. We assume no implementation or rounding rule.
-/
namespace PaperChannels

def sumSquares (a b : Int) : Int := a * a + b * b

-- Four times the difference between squared RMS and squared arithmetic mean.
theorem rms_mean_gap (a b : Int) :
    2 * sumSquares a b = (a + b) * (a + b) + (a - b) * (a - b) := by
  simp only [sumSquares, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

-- Duplicating a mono channel doubles squared L2 and preserves squared RMS.
theorem duplicated_channel (a : Int) : sumSquares a a = 2 * (a * a) := by
  unfold sumSquares
  omega

#print axioms rms_mean_gap
#print axioms duplicated_channel

end PaperChannels
