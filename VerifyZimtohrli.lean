import Std

/-!
We model one interior decision on three finite natural-number costs.
We use the DTW function in zimtohrli.cc, lines 567–618 at revision
bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94. Lines 605–614 give the
candidate order and strict comparison that determine our choice.
We assume the diagonal cost is admissible. We omit floating-point
sentinels, edge checks and the prefix recurrence. These statements apply
only to this model. We have no extraction or implementation proof.
-/
namespace VerifyZimtohrli

inductive Move where
  | diagonal
  | reference
  | estimate
  deriving DecidableEq, Repr

def choose (diagonal reference estimate : Nat) : Move :=
  if reference < diagonal then
    if estimate < reference then .estimate else .reference
  else
    if estimate < diagonal then .estimate else .diagonal

theorem diagonal_priority (d r e : Nat) (hr : d ≤ r) (he : d ≤ e) :
    choose d r e = .diagonal := by
  unfold choose
  rw [if_neg (Nat.not_lt.mpr hr), if_neg (Nat.not_lt.mpr he)]

theorem axial_priority (d r : Nat) (hr : r < d) :
    choose d r r = .reference := by
  unfold choose
  rw [if_pos hr, if_neg (Nat.lt_irrefl r)]

-- Replacing the final strict comparison with ≤ changes this choice.
example : choose 1 0 0 ≠ .estimate := by decide

#print axioms diagonal_priority
#print axioms axial_priority

end VerifyZimtohrli
