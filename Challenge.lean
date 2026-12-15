import Std

-- Frozen independently of the solution module. The diagonal wins even
-- when one or both other moves have exactly its cost.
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

end VerifyZimtohrli
