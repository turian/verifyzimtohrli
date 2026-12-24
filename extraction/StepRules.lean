import Std

-- Frozen fragment of the rank model used only in the independent challenge.
namespace VerifyZimtohrli

inductive Move where
  | diagonal
  | reference
  | estimate
  deriving DecidableEq, Repr

def Preferred (d r e : Nat) : Move → Prop
  | .diagonal => d ≤ r ∧ d ≤ e
  | .reference => r < d ∧ r ≤ e
  | .estimate => e < d ∧ e < r

abbrev Grid := Nat → Nat → Nat

def advance (i j : Nat) : Move → Nat × Nat
  | .diagonal => (i + 1, j + 1)
  | .reference => (i + 1, j)
  | .estimate => (i, j + 1)

def choose (diagonal reference estimate : Nat) : Move :=
  if reference < diagonal then
    if estimate < reference then .estimate else .reference
  else
    if estimate < diagonal then .estimate else .diagonal

def runWalk (c : Grid) (a b : Nat) : Nat → Nat → Nat → List (Nat × Nat)
  | 0, i, j => [(i, j)]
  | fuel + 1, i, j =>
    if i = a ∨ j = b then [(i, j)] else
      let p := advance i j (choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1)))
      (i, j) :: runWalk c a b fuel p.1 p.2

def Step (c : Grid) (a b i j k l : Nat) : Prop :=
  i < a ∧ j < b ∧
  ∃ m, Preferred (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1)) m ∧
       advance i j m = (k, l)

inductive Walk (c : Grid) (a b : Nat) : Nat → Nat → Nat → Nat → Nat → Prop where
  | stop {i j : Nat} (hi : i ≤ a) (hj : j ≤ b) (edge : i = a ∨ j = b) :
      Walk c a b i j i j 0
  | more {i j k l x y n : Nat} (s : Step c a b i j k l)
      (tail : Walk c a b k l x y n) : Walk c a b i j x y (n + 1)

end VerifyZimtohrli
