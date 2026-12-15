import Std

/-!
We model the forward walk over a nonempty rectangle of ranked costs.
We use the DTW function in zimtohrli.cc, lines 567–618 at revision
bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94. Lines 605–614 give the
candidate order and strict comparison that determine our choice.
The model starts after the prefix recurrence. See docs/lean.md for the
order assumptions, sentinel convention and gap to the executable code.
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

-- The relation specifies the minimum and breaks ties by the candidate's
-- position. It does not call the executable selector.
def Preferred (d r e : Nat) : Move → Prop
  | .diagonal => d ≤ r ∧ d ≤ e
  | .reference => r < d ∧ r ≤ e
  | .estimate => e < d ∧ e < r

theorem choose_spec (d r e : Nat) : Preferred d r e (choose d r e) := by
  unfold choose
  split <;> split <;> simp only [Preferred] <;> omega

theorem preferred_unique {d r e : Nat} {m n : Move}
    (hm : Preferred d r e m) (hn : Preferred d r e n) : m = n := by
  cases m <;> cases n <;> simp only [Preferred] at hm hn <;> first | rfl | omega

-- We restrict this total function to the rectangle [0,a] × [0,b].
-- At an interior point all three successors are in bounds.
abbrev Grid := Nat → Nat → Nat

def advance (i j : Nat) : Move → Nat × Nat
  | .diagonal => (i + 1, j + 1)
  | .reference => (i + 1, j)
  | .estimate => (i, j + 1)

def Step (c : Grid) (a b i j k l : Nat) : Prop :=
  i < a ∧ j < b ∧
  ∃ m, Preferred (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1)) m ∧
       advance i j m = (k, l)

theorem interior_step (c : Grid) {a b i j : Nat} (hi : i < a) (hj : j < b) :
    ∃ k l, Step c a b i j k l := by
  let m := choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1))
  let p := advance i j m
  exact ⟨p.1, p.2, hi, hj, m, choose_spec _ _ _, rfl⟩

theorem step_unique {c : Grid} {a b i j k l u v : Nat}
    (s : Step c a b i j k l) (t : Step c a b i j u v) : (k, l) = (u, v) := by
  rcases s with ⟨_, _, m, hm, hs⟩
  rcases t with ⟨_, _, n, hn, ht⟩
  exact hs.symm.trans ((congrArg (advance i j) (preferred_unique hm hn)).trans ht)

theorem step_bounds {c : Grid} {a b i j k l : Nat} (s : Step c a b i j k l) :
    k ≤ a ∧ l ≤ b ∧ i + j < k + l := by
  rcases s with ⟨hi, hj, m, _, hp⟩
  cases m <;> simp [advance] at hp <;> omega

-- Walk c a b i j x y n records n moves from (i,j) to (x,y). Only an
-- edge admits stop, and only an interior point admits another move.
inductive Walk (c : Grid) (a b : Nat) : Nat → Nat → Nat → Nat → Nat → Prop where
  | stop {i j : Nat} (hi : i ≤ a) (hj : j ≤ b) (edge : i = a ∨ j = b) :
      Walk c a b i j i j 0
  | more {i j k l x y n : Nat} (s : Step c a b i j k l)
      (tail : Walk c a b k l x y n) : Walk c a b i j x y (n + 1)

theorem walk_bounds {c : Grid} {a b i j x y n : Nat} (w : Walk c a b i j x y n) :
    x ≤ a ∧ y ≤ b ∧ (x = a ∨ y = b) ∧ i + j + n ≤ x + y := by
  induction w with
  | stop hi hj edge => exact ⟨hi, hj, edge, by omega⟩
  | more s _ ih =>
    obtain ⟨_, _, progress⟩ := step_bounds s
    obtain ⟨hx, hy, edge, count⟩ := ih
    exact ⟨hx, hy, edge, by omega⟩

-- Existence prevents the bounds theorem from being true only vacuously.
-- One move consumes at least one unit of remaining Manhattan distance.
theorem walk_exists (c : Grid) (a b fuel : Nat) :
    ∀ i j : Nat, i ≤ a → j ≤ b → a + b ≤ i + j + fuel →
      ∃ x y n, Walk c a b i j x y n := by
  induction fuel with
  | zero =>
    intro i j hi hj h
    exact ⟨i, j, 0, .stop hi hj (Or.inl (by omega))⟩
  | succ fuel ih =>
    intro i j hi hj h
    by_cases edge : i = a ∨ j = b
    · exact ⟨i, j, 0, .stop hi hj edge⟩
    · have hi' : i < a := by omega
      have hj' : j < b := by omega
      obtain ⟨k, l, s⟩ := interior_step c hi' hj'
      obtain ⟨hk, hl, progress⟩ := step_bounds s
      obtain ⟨x, y, n, tail⟩ := ih k l hk hl (by omega)
      exact ⟨x, y, n + 1, .more s tail⟩

theorem from_origin (c : Grid) (a b : Nat) :
    ∃ x y n, Walk c a b 0 0 x y n ∧ (x = a ∨ y = b) ∧ n ≤ a + b := by
  obtain ⟨x, y, n, w⟩ := walk_exists c a b (a + b) 0 0
    (Nat.zero_le _) (Nat.zero_le _) (by omega)
  obtain ⟨hx, hy, edge, count⟩ := walk_bounds w
  exact ⟨x, y, n, w, edge, by omega⟩

-- Changing only the last axial comparison to ≤ chooses the wrong winner.
def changedTie (d r e : Nat) : Move :=
  if r < d then
    if e ≤ r then .estimate else .reference
  else
    if e < d then .estimate else .diagonal

theorem tie_mutation :
    choose 2 1 1 = .reference ∧ changedTie 2 1 1 = .estimate ∧
    ¬ Preferred 2 1 1 (changedTie 2 1 1) := by
  refine ⟨by decide, by decide, ?_⟩
  change ¬ (1 < 2 ∧ 1 < 1)
  decide

-- On a 1×2 grid a forced move to the far corner violates the edge rule.
theorem forced_tail_rejected (c : Grid) :
    Walk c 0 1 0 0 0 0 0 ∧ ¬ Step c 0 1 0 0 0 1 := by
  constructor
  · exact .stop (by decide) (by decide) (Or.inl rfl)
  · intro s
    exact (Nat.lt_irrefl 0) s.1

#print axioms diagonal_priority
#print axioms axial_priority
#print axioms choose_spec
#print axioms preferred_unique
#print axioms interior_step
#print axioms step_unique
#print axioms step_bounds
#print axioms walk_bounds
#print axioms walk_exists
#print axioms from_origin
#print axioms tie_mutation
#print axioms forced_tail_rejected

end VerifyZimtohrli
