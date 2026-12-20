import Std

namespace VerifyZimtohrli

-- Assume unit intensity and structures 1 - 2^-24 or 1. Cross-multiply
-- the exact mean against the midpoint 1 - 2^-25. At equality ties-to-even
-- selects 1. The Rust controls check the actual cast for 256 cells.
theorem nsim_rounding_threshold (low same : Nat) (_nonempty : 0 < low + same) :
    (2 * (16777215 * low + 16777216 * same) < 33554431 * (low + same)) ↔
      low + same < 2 * low := by
  omega

#print axioms nsim_rounding_threshold

-- We need only the sign homogeneity of each linear analyzer component.
-- Reals satisfy the three scalar identities. Floating point requires replay.
theorem polarity_energy {X R : Type} [Neg X] [Neg R] [Add R] [Mul R]
    (re im : X → R)
    (hr : ∀ s, re (-s) = -(re s)) (hi : ∀ s, im (-s) = -(im s))
    (left : ∀ a b : R, (-a) * b = -(a * b))
    (right : ∀ a b : R, a * (-b) = -(a * b))
    (inv : ∀ a : R, -(-a) = a) (signal : X) :
    re (-signal) * re (-signal) + im (-signal) * im (-signal) =
    re signal * re signal + im signal * im signal := by
  simp only [hr, hi, left, right, inv]

#print axioms polarity_energy

-- These implications assume only the displayed laws of the scores.
section Scores
universe u v w
variable {X : Type u} {D : Type v} {S : Type w}

theorem mutual_zero_substitution [OfNat D 0] [Add D] [LE D] (d : X → X → D)
    (left : ∀ t : D, 0 + t = t) (right : ∀ t : D, t + 0 = t)
    (anti : ∀ x y : D, x ≤ y → y ≤ x → x = y)
    (tri : ∀ x y z, d x z ≤ d x y + d y z)
    (a b c : X) (ab : d a b = 0) (ba : d b a = 0) :
    d a c = d b c ∧ d c a = d c b := by
  have oneWay (x y : X) (h : d x y = 0) : d x c ≤ d y c ∧ d c y ≤ d c x := by
    have p := tri x y c
    have q := tri c x y
    rw [h, left] at p
    rw [h, right] at q
    exact ⟨p, q⟩
  obtain ⟨p, q⟩ := oneWay a b ab
  obtain ⟨r, t⟩ := oneWay b a ba
  exact ⟨anti _ _ p r, anti _ _ t q⟩

theorem ranking_cycle_obstruction (d : X → X → D) (pref : D → D → Prop) (a b c : X)
    (ha : pref (d a b) (d a c)) (hb : pref (d b c) (d b a)) (hc : pref (d c a) (d c b))
    (s : X → X → S) (sym : ∀ x y, s x y = s y x) (lt : S → S → Prop)
    (irr : ∀ x, ¬ lt x x) (tr : ∀ x y z, lt x y → lt y z → lt x z) :
    ¬ (∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z)) := by
  intro keep
  have p := keep a b c ha
  have q := keep b c a hb
  rw [sym a b, sym a c] at p
  rw [sym b c] at q
  exact irr _ (tr _ _ _ q (tr _ _ _ p (keep c a b hc)))

#print axioms mutual_zero_substitution
#print axioms ranking_cycle_obstruction
end Scores

/-!
We model the forward walk over a nonempty rectangle of ranked costs.
We use the DTW function in zimtohrli.cc, lines 567–618 at revision
bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94. Lines 605–614 give the
candidate order and strict comparison that determine our choice.
The model starts after the prefix recurrence. See docs/lean.md for the
order assumptions, sentinel convention and gap to the executable code.
-/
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
  simp [choose, Nat.not_lt.mpr hr, Nat.not_lt.mpr he]

-- We restrict this total function to the rectangle [0,a] × [0,b].
-- At an interior point all three successors are in bounds.
abbrev Grid := Nat → Nat → Nat

def advance (i j : Nat) : Move → Nat × Nat
  | .diagonal => (i + 1, j + 1)
  | .reference => (i + 1, j)
  | .estimate => (i, j + 1)

-- Fuel counts moves. Even a truncated result includes its current cell.
def runWalk (c : Grid) (a b : Nat) : Nat → Nat → Nat → List (Nat × Nat)
  | 0, i, j => [(i, j)]
  | fuel + 1, i, j =>
    if i = a ∨ j = b then [(i, j)] else
      let p := advance i j (choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1)))
      (i, j) :: runWalk c a b fuel p.1 p.2

-- Exact scaled-integer DTW prefix recurrence matching cpp/zimt/zimtohrli.cc:555-596.
-- Border cells other than (0, 0) hold `sentinel`. Diagonal moves pay `diagWeight * localCost`
-- and axial moves pay `axialWeight * localCost`.
def dtwRow (localCost : Grid) (diagWeight axialWeight sentinel rowIdx : Nat)
    (prevRow : Nat → Nat) : Nat → Nat
  | 0 => sentinel
  | k + 1 =>
    let cell := localCost rowIdx (k + 1)
    let sync := prevRow k + diagWeight * cell
    let refOnly := prevRow (k + 1) + axialWeight * cell
    let estOnly := dtwRow localCost diagWeight axialWeight sentinel rowIdx prevRow k + axialWeight * cell
    min sync (min refOnly estOnly)

def dtwCost (localCost : Grid) (diagWeight axialWeight sentinel : Nat) : Nat → Nat → Nat
  | 0, 0 => 0
  | 0, _ + 1 => sentinel
  | i + 1, j =>
    dtwRow localCost diagWeight axialWeight sentinel (i + 1)
      (dtwCost localCost diagWeight axialWeight sentinel i) j

def retreat (i j : Nat) : Move → Nat × Nat
  | .diagonal => (i - 1, j - 1)
  | .reference => (i - 1, j)
  | .estimate => (i, j - 1)

def runBacktrackRev (localCost : Grid) (diagWeight axialWeight sentinel : Nat) :
    Nat → Nat → Nat → List (Nat × Nat)
  | 0, i, j => [(i, j)]
  | fuel + 1, i, j =>
    if i = 0 ∨ j = 0 then [(i, j)] else
      let cell := localCost i j
      let d := dtwCost localCost diagWeight axialWeight sentinel (i - 1) (j - 1) + diagWeight * cell
      let r := dtwCost localCost diagWeight axialWeight sentinel (i - 1) j + axialWeight * cell
      let e := dtwCost localCost diagWeight axialWeight sentinel i (j - 1) + axialWeight * cell
      let p := retreat i j (choose d r e)
      (i, j) :: runBacktrackRev localCost diagWeight axialWeight sentinel fuel p.1 p.2

def runBacktrack (localCost : Grid) (diagWeight axialWeight sentinel a b : Nat) :
    List (Nat × Nat) :=
  (runBacktrackRev localCost diagWeight axialWeight sentinel (a + b) a b).reverse

def stepCost (localCost : Grid) (diagWeight axialWeight : Nat)
    (src dst : Nat × Nat) : Nat :=
  if dst.1 = src.1 + 1 ∧ dst.2 = src.2 + 1 then
    diagWeight * localCost dst.1 dst.2
  else if (dst.1 = src.1 + 1 ∧ dst.2 = src.2) ∨ (dst.2 = src.2 + 1 ∧ dst.1 = src.1) then
    axialWeight * localCost dst.1 dst.2
  else 0

def pathCost (localCost : Grid) (diagWeight axialWeight : Nat) :
    List (Nat × Nat) → Nat
  | [] => 0
  | [_] => 0
  | p :: q :: rest =>
    stepCost localCost diagWeight axialWeight p q +
      pathCost localCost diagWeight axialWeight (q :: rest)

-- Endpoint incompleteness: on an equal-length 3 × 3 matrix, the pinned forward
-- greedy walk terminates strictly before (2, 2), while backward DTW traceback
-- reaches (2, 2) with optimal DP cost.
theorem forward_walk_incomplete_endpoint (diagWeight axialWeight : Nat)
    (hpos : 0 < diagWeight) (hle : diagWeight ≤ axialWeight) :
    ∃ (localCost : Grid) (sentinel : Nat),
      let dp := dtwCost localCost diagWeight axialWeight sentinel
      let fwd := runWalk dp 2 2 4 0 0
      let bwd := runBacktrack localCost diagWeight axialWeight sentinel 2 2
      (∀ i j, 1 ≤ i → i ≤ 2 → 1 ≤ j → j ≤ 2 → dp i j < sentinel) ∧
      fwd.head? = some (0, 0) ∧
      fwd.getLast? ≠ some (2, 2) ∧
      bwd.head? = some (0, 0) ∧
      bwd.getLast? = some (2, 2) ∧
      pathCost localCost diagWeight axialWeight bwd = dp 2 2 := by
  let localCost : Grid := fun i j => if i = 2 ∧ (j = 1 ∨ j = 2) then 1 else 0
  let sentinel : Nat := 10 * axialWeight
  have haw : 0 < axialWeight := Nat.lt_of_lt_of_le hpos hle
  have h10pos : 0 < sentinel := Nat.mul_pos (by decide) haw
  have haw_lt_10 : axialWeight < sentinel := by
    have h1 : 1 * axialWeight < 10 * axialWeight := Nat.mul_lt_mul_of_pos_right (by decide) haw
    simpa only [Nat.one_mul] using h1
  have haw_le_10 : axialWeight ≤ sentinel := Nat.le_of_lt haw_lt_10
  have h11 : dtwCost localCost diagWeight axialWeight sentinel 1 1 = 0 := by
    change min (0 + diagWeight * 0) (min (sentinel + axialWeight * 0) (sentinel + axialWeight * 0)) = 0
    simp only [Nat.mul_zero, Nat.add_zero]
    exact Nat.min_eq_left (Nat.zero_le _)
  have h12 : dtwCost localCost diagWeight axialWeight sentinel 1 2 = 0 := by
    change min (sentinel + diagWeight * 0) (min (sentinel + axialWeight * 0)
      (dtwCost localCost diagWeight axialWeight sentinel 1 1 + axialWeight * 0)) = 0
    rw [h11]
    simp only [Nat.mul_zero, Nat.add_zero]
    rw [Nat.min_eq_right (Nat.zero_le _), Nat.min_eq_right (Nat.zero_le _)]
  have h21 : dtwCost localCost diagWeight axialWeight sentinel 2 1 = axialWeight := by
    change min (sentinel + diagWeight * 1)
      (min (dtwCost localCost diagWeight axialWeight sentinel 1 1 + axialWeight * 1)
        (sentinel + axialWeight * 1)) = axialWeight
    rw [h11]
    simp only [Nat.mul_one, Nat.zero_add]
    rw [Nat.min_eq_left (Nat.le_add_left _ _),
      Nat.min_eq_right (Nat.le_trans haw_le_10 (Nat.le_add_right _ _))]
  have h22 : dtwCost localCost diagWeight axialWeight sentinel 2 2 = diagWeight := by
    change min (dtwCost localCost diagWeight axialWeight sentinel 1 1 + diagWeight * 1)
      (min (dtwCost localCost diagWeight axialWeight sentinel 1 2 + axialWeight * 1)
        (dtwCost localCost diagWeight axialWeight sentinel 2 1 + axialWeight * 1)) = diagWeight
    rw [h11, h12, h21]
    simp only [Nat.mul_one, Nat.zero_add]
    rw [Nat.min_eq_left (Nat.le_add_left _ _), Nat.min_eq_left hle]
  have hc0 : choose (dtwCost localCost diagWeight axialWeight sentinel 1 1)
      (dtwCost localCost diagWeight axialWeight sentinel 1 0)
      (dtwCost localCost diagWeight axialWeight sentinel 0 1) = .diagonal := by
    rw [h11]
    change choose 0 sentinel sentinel = .diagonal
    unfold choose
    rw [ite_eq_right (Nat.not_lt_zero _), ite_eq_right (Nat.not_lt_zero _)]
  have hc1 : choose (dtwCost localCost diagWeight axialWeight sentinel 2 2)
      (dtwCost localCost diagWeight axialWeight sentinel 2 1)
      (dtwCost localCost diagWeight axialWeight sentinel 1 2) = .estimate := by
    rw [h22, h21, h12]
    unfold choose
    rw [ite_eq_right (Nat.not_lt.mpr hle), ite_eq_left hpos]
  have hb2 : choose (dtwCost localCost diagWeight axialWeight sentinel 1 1 + diagWeight * localCost 2 2)
      (dtwCost localCost diagWeight axialWeight sentinel 1 2 + axialWeight * localCost 2 2)
      (dtwCost localCost diagWeight axialWeight sentinel 2 1 + axialWeight * localCost 2 2) = .diagonal := by
    rw [h11, h12, h21]
    change choose (0 + diagWeight * 1) (0 + axialWeight * 1) (axialWeight + axialWeight * 1) = .diagonal
    simp only [Nat.mul_one, Nat.zero_add]
    unfold choose
    rw [ite_eq_right (Nat.not_lt.mpr hle),
      ite_eq_right (Nat.not_lt.mpr (Nat.le_trans hle (Nat.le_add_left _ _)))]
  have hb1 : choose (dtwCost localCost diagWeight axialWeight sentinel 0 0 + diagWeight * localCost 1 1)
      (dtwCost localCost diagWeight axialWeight sentinel 0 1 + axialWeight * localCost 1 1)
      (dtwCost localCost diagWeight axialWeight sentinel 1 0 + axialWeight * localCost 1 1) = .diagonal := by
    change choose (0 + diagWeight * 0) (sentinel + axialWeight * 0) (sentinel + axialWeight * 0) = .diagonal
    simp only [Nat.mul_zero, Nat.add_zero]
    unfold choose
    rw [ite_eq_right (Nat.not_lt_zero _), ite_eq_right (Nat.not_lt_zero _)]
  have hfwd : runWalk (dtwCost localCost diagWeight axialWeight sentinel) 2 2 4 0 0 =
      [(0, 0), (1, 1), (1, 2)] := by
    unfold runWalk
    rw [ite_eq_right (by decide : ¬ (0 = 2 ∨ 0 = 2)), hc0]
    dsimp only [advance]
    unfold runWalk
    rw [ite_eq_right (by decide : ¬ (1 = 2 ∨ 1 = 2)), hc1]
    dsimp only [advance]
    unfold runWalk
    rw [ite_eq_left (by decide : 1 = 2 ∨ 2 = 2)]
  have hbwd : runBacktrack localCost diagWeight axialWeight sentinel 2 2 =
      [(0, 0), (1, 1), (2, 2)] := by
    unfold runBacktrack runBacktrackRev
    rw [ite_eq_right (by decide : ¬ (2 = 0 ∨ 2 = 0))]
    dsimp only
    rw [hb2]
    dsimp only [retreat]
    unfold runBacktrackRev
    rw [ite_eq_right (by decide : ¬ (1 = 0 ∨ 1 = 0))]
    dsimp only
    rw [hb1]
    dsimp only [retreat]
    unfold runBacktrackRev
    rw [ite_eq_left (by decide : 0 = 0 ∨ 0 = 0)]
    rfl
  refine ⟨localCost, sentinel, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i j hi1 hi2 hj1 hj2
    match i, j with
    | 1, 1 => rw [h11]; exact h10pos
    | 1, 2 => rw [h12]; exact h10pos
    | 2, 1 => rw [h21]; exact haw_lt_10
    | 2, 2 => rw [h22]; exact Nat.lt_of_le_of_lt hle haw_lt_10
    | 0, _ => exact absurd hi1 (by decide)
    | _, 0 => exact absurd hj1 (by decide)
    | _ + 3, _ => exact absurd (Nat.le_trans (Nat.le_add_left 3 _) hi2) (by decide)
    | _, _ + 3 => exact absurd (Nat.le_trans (Nat.le_add_left 3 _) hj2) (by decide)
  · rw [hfwd]; rfl
  · rw [hfwd]; decide
  · rw [hbwd]; rfl
  · rw [hbwd]; rfl
  · rw [hbwd, h22]
    change (if 1 = 0 + 1 ∧ 1 = 0 + 1 then diagWeight * 0 else axialWeight * 0) +
      ((if 2 = 1 + 1 ∧ 2 = 1 + 1 then diagWeight * 1 else axialWeight * 1) + 0) = diagWeight
    simp only [Nat.mul_zero, Nat.mul_one, Nat.zero_add, Nat.add_zero, ite_true, and_self]

-- Strict suboptimality: on an equal-length 4 × 4 matrix, both the pinned forward
-- greedy walk and backward DTW traceback connect (0, 0) to (3, 3), yet the forward
-- greedy walk incurs strictly higher total accumulated cost than backward traceback.
theorem forward_walk_strictly_suboptimal (diagWeight axialWeight : Nat)
    (hpos : 0 < diagWeight) (hle : diagWeight ≤ axialWeight)
    (hhalf : axialWeight < 2 * diagWeight) :
    ∃ (localCost : Grid) (sentinel : Nat),
      let dp := dtwCost localCost diagWeight axialWeight sentinel
      let fwd := runWalk dp 3 3 6 0 0
      let bwd := runBacktrack localCost diagWeight axialWeight sentinel 3 3
      (∀ i j, 1 ≤ i → i ≤ 3 → 1 ≤ j → j ≤ 3 → dp i j < sentinel) ∧
      fwd.head? = some (0, 0) ∧
      fwd.getLast? = some (3, 3) ∧
      bwd.head? = some (0, 0) ∧
      bwd.getLast? = some (3, 3) ∧
      pathCost localCost diagWeight axialWeight bwd = dp 3 3 ∧
      pathCost localCost diagWeight axialWeight bwd <
        pathCost localCost diagWeight axialWeight fwd := by
  let localCost : Grid := fun i j =>
    if i = 1 ∧ j = 1 then 0
    else if i = 2 ∧ j = 1 then 1
    else if i = 2 ∧ j = 2 then 2
    else if i = 3 ∧ j = 3 then 0
    else 10
  let sentinel : Nat := 100 * axialWeight
  have haw : 0 < axialWeight := Nat.lt_of_lt_of_le hpos hle
  have h100pos : 0 < sentinel := Nat.mul_pos (by decide) haw
  have mul_lt : ∀ {c d : Nat}, c < d → c * axialWeight < d * axialWeight :=
    fun h => Nat.mul_lt_mul_of_pos_right h haw
  have mul_le : ∀ {c d : Nat}, c ≤ d → c * axialWeight ≤ d * axialWeight :=
    fun h => Nat.mul_le_mul_right axialWeight h
  have mul_le_d : ∀ {c : Nat}, c * diagWeight ≤ c * axialWeight :=
    fun {c} => Nat.mul_le_mul_left c hle
  have h10_le_100 : 10 * axialWeight ≤ sentinel := mul_le (by decide)
  have h20_le_100 : 20 * axialWeight ≤ sentinel := mul_le (by decide)
  have h11_le_100 : 11 * axialWeight ≤ sentinel := mul_le (by decide)
  have haw_le_100 : axialWeight ≤ sentinel := by
    simpa only [Nat.one_mul] using mul_le (c := 1) (d := 100) (by decide)
  have h11 : dtwCost localCost diagWeight axialWeight sentinel 1 1 = 0 := by
    change min (0 + diagWeight * 0) (min (sentinel + axialWeight * 0) (sentinel + axialWeight * 0)) = 0
    simp only [Nat.mul_zero, Nat.add_zero]
    exact Nat.min_eq_left (Nat.zero_le _)
  have h12 : dtwCost localCost diagWeight axialWeight sentinel 1 2 = 10 * axialWeight := by
    change min (sentinel + diagWeight * 10)
      (min (sentinel + axialWeight * 10)
        (dtwCost localCost diagWeight axialWeight sentinel 1 1 + axialWeight * 10)) = 10 * axialWeight
    rw [h11, Nat.zero_add, Nat.mul_comm axialWeight 10]
    rw [Nat.min_eq_right (Nat.le_add_left _ _),
      Nat.min_eq_right (Nat.le_trans h10_le_100 (Nat.le_add_right _ _))]
  have h13 : dtwCost localCost diagWeight axialWeight sentinel 1 3 = 20 * axialWeight := by
    change min (sentinel + diagWeight * 10)
      (min (sentinel + axialWeight * 10)
        (dtwCost localCost diagWeight axialWeight sentinel 1 2 + axialWeight * 10)) = 20 * axialWeight
    rw [h12, Nat.mul_comm axialWeight 10, ← Nat.add_mul 10 10 axialWeight]
    rw [Nat.min_eq_right (Nat.le_trans h20_le_100 (Nat.le_add_right _ _)),
      Nat.min_eq_right (Nat.le_trans h20_le_100 (Nat.le_add_right _ _))]
  have h21 : dtwCost localCost diagWeight axialWeight sentinel 2 1 = axialWeight := by
    change min (sentinel + diagWeight * 1)
      (min (dtwCost localCost diagWeight axialWeight sentinel 1 1 + axialWeight * 1)
        (sentinel + axialWeight * 1)) = axialWeight
    rw [h11]
    simp only [Nat.mul_one, Nat.zero_add]
    rw [Nat.min_eq_left (Nat.le_add_left _ _),
      Nat.min_eq_right (Nat.le_trans haw_le_100 (Nat.le_add_right _ _))]
  have h2dw_le_2aw : 2 * diagWeight ≤ 2 * axialWeight := mul_le_d
  have h2dw_le_3aw : 2 * diagWeight ≤ 3 * axialWeight :=
    Nat.le_trans h2dw_le_2aw (mul_le (by decide))
  have h22 : dtwCost localCost diagWeight axialWeight sentinel 2 2 = 2 * diagWeight := by
    change min (dtwCost localCost diagWeight axialWeight sentinel 1 1 + diagWeight * 2)
      (min (dtwCost localCost diagWeight axialWeight sentinel 1 2 + axialWeight * 2)
        (dtwCost localCost diagWeight axialWeight sentinel 2 1 + axialWeight * 2)) = 2 * diagWeight
    rw [h11, h12, h21, Nat.zero_add, Nat.mul_comm diagWeight 2, Nat.mul_comm axialWeight 2]
    have h3 : axialWeight + 2 * axialWeight = 3 * axialWeight := by
      conv => lhs; arg 1; rw [← Nat.one_mul axialWeight]
      rw [← Nat.add_mul]
    have h12' : 10 * axialWeight + 2 * axialWeight = 12 * axialWeight := by
      rw [← Nat.add_mul]
    rw [h3, h12', Nat.min_eq_right (mul_le (by decide)), Nat.min_eq_left h2dw_le_3aw]
  have h23 : dtwCost localCost diagWeight axialWeight sentinel 2 3 = 2 * diagWeight + 10 * axialWeight := by
    change min (dtwCost localCost diagWeight axialWeight sentinel 1 2 + diagWeight * 10)
      (min (dtwCost localCost diagWeight axialWeight sentinel 1 3 + axialWeight * 10)
        (dtwCost localCost diagWeight axialWeight sentinel 2 2 + axialWeight * 10)) =
      2 * diagWeight + 10 * axialWeight
    rw [h12, h13, h22, Nat.mul_comm diagWeight 10, Nat.mul_comm axialWeight 10]
    have hle1 : 2 * diagWeight + 10 * axialWeight ≤ 20 * axialWeight + 10 * axialWeight :=
      Nat.add_le_add_right (Nat.le_trans h2dw_le_2aw (mul_le (by decide))) _
    have hle2 : 2 * diagWeight + 10 * axialWeight ≤ 10 * axialWeight + 10 * diagWeight := by
      rw [Nat.add_comm (2 * diagWeight) (10 * axialWeight)]
      exact Nat.add_le_add_left (Nat.mul_le_mul_right diagWeight (by decide)) _
    rw [Nat.min_eq_right hle1, Nat.min_eq_right hle2]
  have h31 : dtwCost localCost diagWeight axialWeight sentinel 3 1 = 11 * axialWeight := by
    change min (sentinel + diagWeight * 10)
      (min (dtwCost localCost diagWeight axialWeight sentinel 2 1 + axialWeight * 10)
        (sentinel + axialWeight * 10)) = 11 * axialWeight
    rw [h21, Nat.mul_comm axialWeight 10]
    have h11' : axialWeight + 10 * axialWeight = 11 * axialWeight := by
      conv => lhs; arg 1; rw [← Nat.one_mul axialWeight]
      rw [← Nat.add_mul]
    rw [h11', Nat.min_eq_left (Nat.le_trans h11_le_100 (Nat.le_add_right _ _)),
      Nat.min_eq_right (Nat.le_trans h11_le_100 (Nat.le_add_right _ _))]
  have h8dw_le_9aw : 8 * diagWeight ≤ 9 * axialWeight :=
    Nat.le_trans (mul_le_d (c := 8)) (mul_le (by decide))
  have h32_le_23 : axialWeight + 10 * diagWeight ≤ 2 * diagWeight + 10 * axialWeight := by
    have h10d : 10 * diagWeight = 2 * diagWeight + 8 * diagWeight := by
      rw [← Nat.add_mul]
    have h10a : 10 * axialWeight = axialWeight + 9 * axialWeight := by
      conv => rhs; arg 1; rw [← Nat.one_mul axialWeight]
      rw [← Nat.add_mul]
    rw [h10d, h10a, Nat.add_comm (2 * diagWeight) (axialWeight + 9 * axialWeight),
      Nat.add_assoc, Nat.add_comm (9 * axialWeight) (2 * diagWeight), ← Nat.add_assoc,
      Nat.add_assoc axialWeight (2 * diagWeight) (8 * diagWeight)]
    exact Nat.add_le_add_left (Nat.add_le_add_left h8dw_le_9aw _) _
  have h32_le_31 : axialWeight + 10 * diagWeight ≤ 11 * axialWeight := by
    have h11' : axialWeight + 10 * axialWeight = 11 * axialWeight := by
      conv => lhs; arg 1; rw [← Nat.one_mul axialWeight]
      rw [← Nat.add_mul]
    rw [← h11']
    exact Nat.add_le_add_left (mul_le_d (c := 10)) _
  have h32 : dtwCost localCost diagWeight axialWeight sentinel 3 2 = axialWeight + 10 * diagWeight := by
    change min (dtwCost localCost diagWeight axialWeight sentinel 2 1 + diagWeight * 10)
      (min (dtwCost localCost diagWeight axialWeight sentinel 2 2 + axialWeight * 10)
        (dtwCost localCost diagWeight axialWeight sentinel 3 1 + axialWeight * 10)) =
      axialWeight + 10 * diagWeight
    rw [h21, h22, h31, Nat.mul_comm diagWeight 10, Nat.mul_comm axialWeight 10]
    have h23_le_31 : 2 * diagWeight + 10 * axialWeight ≤ 11 * axialWeight + 10 * axialWeight :=
      Nat.add_le_add_right (Nat.le_trans h2dw_le_2aw (mul_le (by decide))) _
    rw [Nat.min_eq_left h23_le_31, Nat.min_eq_left h32_le_23]
  have h2dw_lt_32 : 2 * diagWeight < axialWeight + 10 * diagWeight := by
    have h1 : 2 * diagWeight ≤ 10 * diagWeight := Nat.mul_le_mul_right diagWeight (by decide)
    have h2 : 10 * diagWeight < axialWeight + 10 * diagWeight := by
      simpa only [Nat.zero_add] using Nat.add_lt_add_right haw (10 * diagWeight)
    exact Nat.lt_of_le_of_lt h1 h2
  have h33 : dtwCost localCost diagWeight axialWeight sentinel 3 3 = 2 * diagWeight := by
    change min (dtwCost localCost diagWeight axialWeight sentinel 2 2 + diagWeight * 0)
      (min (dtwCost localCost diagWeight axialWeight sentinel 2 3 + axialWeight * 0)
        (dtwCost localCost diagWeight axialWeight sentinel 3 2 + axialWeight * 0)) = 2 * diagWeight
    rw [h22, h23, h32]
    simp only [Nat.mul_zero, Nat.add_zero]
    rw [Nat.min_eq_right h32_le_23, Nat.min_eq_left (Nat.le_of_lt h2dw_lt_32)]
  have hf0 : choose (dtwCost localCost diagWeight axialWeight sentinel 1 1)
      (dtwCost localCost diagWeight axialWeight sentinel 1 0)
      (dtwCost localCost diagWeight axialWeight sentinel 0 1) = .diagonal := by
    rw [h11]
    change choose 0 sentinel sentinel = .diagonal
    unfold choose
    rw [ite_eq_right (Nat.not_lt_zero _), ite_eq_right (Nat.not_lt_zero _)]
  have hf1 : choose (dtwCost localCost diagWeight axialWeight sentinel 2 2)
      (dtwCost localCost diagWeight axialWeight sentinel 2 1)
      (dtwCost localCost diagWeight axialWeight sentinel 1 2) = .reference := by
    rw [h22, h21, h12]
    have h1_le_10 : axialWeight ≤ 10 * axialWeight := by
      simpa only [Nat.one_mul] using mul_le (c := 1) (d := 10) (by decide)
    unfold choose
    rw [ite_eq_left hhalf]
    all_goals rw [ite_eq_right (Nat.not_lt.mpr h1_le_10)]
  have hf2 : choose (dtwCost localCost diagWeight axialWeight sentinel 3 2)
      (dtwCost localCost diagWeight axialWeight sentinel 3 1)
      (dtwCost localCost diagWeight axialWeight sentinel 2 2) = .estimate := by
    rw [h32, h31, h22]
    unfold choose
    rw [ite_eq_right (Nat.not_lt.mpr h32_le_31), ite_eq_left h2dw_lt_32]
  have hf3 : choose (dtwCost localCost diagWeight axialWeight sentinel 3 3)
      (dtwCost localCost diagWeight axialWeight sentinel 3 2)
      (dtwCost localCost diagWeight axialWeight sentinel 2 3) = .diagonal := by
    rw [h33, h32, h23]
    unfold choose
    rw [ite_eq_right (Nat.not_lt.mpr (Nat.le_of_lt h2dw_lt_32)),
      ite_eq_right (Nat.not_lt.mpr (Nat.le_add_right _ _))]
  have hb3 : choose (dtwCost localCost diagWeight axialWeight sentinel 2 2 + diagWeight * localCost 3 3)
      (dtwCost localCost diagWeight axialWeight sentinel 2 3 + axialWeight * localCost 3 3)
      (dtwCost localCost diagWeight axialWeight sentinel 3 2 + axialWeight * localCost 3 3) = .diagonal := by
    rw [h22, h23, h32]
    change choose (2 * diagWeight + diagWeight * 0)
      (2 * diagWeight + 10 * axialWeight + axialWeight * 0)
      (axialWeight + 10 * diagWeight + axialWeight * 0) = .diagonal
    simp only [Nat.mul_zero, Nat.add_zero]
    unfold choose
    rw [ite_eq_right (Nat.not_lt.mpr (Nat.le_add_right _ _)),
      ite_eq_right (Nat.not_lt.mpr (Nat.le_of_lt h2dw_lt_32))]
  have hb2 : choose (dtwCost localCost diagWeight axialWeight sentinel 1 1 + diagWeight * localCost 2 2)
      (dtwCost localCost diagWeight axialWeight sentinel 1 2 + axialWeight * localCost 2 2)
      (dtwCost localCost diagWeight axialWeight sentinel 2 1 + axialWeight * localCost 2 2) = .diagonal := by
    rw [h11, h12, h21]
    change choose (0 + diagWeight * 2) (10 * axialWeight + axialWeight * 2)
      (axialWeight + axialWeight * 2) = .diagonal
    rw [Nat.zero_add, Nat.mul_comm diagWeight 2, Nat.mul_comm axialWeight 2]
    have h3 : axialWeight + 2 * axialWeight = 3 * axialWeight := by
      conv => lhs; arg 1; rw [← Nat.one_mul axialWeight]
      rw [← Nat.add_mul]
    have h12' : 10 * axialWeight + 2 * axialWeight = 12 * axialWeight := by
      rw [← Nat.add_mul]
    rw [h3, h12']
    unfold choose
    rw [ite_eq_right (Nat.not_lt.mpr (Nat.le_trans h2dw_le_3aw (mul_le (by decide)))),
      ite_eq_right (Nat.not_lt.mpr h2dw_le_3aw)]
  have hb1 : choose (dtwCost localCost diagWeight axialWeight sentinel 0 0 + diagWeight * localCost 1 1)
      (dtwCost localCost diagWeight axialWeight sentinel 0 1 + axialWeight * localCost 1 1)
      (dtwCost localCost diagWeight axialWeight sentinel 1 0 + axialWeight * localCost 1 1) = .diagonal := by
    change choose (0 + diagWeight * 0) (sentinel + axialWeight * 0) (sentinel + axialWeight * 0) = .diagonal
    simp only [Nat.mul_zero, Nat.add_zero]
    unfold choose
    rw [ite_eq_right (Nat.not_lt_zero _), ite_eq_right (Nat.not_lt_zero _)]
  have hfwd : runWalk (dtwCost localCost diagWeight axialWeight sentinel) 3 3 6 0 0 =
      [(0, 0), (1, 1), (2, 1), (2, 2), (3, 3)] := by
    unfold runWalk
    rw [ite_eq_right (by decide : ¬ (0 = 3 ∨ 0 = 3)), hf0]
    dsimp only [advance]
    unfold runWalk
    rw [ite_eq_right (by decide : ¬ (1 = 3 ∨ 1 = 3)), hf1]
    dsimp only [advance]
    unfold runWalk
    rw [ite_eq_right (by decide : ¬ (2 = 3 ∨ 1 = 3)), hf2]
    dsimp only [advance]
    unfold runWalk
    rw [ite_eq_right (by decide : ¬ (2 = 3 ∨ 2 = 3)), hf3]
    dsimp only [advance]
    unfold runWalk
    rw [ite_eq_left (by decide : 3 = 3 ∨ 3 = 3)]
  have hbwd : runBacktrack localCost diagWeight axialWeight sentinel 3 3 =
      [(0, 0), (1, 1), (2, 2), (3, 3)] := by
    unfold runBacktrack runBacktrackRev
    rw [ite_eq_right (by decide : ¬ (3 = 0 ∨ 3 = 0))]
    dsimp only
    rw [hb3]
    dsimp only [retreat]
    unfold runBacktrackRev
    rw [ite_eq_right (by decide : ¬ (2 = 0 ∨ 2 = 0))]
    dsimp only
    rw [hb2]
    dsimp only [retreat]
    unfold runBacktrackRev
    rw [ite_eq_right (by decide : ¬ (1 = 0 ∨ 1 = 0))]
    dsimp only
    rw [hb1]
    dsimp only [retreat]
    unfold runBacktrackRev
    rw [ite_eq_left (by decide : 0 = 0 ∨ 0 = 0)]
    rfl
  have hcost_bwd : pathCost localCost diagWeight axialWeight
      [(0, 0), (1, 1), (2, 2), (3, 3)] = 2 * diagWeight := by
    change (if 1 = 0 + 1 ∧ 1 = 0 + 1 then diagWeight * 0 else axialWeight * 0) +
      ((if 2 = 1 + 1 ∧ 2 = 1 + 1 then diagWeight * 2 else axialWeight * 2) +
        ((if 3 = 2 + 1 ∧ 3 = 2 + 1 then diagWeight * 0 else axialWeight * 0) + 0)) = 2 * diagWeight
    simp only [Nat.mul_zero, Nat.zero_add, Nat.add_zero, ite_true, and_self]
    exact Nat.mul_comm diagWeight 2
  have hcost_fwd : pathCost localCost diagWeight axialWeight
      [(0, 0), (1, 1), (2, 1), (2, 2), (3, 3)] = 3 * axialWeight := by
    change (if 1 = 0 + 1 ∧ 1 = 0 + 1 then diagWeight * 0 else axialWeight * 0) +
      ((if 2 = 1 + 1 ∧ 1 = 1 + 1 then diagWeight * 1 else axialWeight * 1) +
        ((if 2 = 2 + 1 ∧ 2 = 1 + 1 then diagWeight * 2 else axialWeight * 2) +
          ((if 3 = 2 + 1 ∧ 3 = 2 + 1 then diagWeight * 0 else axialWeight * 0) + 0))) = 3 * axialWeight
    rw [ite_eq_left (by decide), ite_eq_right (by decide), ite_eq_right (by decide),
      ite_eq_left (by decide)]
    simp only [Nat.mul_zero, Nat.mul_one, Nat.zero_add, Nat.add_zero]
    rw [Nat.mul_comm axialWeight 2]
    conv => lhs; arg 1; rw [← Nat.one_mul axialWeight]
    rw [← Nat.add_mul]
  refine ⟨localCost, sentinel, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i j hi1 hi3 hj1 hj3
    match i, j with
    | 1, 1 => rw [h11]; exact h100pos
    | 1, 2 => rw [h12]; exact mul_lt (by decide)
    | 1, 3 => rw [h13]; exact mul_lt (by decide)
    | 2, 1 =>
      rw [h21]
      simpa only [Nat.one_mul] using mul_lt (c := 1) (d := 100) (by decide)
    | 2, 2 => rw [h22]; exact Nat.lt_of_le_of_lt h2dw_le_2aw (mul_lt (by decide))
    | 2, 3 =>
      rw [h23]
      have h12a : 2 * diagWeight + 10 * axialWeight ≤ 12 * axialWeight := by
        have hsum : 2 * axialWeight + 10 * axialWeight = 12 * axialWeight := by rw [← Nat.add_mul]
        rw [← hsum]
        exact Nat.add_le_add_right h2dw_le_2aw _
      exact Nat.lt_of_le_of_lt h12a (mul_lt (by decide))
    | 3, 1 => rw [h31]; exact mul_lt (by decide)
    | 3, 2 => rw [h32]; exact Nat.lt_of_le_of_lt h32_le_31 (mul_lt (by decide))
    | 3, 3 => rw [h33]; exact Nat.lt_of_le_of_lt h2dw_le_2aw (mul_lt (by decide))
    | 0, _ => exact absurd hi1 (by decide)
    | _, 0 => exact absurd hj1 (by decide)
    | _ + 4, _ => exact absurd (Nat.le_trans (Nat.le_add_left 4 _) hi3) (by decide)
    | _, _ + 4 => exact absurd (Nat.le_trans (Nat.le_add_left 4 _) hj3) (by decide)
  · rw [hfwd]; rfl
  · rw [hfwd]; rfl
  · rw [hbwd]; rfl
  · rw [hbwd]; rfl
  · rw [hbwd, hcost_bwd, h33]
  · rw [hbwd, hfwd, hcost_bwd, hcost_fwd]
    exact Nat.lt_of_le_of_lt h2dw_le_2aw (mul_lt (by decide))

theorem forward_walk_incomplete_and_suboptimal (diagWeight axialWeight : Nat)
    (hpos : 0 < diagWeight) (hle : diagWeight ≤ axialWeight)
    (hhalf : axialWeight < 2 * diagWeight) :
    (∃ (localCost : Grid) (sentinel : Nat),
      let dp := dtwCost localCost diagWeight axialWeight sentinel
      let fwd := runWalk dp 2 2 4 0 0
      let bwd := runBacktrack localCost diagWeight axialWeight sentinel 2 2
      (∀ i j, 1 ≤ i → i ≤ 2 → 1 ≤ j → j ≤ 2 → dp i j < sentinel) ∧
      fwd.head? = some (0, 0) ∧
      fwd.getLast? ≠ some (2, 2) ∧
      bwd.head? = some (0, 0) ∧
      bwd.getLast? = some (2, 2) ∧
      pathCost localCost diagWeight axialWeight bwd = dp 2 2) ∧
    (∃ (localCost : Grid) (sentinel : Nat),
      let dp := dtwCost localCost diagWeight axialWeight sentinel
      let fwd := runWalk dp 3 3 6 0 0
      let bwd := runBacktrack localCost diagWeight axialWeight sentinel 3 3
      (∀ i j, 1 ≤ i → i ≤ 3 → 1 ≤ j → j ≤ 3 → dp i j < sentinel) ∧
      fwd.head? = some (0, 0) ∧
      fwd.getLast? = some (3, 3) ∧
      bwd.head? = some (0, 0) ∧
      bwd.getLast? = some (3, 3) ∧
      pathCost localCost diagWeight axialWeight bwd = dp 3 3 ∧
      pathCost localCost diagWeight axialWeight bwd <
        pathCost localCost diagWeight axialWeight fwd) :=
  ⟨forward_walk_incomplete_endpoint diagWeight axialWeight hpos hle,
   forward_walk_strictly_suboptimal diagWeight axialWeight hpos hle hhalf⟩

-- JASA Express Letters 6(10), 105205 (Oct 2026) Claims 4–8 and the binary32
-- unit-interval boundary contract (turian/verifyzimtohrli#367, #366).

-- Claim 4: Gammatone bandwidth decay monotonicity and Glasberg–Moore ERB ordering.
def erbArg (fHz : Nat) : Nat := 437 * fHz + 100000
def erbScaled (fHz : Nat) : Nat := 247 * erbArg fHz

theorem gammatone_decay_strict_bounds_and_monotone (p q n m : Nat)
    (hp : 0 < p) (hpq : p < q) (hn : 0 < n) (hnm : n < m) :
    0 < p ^ n ∧ p ^ n < q ^ n ∧ p ^ m * q ^ n < p ^ n * q ^ m := by
  have pow_pos : ∀ k, 0 < p ^ k := by
    intro k
    induction k with
    | zero => exact Nat.zero_lt_one
    | succ k ih =>
      rw [Nat.pow_succ]
      exact Nat.mul_pos ih hp
  have pow_lt : ∀ k, 0 < k → p ^ k < q ^ k := by
    intro k hk
    induction k with
    | zero => omega
    | succ k ih =>
      cases k with
      | zero => simpa only [Nat.zero_add, Nat.pow_one] using hpq
      | succ k' =>
        have hk' : p ^ (k' + 1) < q ^ (k' + 1) := ih (Nat.succ_pos k')
        rw [Nat.pow_succ, Nat.pow_succ]
        have h1 : p ^ (k' + 1) * p < q ^ (k' + 1) * p :=
          Nat.mul_lt_mul_of_pos_right hk' hp
        have h2 : q ^ (k' + 1) * p < q ^ (k' + 1) * q :=
          Nat.mul_lt_mul_of_pos_left hpq (Nat.lt_trans (pow_pos (k' + 1)) hk')
        exact Nat.lt_trans h1 h2
  have hpn_pos : 0 < p ^ n := pow_pos n
  have hpn_lt : p ^ n < q ^ n := pow_lt n hn
  have hqn_pos : 0 < q ^ n := Nat.lt_trans hpn_pos hpn_lt
  have hsplit : m = n + (m - n) := by omega
  have hd : 0 < m - n := by omega
  refine ⟨hpn_pos, hpn_lt, ?_⟩
  rw [hsplit, Nat.pow_add, Nat.pow_add]
  have hlhs : p ^ n * p ^ (m - n) * q ^ n = (p ^ n * q ^ n) * p ^ (m - n) := by
    rw [Nat.mul_assoc, Nat.mul_comm (p ^ (m - n)) (q ^ n), ← Nat.mul_assoc]
  have hrhs : p ^ n * (q ^ n * q ^ (m - n)) = (p ^ n * q ^ n) * q ^ (m - n) := by
    rw [Nat.mul_assoc]
  rw [hlhs, hrhs]
  exact Nat.mul_lt_mul_of_pos_left (pow_lt (m - n) hd) (Nat.mul_pos hpn_pos hqn_pos)

theorem glasberg_moore_erb_strict_order (f1 f2 : Nat) (h : f1 < f2) :
    0 < erbArg f1 ∧ erbArg f1 < erbArg f2 ∧
    0 < erbScaled f1 ∧ erbScaled f1 < erbScaled f2 := by
  unfold erbScaled erbArg
  omega

-- Claim 5: 82% linear gap contraction preserves peak order with exact 0.18 gap,
-- while overcorrected log-power scaling (cora + corb > scale, as in pinned bca3c9cd)
-- strictly reverses unequal positive peaks.
def linearContractA (a b wA : Int) : Int := 100 * a + wA * (b - a)
def linearContractB (a b wB : Int) : Int := 100 * b - wB * (b - a)
def logScaleA (u v scale corB : Int) : Int := scale * u + corB * (v - u)
def logScaleB (u v scale corA : Int) : Int := scale * v - corA * (v - u)

theorem level_norm_contraction_vs_reversal (a b wA wB u v scale corA corB : Int)
    (hw : wA + wB = 82) (hab : a < b)
    (huv : u < v) (hover : scale < corA + corB) :
    linearContractB a b wB - linearContractA a b wA = 18 * (b - a) ∧
    linearContractA a b wA < linearContractB a b wB ∧
    logScaleB u v scale corA - logScaleA u v scale corB = (scale - (corA + corB)) * (v - u) ∧
    logScaleB u v scale corA < logScaleA u v scale corB := by
  have hlin : linearContractB a b wB - linearContractA a b wA = (100 - (wA + wB)) * (b - a) := by
    unfold linearContractA linearContractB
    simp only [Int.sub_mul, Int.add_mul, Int.mul_sub]
    omega
  rw [hw] at hlin
  have hlin18 : linearContractB a b wB - linearContractA a b wA = 18 * (b - a) := by
    simpa only [show (100 : Int) - 82 = 18 by decide] using hlin
  have hlog : logScaleB u v scale corA - logScaleA u v scale corB =
      (scale - (corA + corB)) * (v - u) := by
    unfold logScaleA logScaleB
    simp only [Int.sub_mul, Int.add_mul, Int.mul_sub]
    omega
  have hpos : (0 : Int) < ((corA + corB) - scale) * (v - u) :=
    Int.mul_pos (by omega) (by omega)
  have hneg : ((corA + corB) - scale) * (v - u) = -((scale - (corA + corB)) * (v - u)) := by
    simp only [Int.sub_mul, Int.add_mul, Int.mul_sub]
    omega
  refine ⟨hlin18, by omega, hlog, by omega⟩

-- Claim 6: Exact rational-power subadditivity `(u^den + v^den)^num < (u^num + v^num)^den`
-- (i.e., `(x + y)^(num/den) < x^(num/den) + y^(num/den)` at `x = u^den, y = v^den`),
-- concrete JASA `p = 323/1000` instantiation, L_p quasinorm triangle violation,
-- `p` vs `2p` distinctness, and four-way norm separation on `delta = [2, 2]`.
theorem dtw_lp_quasinorm_and_exponent_separation (u v r num den : Nat)
    (hu : 0 < u) (hv : 0 < v)
    (hr : 2 ≤ r) (hnum : 0 < num) (h2p : 2 * num < den) :
    (u ^ den + v ^ den) ^ num < (u ^ num + v ^ num) ^ den ∧
    (1 ^ 1000 + 1 ^ 1000) ^ 323 < (1 ^ 323 + 1 ^ 323) ^ 1000 ∧
    2 ^ num < 2 ^ den ∧
    r ^ num < r ^ (2 * num) ∧
    2 ^ (3 * num) < 2 ^ (6 * num) ∧
    2 ^ (6 * num) < 2 ^ (2 * (den + num)) ∧
    2 ^ ((den + num) * num) < 2 ^ ((num + den) * den) := by
  have pow_le : ∀ (x y k : Nat), x ≤ y → x ^ k ≤ y ^ k := by
    intro x y k hxy
    induction k with
    | zero => simp only [Nat.pow_zero]; exact Nat.le_refl 1
    | succ k ih =>
      rw [Nat.pow_succ, Nat.pow_succ]
      exact Nat.mul_le_mul ih hxy
  have pow_lt_base : ∀ (x y k : Nat), 0 < x → x < y → 0 < k → x ^ k < y ^ k := by
    intro x y k hx hxy hk
    induction k with
    | zero => omega
    | succ k ih =>
      cases k with
      | zero => simpa only [Nat.zero_add, Nat.pow_one] using hxy
      | succ k' =>
        have ih' := ih (Nat.succ_pos k')
        rw [Nat.pow_succ, Nat.pow_succ]
        have step1 := Nat.mul_lt_mul_of_pos_right ih' hx
        have step2 := Nat.mul_lt_mul_of_pos_left hxy (Nat.lt_trans (Nat.pow_pos hx) ih')
        exact Nat.lt_trans step1 step2
  have pow_lt_exp : ∀ (base a b : Nat), 2 ≤ base → a < b → base ^ a < base ^ b := by
    intro base a b hbase hab
    have hsplit : b = a + (b - a) := by omega
    have hbase_pos : 0 < base := by omega
    have hgt1 : 1 < base ^ (b - a) := by
      cases hdiff : b - a with
      | zero => omega
      | succ k =>
        rw [Nat.pow_succ]
        have hk_pos : 0 < base ^ k := Nat.pow_pos hbase_pos
        have hmul : 1 * base ≤ base ^ k * base := Nat.mul_le_mul_right base hk_pos
        omega
    rw [hsplit, Nat.pow_add]
    have hlt := Nat.mul_lt_mul_of_pos_left hgt1 (Nat.pow_pos (n := a) hbase_pos)
    simpa only [Nat.mul_one] using hlt
  have ordered_subadd : ∀ (x y : Nat), 0 < x → 0 < y → x ≤ y →
      (x ^ den + y ^ den) ^ num < (x ^ num + y ^ num) ^ den := by
    intro x y hx hy hxy
    have hsplit : den = num + (den - num) := by omega
    have hdiff_pos : 0 < den - num := by omega
    have hsum_le : x ^ den + y ^ den ≤ (x ^ num + y ^ num) * y ^ (den - num) := by
      have hx_eq : x ^ den = x ^ num * x ^ (den - num) := by
        conv => lhs; rw [hsplit, Nat.pow_add]
      have hy_eq : y ^ den = y ^ num * y ^ (den - num) := by
        conv => lhs; rw [hsplit, Nat.pow_add]
      rw [hx_eq, hy_eq, Nat.add_mul]
      exact Nat.add_le_add_right
        (Nat.mul_le_mul_left (x ^ num) (pow_le x y (den - num) hxy)) _
    have h1 : (x ^ den + y ^ den) ^ num ≤
        (x ^ num + y ^ num) ^ num * (y ^ num) ^ (den - num) := by
      have hp := pow_le _ _ num hsum_le
      rw [Nat.mul_pow, ← Nat.pow_mul, Nat.mul_comm (den - num) num, Nat.pow_mul] at hp
      exact hp
    have hxn_pos : 0 < x ^ num := Nat.pow_pos hx
    have hyn_pos : 0 < y ^ num := Nat.pow_pos hy
    have h2 : (x ^ num + y ^ num) ^ num * (y ^ num) ^ (den - num) <
        (x ^ num + y ^ num) ^ den := by
      have hstrict := pow_lt_base (y ^ num) (x ^ num + y ^ num) (den - num)
        hyn_pos (by omega) hdiff_pos
      have hmul := Nat.mul_lt_mul_of_pos_left hstrict
        (Nat.pow_pos (n := num) (by omega : 0 < x ^ num + y ^ num))
      rw [← Nat.pow_add, ← hsplit] at hmul
      exact hmul
    exact Nat.lt_of_le_of_lt h1 h2
  have hsub : (u ^ den + v ^ den) ^ num < (u ^ num + v ^ num) ^ den := by
    cases Nat.le_total u v with
    | inl huv => exact ordered_subadd u v hu hv huv
    | inr hvu =>
      rw [Nat.add_comm (u ^ den) (v ^ den), Nat.add_comm (u ^ num) (v ^ num)]
      exact ordered_subadd v u hv hu hvu
  have hjasa : (1 ^ 1000 + 1 ^ 1000) ^ 323 < (1 ^ 323 + 1 ^ 323) ^ 1000 := by
    rw [Nat.one_pow 1000, Nat.one_pow 323, show (1 : Nat) + 1 = 2 by rfl]
    exact pow_lt_exp 2 323 1000 (by decide) (by decide)
  have hquasi_exp : (den + num) * num < (num + den) * den := by
    rw [Nat.add_comm den num]
    exact Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  exact ⟨hsub, hjasa,
    pow_lt_exp 2 num den (by decide) (by omega),
    pow_lt_exp r num (2 * num) hr (by omega),
    pow_lt_exp 2 (3 * num) (6 * num) (by decide) (by omega),
    pow_lt_exp 2 (6 * num) (2 * (den + num)) (by decide) (by omega),
    pow_lt_exp 2 ((den + num) * num) ((num + den) * den) (by decide) hquasi_exp⟩

-- Claim 7: Exact monotone path counting against `pathCost` on a uniform positive grid.
-- Proves both the corner-to-corner `(2*w - mu)*c` excess and the tight first-edge
-- stopping `(w - mu)*c` excess over the diagonal path `diagPath n`.
inductive MonotonePath : Nat → Nat → Nat → Nat → Nat → Nat → Nat → List (Nat × Nat) → Prop where
  | nil (i j : Nat) : MonotonePath i j i j 0 0 0 [(i, j)]
  | diag {i j x y kd kr ke : Nat} {rest : List (Nat × Nat)}
      (h : MonotonePath (i + 1) (j + 1) x y kd kr ke rest) :
      MonotonePath i j x y (kd + 1) kr ke ((i, j) :: rest)
  | ref {i j x y kd kr ke : Nat} {rest : List (Nat × Nat)}
      (h : MonotonePath (i + 1) j x y kd kr ke rest) :
      MonotonePath i j x y kd (kr + 1) ke ((i, j) :: rest)
  | est {i j x y kd kr ke : Nat} {rest : List (Nat × Nat)}
      (h : MonotonePath i (j + 1) x y kd kr ke rest) :
      MonotonePath i j x y kd kr (ke + 1) ((i, j) :: rest)

def diagPathFrom : Nat → Nat → List (Nat × Nat)
  | start, 0 => [(start, start)]
  | start, k + 1 => (start, start) :: diagPathFrom (start + 1) k

def diagPath (n : Nat) : List (Nat × Nat) := diagPathFrom 0 n

theorem dtw_diagonal_discount_unique_minimizer
    (n x y kd kr ke mu w c : Nat) (ps : List (Nat × Nat))
    (hmu : 0 < mu) (hmuw : mu < w) (hc : 0 < c) (hk : kd < n)
    (hpath : MonotonePath 0 0 x y kd kr ke ps) :
    pathCost (fun _ _ => c) mu w (diagPath n) = n * mu * c ∧
    0 < pathCost (fun _ _ => c) mu w (diagPath n) ∧
    (x = n ∧ y = n →
      kr + ke = 2 * (n - kd) ∧
      pathCost (fun _ _ => c) mu w ps =
        pathCost (fun _ _ => c) mu w (diagPath n) + (n - kd) * (2 * w - mu) * c ∧
      pathCost (fun _ _ => c) mu w (diagPath n) + (2 * w - mu) * c ≤
        pathCost (fun _ _ => c) mu w ps ∧
      pathCost (fun _ _ => c) mu w (diagPath n) < pathCost (fun _ _ => c) mu w ps) ∧
    (x = n ∨ y = n →
      n - kd ≤ kr + ke ∧
      pathCost (fun _ _ => c) mu w (diagPath n) + (w - mu) * c ≤
        pathCost (fun _ _ => c) mu w ps ∧
      pathCost (fun _ _ => c) mu w (diagPath n) < pathCost (fun _ _ => c) mu w ps) := by
  have head_of_path : ∀ {i j u v a b d qs}, MonotonePath i j u v a b d qs →
      ∃ tail, qs = (i, j) :: tail := by
    intro i j u v a b d qs hp
    cases hp with
    | nil => exact ⟨[], rfl⟩
    | diag _ => exact ⟨_, rfl⟩
    | ref _ => exact ⟨_, rfl⟩
    | est _ => exact ⟨_, rfl⟩
  have count_and_cost :
      ∀ {i j u v a b d qs}, MonotonePath i j u v a b d qs →
        u = i + a + b ∧ v = j + a + d ∧
        pathCost (fun _ _ => c) mu w qs = (a * mu + (b + d) * w) * c := by
    intro i j u v a b d qs hp
    induction hp with
    | nil i j =>
      exact ⟨by omega, by omega, by simp only [pathCost, Nat.zero_mul, Nat.add_zero]⟩
    | @diag i j u v a b d rest h ih =>
      obtain ⟨hu, hv, hcost⟩ := ih
      obtain ⟨tail, rfl⟩ := head_of_path h
      have hstep : stepCost (fun _ _ => c) mu w (i, j) (i + 1, j + 1) = mu * c := by
        simp [stepCost]
      refine ⟨by omega, by omega, ?_⟩
      change stepCost (fun _ _ => c) mu w (i, j) (i + 1, j + 1) +
          pathCost (fun _ _ => c) mu w ((i + 1, j + 1) :: tail) = _
      rw [hstep, hcost]
      simp only [Nat.add_mul, Nat.one_mul]
      omega
    | @ref i j u v a b d rest h ih =>
      obtain ⟨hu, hv, hcost⟩ := ih
      obtain ⟨tail, rfl⟩ := head_of_path h
      have hstep : stepCost (fun _ _ => c) mu w (i, j) (i + 1, j) = w * c := by
        simp [stepCost]
      refine ⟨by omega, by omega, ?_⟩
      change stepCost (fun _ _ => c) mu w (i, j) (i + 1, j) +
          pathCost (fun _ _ => c) mu w ((i + 1, j) :: tail) = _
      rw [hstep, hcost]
      simp only [Nat.add_mul, Nat.one_mul]
      omega
    | @est i j u v a b d rest h ih =>
      obtain ⟨hu, hv, hcost⟩ := ih
      obtain ⟨tail, rfl⟩ := head_of_path h
      have hstep : stepCost (fun _ _ => c) mu w (i, j) (i, j + 1) = w * c := by
        simp [stepCost]
      refine ⟨by omega, by omega, ?_⟩
      change stepCost (fun _ _ => c) mu w (i, j) (i, j + 1) +
          pathCost (fun _ _ => c) mu w ((i, j + 1) :: tail) = _
      rw [hstep, hcost]
      simp only [Nat.add_mul, Nat.one_mul]
      omega
  have diag_valid : ∀ (start k : Nat),
      MonotonePath start start (start + k) (start + k) k 0 0 (diagPathFrom start k) := by
    intro start k
    induction k generalizing start with
    | zero => exact MonotonePath.nil start start
    | succ k ih =>
      have h := ih (start + 1)
      have hadd : start + 1 + k = start + (k + 1) := by omega
      rw [hadd] at h
      exact MonotonePath.diag h
  have hdiag : pathCost (fun _ _ => c) mu w (diagPath n) = n * mu * c := by
    have ⟨_, _, hc_diag⟩ := count_and_cost (diag_valid 0 n)
    simpa only [diagPath, Nat.add_zero, Nat.zero_mul] using hc_diag
  have hdiag_pos : 0 < pathCost (fun _ _ => c) mu w (diagPath n) := by
    rw [hdiag]
    exact Nat.mul_pos (Nat.mul_pos (by omega) hmu) hc
  obtain ⟨hx, hy, hcost⟩ := count_and_cost hpath
  refine ⟨hdiag, hdiag_pos, ?_, ?_⟩
  · rintro ⟨hxn, hyn⟩
    have hax : kr + ke = 2 * (n - kd) := by omega
    have hsplit : n = kd + (n - kd) := by omega
    have h2w : 2 * w = mu + (2 * w - mu) := by omega
    have hcomm : 2 * (n - kd) * w = (n - kd) * (2 * w) := by
      rw [Nat.mul_comm 2 (n - kd), Nat.mul_assoc]
    have hcoeff : kd * mu + 2 * (n - kd) * w = n * mu + (n - kd) * (2 * w - mu) := by
      conv => rhs; arg 1; rw [hsplit, Nat.add_mul]
      conv => lhs; rw [hcomm, h2w, Nat.mul_add, ← Nat.add_assoc]
    have heq : pathCost (fun _ _ => c) mu w ps =
        pathCost (fun _ _ => c) mu w (diagPath n) + (n - kd) * (2 * w - mu) * c := by
      rw [hdiag, hcost, hax, hcoeff, Nat.add_mul]
    have hgap_le : (2 * w - mu) * c ≤ (n - kd) * (2 * w - mu) * c := by
      have h1 := Nat.mul_le_mul_right (2 * w - mu) (by omega : 1 ≤ n - kd)
      simpa only [Nat.one_mul] using Nat.mul_le_mul_right c h1
    have hgap_pos : 0 < (2 * w - mu) * c := Nat.mul_pos (by omega) hc
    exact ⟨hax, heq, by omega, by omega⟩
  · intro hedge
    have hax : n - kd ≤ kr + ke := by omega
    have hsplit : n = kd + (n - kd) := by omega
    have hw_split : w = mu + (w - mu) := by omega
    have hcoeff : kd * mu + (n - kd) * w = n * mu + (n - kd) * (w - mu) := by
      conv => rhs; arg 1; rw [hsplit, Nat.add_mul]
      conv => lhs; rw [hw_split, Nat.mul_add, ← Nat.add_assoc]
    have hle1 : (kd * mu + (n - kd) * w) * c ≤ pathCost (fun _ _ => c) mu w ps := by
      rw [hcost]
      exact Nat.mul_le_mul_right c (Nat.add_le_add_left (Nat.mul_le_mul_right w hax) _)
    rw [hcoeff, Nat.add_mul, ← hdiag] at hle1
    have hgap_le : (w - mu) * c ≤ (n - kd) * (w - mu) * c := by
      have h1 := Nat.mul_le_mul_right (w - mu) (by omega : 1 ≤ n - kd)
      simpa only [Nat.one_mul] using Nat.mul_le_mul_right c h1
    have hgap_pos : 0 < (w - mu) * c := Nat.mul_pos (by omega) hc
    exact ⟨hax, by omega, by omega⟩

-- Uniqueness companion to Claim 7: any monotone path from (0, 0) to (n, n)
-- with n diagonal moves has zero axial moves and equals `diagPath n`.
theorem monotone_path_full_diagonal_unique
    (n kr ke : Nat) (ps : List (Nat × Nat))
    (hpath : MonotonePath 0 0 n n n kr ke ps) :
    kr = 0 ∧ ke = 0 ∧ ps = diagPath n := by
  have endpoints : ∀ {i j u v a b d qs}, MonotonePath i j u v a b d qs →
      u = i + a + b ∧ v = j + a + d := by
    intro i j u v a b d qs hp
    induction hp with
    | nil _ _ => exact ⟨by omega, by omega⟩
    | diag _ ih =>
      obtain ⟨hu, hv⟩ := ih
      exact ⟨by omega, by omega⟩
    | ref _ ih =>
      obtain ⟨hu, hv⟩ := ih
      exact ⟨by omega, by omega⟩
    | est _ ih =>
      obtain ⟨hu, hv⟩ := ih
      exact ⟨by omega, by omega⟩
  have zero_axial : ∀ {i j u v a b d qs}, MonotonePath i j u v a b d qs →
      i = j → b = 0 → d = 0 → qs = diagPathFrom i a := by
    intro i j u v a b d qs hp
    induction hp with
    | nil _ _ =>
      intro hij _ _
      cases hij
      rfl
    | diag _ ih =>
      intro hij hb hd
      have htail := ih (by omega) hb hd
      cases hij
      cases htail
      rfl
    | ref _ _ =>
      intro _ hb _
      omega
    | est _ _ =>
      intro _ _ hd
      omega
  obtain ⟨hx, hy⟩ := endpoints hpath
  have hkr : kr = 0 := by omega
  have hke : ke = 0 := by omega
  exact ⟨hkr, hke, zero_axial hpath rfl hkr hke⟩

-- Claim 8: Modified NSIM structural clamp positivity, flatness below C_8,
-- strict monotonicity above C_8, and left/right slope kink at C_8.
def clampedStruct (s c8 : Int) : Int := if s ≤ c8 then c8 else s

theorem nsim_structural_clamp_kink (s s1 s2 c8 h : Int)
    (hc8 : 0 < c8) (hs1 : s1 ≤ c8) (hs2 : s2 ≤ c8) (hh : 0 < h) :
    0 < clampedStruct s c8 ∧
    clampedStruct s1 c8 = clampedStruct s2 c8 ∧
    clampedStruct c8 c8 < clampedStruct (c8 + h) c8 ∧
    clampedStruct c8 c8 - clampedStruct (c8 - h) c8 = 0 ∧
    clampedStruct (c8 + h) c8 - clampedStruct c8 c8 = h ∧
    clampedStruct c8 c8 - clampedStruct (c8 - h) c8 ≠
      clampedStruct (c8 + h) c8 - clampedStruct c8 c8 := by
  have hpos : 0 < clampedStruct s c8 := by unfold clampedStruct; split <;> omega
  have h1 : clampedStruct s1 c8 = c8 := by unfold clampedStruct; split <;> omega
  have h2 : clampedStruct s2 c8 = c8 := by unfold clampedStruct; split <;> omega
  have hc : clampedStruct c8 c8 = c8 := by unfold clampedStruct; split <;> omega
  have hminus : clampedStruct (c8 - h) c8 = c8 := by unfold clampedStruct; split <;> omega
  have hplus : clampedStruct (c8 + h) c8 = c8 + h := by unfold clampedStruct; split <;> omega
  refine ⟨hpos, by rw [h1, h2], by rw [hc, hplus]; omega,
    by rw [hc, hminus]; omega, by rw [hc, hplus]; omega,
    by rw [hc, hminus, hplus]; omega⟩

-- Issue #366: Exact IEEE-754 binary32 unit-interval [-1, 1] bit-pattern contract.
def f32SignBit : Nat := 2147483648
def f32OneBits : Nat := 1065353216
def f32InfBits : Nat := 2139095040

def inUnitIntervalF32Bits (bits : Nat) : Prop :=
  bits < 2 * f32SignBit ∧ bits % f32SignBit ≤ f32OneBits

theorem unit_interval_f32_boundary_contract (bits : Nat) (hbound : bits < 2 * f32SignBit) :
    (inUnitIntervalF32Bits 0 ∧
     inUnitIntervalF32Bits f32SignBit ∧
     inUnitIntervalF32Bits 1 ∧
     inUnitIntervalF32Bits (f32SignBit + 1) ∧
     inUnitIntervalF32Bits (f32OneBits - 1) ∧
     inUnitIntervalF32Bits (f32SignBit + f32OneBits - 1) ∧
     inUnitIntervalF32Bits f32OneBits ∧
     inUnitIntervalF32Bits (f32SignBit + f32OneBits)) ∧
    (¬ inUnitIntervalF32Bits (f32OneBits + 1) ∧
     ¬ inUnitIntervalF32Bits (f32SignBit + f32OneBits + 1) ∧
     ¬ inUnitIntervalF32Bits f32InfBits ∧
     ¬ inUnitIntervalF32Bits (f32SignBit + f32InfBits) ∧
     ¬ inUnitIntervalF32Bits (f32InfBits + 4194304) ∧
     ¬ inUnitIntervalF32Bits (f32InfBits + 1)) ∧
    (bits % f32SignBit ≤ f32OneBits ↔ inUnitIntervalF32Bits bits) ∧
    (f32InfBits ≤ bits % f32SignBit → ¬ inUnitIntervalF32Bits bits) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold inUnitIntervalF32Bits f32SignBit f32OneBits
    decide
  · unfold inUnitIntervalF32Bits f32SignBit f32OneBits f32InfBits
    decide
  · constructor
    · intro hle
      exact ⟨hbound, hle⟩
    · intro hunit
      exact hunit.2
  · intro hinf hunit
    rcases hunit with ⟨_, hle⟩
    unfold f32SignBit f32InfBits at hinf
    unfold f32SignBit f32OneBits at hle
    omega

theorem jasa_and_unit_interval_claims (p q n m f1 f2 u v r num den gridN x y kDiag kRef kEst mu w c bits : Nat)
    (ps : List (Nat × Nat))
    (a b wA wB lu lv scale corA corB s s1 s2 c8 h : Int)
    (hp : 0 < p) (hpq : p < q) (hn : 0 < n) (hnm : n < m)
    (hf : f1 < f2)
    (hw : wA + wB = 82) (hab : a < b) (huv : lu < lv) (hover : scale < corA + corB)
    (hu : 0 < u) (hv : 0 < v) (hr : 2 ≤ r) (hnum : 0 < num) (h2p : 2 * num < den)
    (hmu : 0 < mu) (hmuw : mu < w) (hc : 0 < c) (hk : kDiag < gridN)
    (hpath : MonotonePath 0 0 x y kDiag kRef kEst ps)
    (hc8 : 0 < c8) (hs1 : s1 ≤ c8) (hs2 : s2 ≤ c8) (hh : 0 < h)
    (hbound : bits < 2 * f32SignBit) :
    (0 < p ^ n ∧ p ^ n < q ^ n ∧ p ^ m * q ^ n < p ^ n * q ^ m) ∧
    (0 < erbArg f1 ∧ erbArg f1 < erbArg f2 ∧ 0 < erbScaled f1 ∧ erbScaled f1 < erbScaled f2) ∧
    (linearContractB a b wB - linearContractA a b wA = 18 * (b - a) ∧
     linearContractA a b wA < linearContractB a b wB ∧
     logScaleB lu lv scale corA - logScaleA lu lv scale corB = (scale - (corA + corB)) * (lv - lu) ∧
     logScaleB lu lv scale corA < logScaleA lu lv scale corB) ∧
    ((u ^ den + v ^ den) ^ num < (u ^ num + v ^ num) ^ den ∧
     (1 ^ 1000 + 1 ^ 1000) ^ 323 < (1 ^ 323 + 1 ^ 323) ^ 1000 ∧
     2 ^ num < 2 ^ den ∧ r ^ num < r ^ (2 * num) ∧
     2 ^ (3 * num) < 2 ^ (6 * num) ∧
     2 ^ (6 * num) < 2 ^ (2 * (den + num)) ∧
     2 ^ ((den + num) * num) < 2 ^ ((num + den) * den)) ∧
    (pathCost (fun _ _ => c) mu w (diagPath gridN) = gridN * mu * c ∧
     0 < pathCost (fun _ _ => c) mu w (diagPath gridN) ∧
     (x = gridN ∧ y = gridN →
       kRef + kEst = 2 * (gridN - kDiag) ∧
       pathCost (fun _ _ => c) mu w ps =
         pathCost (fun _ _ => c) mu w (diagPath gridN) + (gridN - kDiag) * (2 * w - mu) * c ∧
       pathCost (fun _ _ => c) mu w (diagPath gridN) + (2 * w - mu) * c ≤
         pathCost (fun _ _ => c) mu w ps ∧
       pathCost (fun _ _ => c) mu w (diagPath gridN) < pathCost (fun _ _ => c) mu w ps) ∧
     (x = gridN ∨ y = gridN →
       gridN - kDiag ≤ kRef + kEst ∧
       pathCost (fun _ _ => c) mu w (diagPath gridN) + (w - mu) * c ≤
         pathCost (fun _ _ => c) mu w ps ∧
       pathCost (fun _ _ => c) mu w (diagPath gridN) < pathCost (fun _ _ => c) mu w ps)) ∧
    (∀ (diagN kRef0 kEst0 : Nat) (qs : List (Nat × Nat)),
      MonotonePath 0 0 diagN diagN diagN kRef0 kEst0 qs →
      kRef0 = 0 ∧ kEst0 = 0 ∧ qs = diagPath diagN) ∧
    (0 < clampedStruct s c8 ∧
     clampedStruct s1 c8 = clampedStruct s2 c8 ∧
     clampedStruct c8 c8 < clampedStruct (c8 + h) c8 ∧
     clampedStruct c8 c8 - clampedStruct (c8 - h) c8 = 0 ∧
     clampedStruct (c8 + h) c8 - clampedStruct c8 c8 = h ∧
     clampedStruct c8 c8 - clampedStruct (c8 - h) c8 ≠
       clampedStruct (c8 + h) c8 - clampedStruct c8 c8) ∧
    ((inUnitIntervalF32Bits 0 ∧
      inUnitIntervalF32Bits f32SignBit ∧
      inUnitIntervalF32Bits 1 ∧
      inUnitIntervalF32Bits (f32SignBit + 1) ∧
      inUnitIntervalF32Bits (f32OneBits - 1) ∧
      inUnitIntervalF32Bits (f32SignBit + f32OneBits - 1) ∧
      inUnitIntervalF32Bits f32OneBits ∧
      inUnitIntervalF32Bits (f32SignBit + f32OneBits)) ∧
     (¬ inUnitIntervalF32Bits (f32OneBits + 1) ∧
      ¬ inUnitIntervalF32Bits (f32SignBit + f32OneBits + 1) ∧
      ¬ inUnitIntervalF32Bits f32InfBits ∧
      ¬ inUnitIntervalF32Bits (f32SignBit + f32InfBits) ∧
      ¬ inUnitIntervalF32Bits (f32InfBits + 4194304) ∧
      ¬ inUnitIntervalF32Bits (f32InfBits + 1)) ∧
     (bits % f32SignBit ≤ f32OneBits ↔ inUnitIntervalF32Bits bits) ∧
     (f32InfBits ≤ bits % f32SignBit → ¬ inUnitIntervalF32Bits bits)) :=
  ⟨gammatone_decay_strict_bounds_and_monotone p q n m hp hpq hn hnm,
   glasberg_moore_erb_strict_order f1 f2 hf,
   level_norm_contraction_vs_reversal a b wA wB lu lv scale corA corB hw hab huv hover,
   dtw_lp_quasinorm_and_exponent_separation u v r num den hu hv hr hnum h2p,
   dtw_diagonal_discount_unique_minimizer gridN x y kDiag kRef kEst mu w c ps hmu hmuw hc hk hpath,
   monotone_path_full_diagonal_unique,
   nsim_structural_clamp_kink s s1 s2 c8 h hc8 hs1 hs2 hh,
   unit_interval_f32_boundary_contract bits hbound⟩

-- Metric-state checked int64 count addition and zero-count consistency contract
-- (turian/verifyzimtohrli#423, paired with turian/torchzimtohrli#359).
def int64Max : Nat := 9223372036854775807

-- For validated nonnegative counts we can check the mathematical total
-- before converting to int64. Binary64 score sums are a separate check.
theorem metric_rank_prefix_bound (counts : List Nat) :
    (∀ front back : List Nat, counts = front ++ back → front.sum ≤ int64Max) ↔
      counts.sum ≤ int64Max := by
  constructor
  · intro prefixes
    exact prefixes counts [] (by simp)
  · intro bound front back split
    rw [split, List.sum_append] at bound
    omega

def stateConsistent (sumScaled total : Nat) : Prop :=
  total = 0 → sumScaled = 0

-- Each input bound is needed in one subtraction equivalence because
-- natural subtraction saturates. For example, cur = 0, inc = int64Max + 1
-- satisfies cur ≤ int64Max - inc while their sum overflows.
theorem checked_int64_add_precondition (cur inc : Nat)
    (hcur : cur ≤ int64Max) (hinc : inc ≤ int64Max) :
    (cur + inc ≤ int64Max ↔ cur ≤ int64Max - inc) ∧
    (cur + inc ≤ int64Max ↔ inc ≤ int64Max - cur) ∧
    (int64Max - inc < cur → int64Max < cur + inc) ∧
    (cur = int64Max → 0 < inc → int64Max < cur + inc) ∧
    (cur = inc → int64Max / 2 < cur → int64Max < cur + inc) ∧
    2 ^ 62 ≤ int64Max ∧ 2 ^ 63 = int64Max + 1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, by decide, rfl⟩
  · constructor <;> intro h <;> omega
  · constructor <;> intro h <;> omega
  · intro h
    omega
  · intro hEq hPos
    omega
  · intro hEq hHalf
    omega

theorem metric_state_consistency_preserved (s1 t1 s2 t2 : Nat)
    (h1 : stateConsistent s1 t1) (h2 : stateConsistent s2 t2) :
    stateConsistent 0 0 ∧
    (0 < s1 → ¬ stateConsistent s1 0) ∧
    ((t1 = 0 ∧ s1 = 0) ∨ 0 < t1) ∧
    stateConsistent (s1 + s2) (t1 + t2) ∧
    (0 < t1 → 0 < t1 + t2) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro _
    rfl
  · intro hs hcon
    have h0 := hcon rfl
    omega
  · cases t1 with
    | zero => exact Or.inl ⟨rfl, h1 rfl⟩
    | succ k => exact Or.inr (Nat.succ_pos k)
  · intro hsum0
    have ht1 : t1 = 0 := by omega
    have ht2 : t2 = 0 := by omega
    have hs1 : s1 = 0 := h1 ht1
    have hs2 : s2 = 0 := h2 ht2
    omega
  · intro ht1
    omega

theorem metric_state_checked_addition_contract (cur inc s1 t1 s2 t2 : Nat)
    (hcur : cur ≤ int64Max) (hinc : inc ≤ int64Max)
    (h1 : stateConsistent s1 t1) (h2 : stateConsistent s2 t2) :
    ((cur + inc ≤ int64Max ↔ cur ≤ int64Max - inc) ∧
     (cur + inc ≤ int64Max ↔ inc ≤ int64Max - cur) ∧
     (int64Max - inc < cur → int64Max < cur + inc) ∧
     (cur = int64Max → 0 < inc → int64Max < cur + inc) ∧
     (cur = inc → int64Max / 2 < cur → int64Max < cur + inc) ∧
     2 ^ 62 ≤ int64Max ∧ 2 ^ 63 = int64Max + 1) ∧
    (stateConsistent 0 0 ∧
     (0 < s1 → ¬ stateConsistent s1 0) ∧
     ((t1 = 0 ∧ s1 = 0) ∨ 0 < t1) ∧
     stateConsistent (s1 + s2) (t1 + t2) ∧
     (0 < t1 → 0 < t1 + t2)) :=
  ⟨checked_int64_add_precondition cur inc hcur hinc,
   metric_state_consistency_preserved s1 t1 s2 t2 h1 h2⟩

theorem axial_priority (d r : Nat) (hr : r < d) :
    choose d r r = .reference := by
  simp [choose, hr]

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

-- Record every cell of a Walk so an incorrect intermediate pair cannot
-- be hidden by a matching endpoint and move count.
inductive Route (c : Grid) (a b : Nat) :
    Nat → Nat → List (Nat × Nat) → Nat → Nat → Prop where
  | stop {i j : Nat} (hi : i ≤ a) (hj : j ≤ b) (edge : i = a ∨ j = b) :
      Route c a b i j [(i, j)] i j
  | more {i j k l x y : Nat} {ps : List (Nat × Nat)} (s : Step c a b i j k l)
      (tail : Route c a b k l ps x y) : Route c a b i j ((i, j) :: ps) x y

-- Uniqueness concerns the complete list, including all intermediate cells.
theorem route_unique {c : Grid} {a b i j x y : Nat} {ps : List (Nat × Nat)}
    (p : Route c a b i j ps x y) :
    ∀ {qs : List (Nat × Nat)} {u v : Nat},
      Route c a b i j qs u v → ps = qs ∧ x = u ∧ y = v := by
  induction p with
  | stop _ _ edge =>
    intro qs u v q
    cases q with
    | stop => exact ⟨rfl, rfl, rfl⟩
    | more t _ =>
      obtain ⟨hi, hj, _⟩ := t
      omega
  | more s _ ih =>
    intro qs u v q
    cases q with
    | stop _ _ edge =>
      obtain ⟨hi, hj, _⟩ := s
      omega
    | more t tail =>
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (step_unique s t)
      obtain ⟨cells, hx, hy⟩ := ih tail
      exact ⟨by rw [cells], hx, hy⟩

theorem route_walk {c : Grid} {a b i j x y : Nat} {ps : List (Nat × Nat)}
    (r : Route c a b i j ps x y) :
    ∃ n, Walk c a b i j x y n ∧ ps.length = n + 1 := by
  induction r with
  | stop hi hj edge => exact ⟨0, .stop hi hj edge, rfl⟩
  | more s _ ih =>
    obtain ⟨n, w, len⟩ := ih
    exact ⟨n + 1, .more s w, by rw [List.length_cons, len]⟩

theorem runWalk_route (c : Grid) (a b fuel : Nat) :
    ∀ i j : Nat, i ≤ a → j ≤ b → a + b ≤ i + j + fuel →
      ∃ x y, Route c a b i j (runWalk c a b fuel i j) x y := by
  induction fuel with
  | zero =>
    intro i j hi hj h
    exact ⟨i, j, .stop hi hj (Or.inl (by omega))⟩
  | succ fuel ih =>
    intro i j hi hj h
    by_cases edge : i = a ∨ j = b
    · simp [runWalk, edge]
      exact ⟨i, j, .stop hi hj edge⟩
    · let m := choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1))
      let p := advance i j m
      have s : Step c a b i j p.1 p.2 :=
        ⟨by omega, by omega, m, choose_spec _ _ _, rfl⟩
      obtain ⟨hk, hl, progress⟩ := step_bounds s
      obtain ⟨x, y, tail⟩ := ih p.1 p.2 hk hl (by omega)
      simp [runWalk, edge]
      exact ⟨x, y, .more s tail⟩

theorem runWalk_spec (c : Grid) (a b : Nat) :
    let ps := runWalk c a b (a + b) 0 0
    ∃ x y n, Route c a b 0 0 ps x y ∧ Walk c a b 0 0 x y n ∧
      ps.length = n + 1 ∧ (x = a ∨ y = b) ∧ n ≤ a + b := by
  obtain ⟨x, y, r⟩ := runWalk_route c a b (a + b) 0 0
    (Nat.zero_le _) (Nat.zero_le _) (by omega)
  obtain ⟨n, w, len⟩ := route_walk r
  obtain ⟨hx, hy, edge, count⟩ := walk_bounds w
  exact ⟨x, y, n, r, w, len, edge, by omega⟩

-- A singleton at an interior start cannot be a complete route to any endpoint.
theorem zero_fuel_rejected (c : Grid) {a b i j : Nat}
    (hi : i < a) (hj : j < b) (x y : Nat) :
    ¬ Route c a b i j (runWalk c a b 0 i j) x y := by
  intro r
  obtain ⟨n, w, len⟩ := route_walk r
  have hn : n = 0 := by
    change 1 = n + 1 at len
    omega
  subst n
  cases w with
  | stop _ _ edge => omega

theorem fuel_required :
    runWalk (fun _ _ => 0) 1 1 0 0 0 = [(0, 0)] ∧
    runWalk (fun _ _ => 0) 1 1 2 0 0 = [(0, 0), (1, 1)] := by decide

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


-- An admissible path enters from the origin and never uses another border cell.
def adjacentCell (x y i j : Nat) : Prop :=
  (i = x + 1 ∧ j = y + 1) ∨ (i = x + 1 ∧ j = y) ∨ (i = x ∧ j = y + 1)

inductive PrefixPath : Nat → Nat → List (Nat × Nat) → Prop where
  | start : PrefixPath 0 0 [(0, 0)]
  | step {x y i j : Nat} {ps : List (Nat × Nat)} :
      PrefixPath x y ps → 0 < i → 0 < j → adjacentCell x y i j →
      PrefixPath i j (ps ++ [(i, j)])

def BackwardMinimum (g : Grid) (d w s : Nat) : Prop :=
  ∀ i j fuel, i + j ≤ fuel → dtwCost g d w s i j < s →
    let route := (runBacktrackRev g d w s fuel i j).reverse
    PrefixPath i j route ∧ pathCost g d w route = dtwCost g d w s i j ∧
    ∀ ps, PrefixPath i j ps → dtwCost g d w s i j ≤ pathCost g d w ps

def flipMove : Move → Move
  | .reference => .estimate
  | .estimate => .reference
  | .diagonal => .diagonal

def flipGrid (g : Grid) : Grid := fun i j => g j i

def onDecisions (g : Grid) (a b : Nat) (test : Nat → Nat → Nat → Prop) :
    Nat → Nat → Nat → Prop
  | 0, _, _ => True
  | fuel + 1, i, j =>
    if i = a ∨ j = b then True else
      let d := g (i + 1) (j + 1)
      let r := g (i + 1) j
      let e := g i (j + 1)
      let p := advance i j (choose d r e)
      test d r e ∧ onDecisions g a b test fuel p.1 p.2

def TransposeLaw (g : Grid) (a b : Nat) : Prop :=
  (∀ d r e, flipMove (choose d r e) = choose d e r ↔ ¬ (r = e ∧ r < d)) ∧
  ∀ fuel i j,
    (runWalk g a b fuel i j).map Prod.swap = runWalk (flipGrid g) b a fuel j i ↔
      onDecisions g a b (fun d r e => ¬ (r = e ∧ r < d)) fuel i j

def separated (eps d r e : Nat) : Prop :=
  (d + 2*eps < r ∧ d + 2*eps < e) ∨
  (r + 2*eps < d ∧ r + 2*eps < e) ∨
  (e + 2*eps < d ∧ e + 2*eps < r)

def StableWalk (g other : Grid) (a b eps : Nat) : Prop :=
  (∀ x y, x ≤ a → y ≤ b → g x y ≤ other x y + eps ∧ other x y ≤ g x y + eps) →
  ∀ fuel i j, i ≤ a → j ≤ b → onDecisions g a b (separated eps) fuel i j →
    runWalk g a b fuel i j = runWalk other a b fuel i j

-- Store the two latest anti-diagonals indexed by row. At the update
-- the outgoing, current and newly written diagonals are all live.
def nextBand (g : Grid) (d w s n : Nat) (old now : Nat → Nat) (i : Nat) : Nat :=
  if i = 0 ∨ n + 1 ≤ i then s else
    let c := g i (n + 1 - i)
    min (old (i - 1) + d * c) (min (now (i - 1) + w * c) (now i + w * c))

def bandsAt (g : Grid) (d w s : Nat) : Nat → (Nat → Nat) × (Nat → Nat)
  | 0 => (fun _ => s, fun _ => 0)
  | n + 1 =>
    let p := bandsAt g d w s n
    (p.2, nextBand g d w s n p.1 p.2)

def ringGrid (g : Grid) (d w s : Nat) : Grid :=
  fun i j => (bandsAt g d w s (i + j)).2 i

abbrev Bands := (Nat → Nat) × (Nat → Nat)

def shiftBands (g : Grid) (d w s n : Nat) (p : Bands) : Bands :=
  (p.2, nextBand g d w s n p.1 p.2)

def rollingWalk (g : Grid) (d w s a b : Nat) :
    Nat → Nat → Nat → Bands → List (Nat × Nat)
  | 0, i, j, _ => [(i,j)]
  | fuel+1, i, j, state =>
    if i = a ∨ j = b then [(i,j)] else
      let first := shiftBands g d w s (i+j) state
      let second := shiftBands g d w s (i+j+1) first
      let m := choose (second.2 (i+1)) (first.2 (i+1)) (first.2 i)
      let p := advance i j m
      (i,j) :: rollingWalk g d w s a b fuel p.1 p.2 (if m = .diagonal then second else first)

def RingRefinement (g : Grid) (d w s : Nat) : Prop :=
  ringGrid g d w s = dtwCost g d w s ∧
  ∀ a b fuel i j, rollingWalk g d w s a b fuel i j (bandsAt g d w s (i+j)) =
    runWalk (dtwCost g d w s) a b fuel i j

-- The 3×3 prefix grid when the first two frames are 2,0 on each side.
-- At (1,1) all costs vanish. The three remaining interior cells store
-- the axial costs x and y, and the cheapest of the three ways into (2,2).
def threePath (x y diag axial : Nat) : List (Nat × Nat) :=
  runWalk (fun i j =>
    if i = 0 ∨ j = 0 then (if i = j then 0 else 1)
    else if j = 1 then (if i = 1 then 0 else x)
    else if i = 1 then y else min diag (min (x + axial) (y + axial))) 2 2 4 0 0

-- Exact one-band windows. Means are in thirds, residual moments in 27ths.
-- The last samples are 0,0 on each axial route and 1,2 on the diagonal.
def lastWindow {R : Type} (score : Nat → Nat → Nat → Nat → Nat → R)
    (x y : Nat) : R :=
  let residual : Nat → Int := fun t => 3*(t:Int) - (2+t)
  let moment : Nat → Nat → Nat := fun u v =>
    (4*4 + (-2)*(-2) + residual u * residual v).toNat
  score (2+x) (2+y) (moment x x) (moment y y) (moment x y)

def TriangleWitness {R : Type} [OfNat R 0] [OfNat R 1] [Add R] [LT R]
    (score : Nat → Nat → Nat → Nat → Nat → R) (finish : R → R) : Prop :=
  (∀ m p, score m m p p p = 1) →
  (∀ m n p q v, 4*m*n < (m+n)^2 → v^2 ≤ p*q → score m n p q v < 1) →
  finish 1 = 0 → (∀ z, z < 1 → 0 < finish z) → (0:R) + 0 = 0 →
  ∀ d w bigD bigW, 0 < d → d < w → 0 < bigD → w < bigW →
    threePath w 0 d w = [(0,0),(1,1),(1,2)] ∧
    threePath 0 bigW bigD bigW = [(0,0),(1,1),(2,1)] ∧
    threePath w bigW d w = [(0,0),(1,1),(2,2)] ∧
    finish (lastWindow score 0 0) + finish (lastWindow score 0 0) <
      finish (lastWindow score 1 2)

-- Decimal coefficients of _resonator._resonate before conversion to binary32.
-- The state after n inputs has common denominator scale^n.
def scale : Int := 100000000000000000
def coeffA : Int := 97018703367139569
def coeffB : Int := -2209312182872265

def driven (u : Nat → Int) : Nat → Int × Int
  | 0 => (0,0)
  | n+1 =>
    let p := driven u n
    let x := coeffA*p.1 + coeffB*p.2 + scale^(n+1)*u n
    (x, scale*p.2 + x)

def energy (x y : Int) : Int :=
  2*coeffA*x*x + 2*(scale+coeffB-coeffA)*x*y - 2*coeffB*y*y

def ResonanceLaw (u v : Nat → Int) (n : Nat) : Prop :=
  (∀ a b : Int, driven (fun i => a*u i+b*v i) n =
    (a*(driven u n).1+b*(driven v n).1,a*(driven u n).2+b*(driven v n).2)) ∧
  driven (fun i => -u i) n = (-(driven u n).1,-(driven u n).2) ∧
  ∀ U : Int, (∀ i, i < n → u i * u i ≤ U * U) →
    let p := driven u n
    10^15*(p.1*p.1+p.2*p.2) ≤ energy p.1 p.2 ∧
    energy p.1 p.2 ≤ 10^22*(scale^n*scale^n)*(U*U)

-- A score factors through the FIR input cone and a separate global scale.
-- Zero difference quotients over a punctured neighborhood give zero derivative.
def SuffixLaw {R P : Type} [OfNat R 0] [Sub R] [Div R]
    (start : Nat) (evaluate : (Fin (start + 32) → R) → P → R) (peak : (Nat → R) → P)
    (x : R → Nat → R) (near : R → Prop) : Prop :=
  (∀ t, near t → ∀ k, k < start + 32 → x t k = x 0 k) →
  (∀ t, near t → peak (x t) = peak (x 0)) →
  (∀ a : R, a - a = 0) → (∀ t : R, t ≠ 0 → (0:R)/t = 0) →
  let y := fun t => evaluate (fun j => x t j.val) (peak (x t))
  ∀ t, near t → t ≠ 0 → (y t - y 0) / t = 0

-- Units of 2^-298 for products, 2^-24 for descent samples.
def ScalarBudget (m k n l count : Nat) : Prop :=
  m < 2^24 → n < 2^24 → k ≤ 253 → l ≤ 253 → count ≤ 2^148 →
    k + l + 48 ≤ 554 ∧ count * ((m*n)*2^(k+l)) < 2^(11*64-1) ∧
    ∀ ideal actual unit : Nat, ideal ≤ 8192*unit → actual ≤ ideal + unit →
      actual ≤ 8194*unit

-- Bound finite nonnegative operands in a common exact fixed-point scale.
-- A saturating border is kept out of arithmetic on interior costs.
def FiniteStep (p r e x d w cap : Nat) : Prop :=
  w*x ≤ cap → d ≤ w → max p (max r e) ≤ cap - w*x →
    d*x ≤ cap ∧ p+d*x ≤ cap ∧ r+w*x ≤ cap ∧ e+w*x ≤ cap ∧
    min (p+d*x) (min (r+w*x) (e+w*x)) ≤ cap

theorem backward_minimum (g : Grid) (d w s : Nat) :
    BackwardMinimum g d w s := by
  let C := dtwCost g d w s
  let cost := pathCost g d w
  have recurrence (i j : Nat) : C (i+1) (j+1) =
      min (C i j + d*g (i+1) (j+1))
        (min (C i (j+1) + w*g (i+1) (j+1)) (C (i+1) j + w*g (i+1) (j+1))) := by
    rfl
  have extend (ps : List (Nat × Nat)) (p q : Nat × Nat) :
      cost (ps ++ [p] ++ [q]) = cost (ps ++ [p]) + stepCost g d w p q := by
    induction ps with
    | nil => simp [cost, pathCost]
    | cons a ps ih =>
      cases ps with
      | nil => simp [cost, pathCost]
      | cons b ps =>
        change stepCost g d w a b + cost (b :: ps ++ [p] ++ [q]) =
          stepCost g d w a b + cost (b :: ps ++ [p]) + _
        rw [ih, Nat.add_assoc]
  have snoc {x y ps} (h : PrefixPath x y ps) (q : Nat × Nat) :
      cost (ps ++ [q]) = cost ps + stepCost g d w (x,y) q := by
    cases h with
    | start => exact extend [] _ _
    | step => exact extend _ _ _
  have lower {i j ps} (h : PrefixPath i j ps) : C i j ≤ cost ps := by
    induction h with
    | start => exact Nat.le_refl 0
    | @step x y i j ps h hi hj edge ih =>
      rw [snoc h]
      cases i with
      | zero => omega
      | succ i =>
        cases j with
        | zero => omega
        | succ j =>
          rw [recurrence]
          rcases edge with ⟨h₁,h₂⟩ | ⟨h₁,h₂⟩ | ⟨h₁,h₂⟩ <;>
            simp only [Nat.succ.injEq] at h₁ h₂ <;> subst x <;> subst y <;>
            simp [stepCost] <;> omega
  intro i j fuel
  induction fuel generalizing i j with
  | zero =>
    intro h _
    have hi : i = 0 := by omega
    have hj : j = 0 := by omega
    subst i j
    exact ⟨.start, rfl, fun _ => lower⟩
  | succ fuel ih =>
    intro h hs
    change C i j < s at hs
    cases i <;> cases j
    · exact ⟨.start, rfl, fun _ => lower⟩
    · exact False.elim (Nat.lt_irrefl s hs)
    · exact False.elim (Nat.lt_irrefl s hs)
    rename_i i j
    let cell := g (i+1) (j+1)
    let D := C i j + d*cell
    let R := C i (j+1) + w*cell
    let E := C (i+1) j + w*cell
    let p := retreat (i+1) (j+1) (choose D R E)
    have winner : adjacentCell p.1 p.2 (i+1) (j+1) ∧
        C (i+1) (j+1) = C p.1 p.2 + stepCost g d w p (i+1,j+1) := by
      rw [recurrence]
      change _ ∧ min D (min R E) = _
      unfold p choose
      split <;> split <;> simp [retreat, adjacentCell, stepCost, D, R, E, cell] at * <;> omega
    obtain ⟨edge, eq⟩ := winner
    have small : p.1 + p.2 ≤ fuel := by
      unfold adjacentCell at edge
      omega
    obtain ⟨valid, actual, _⟩ := ih p.1 p.2 small (by change C _ _ < s; omega)
    change PrefixPath _ _ (((i+1,j+1) :: runBacktrackRev g d w s fuel p.1 p.2).reverse) ∧
      cost (((i+1,j+1) :: runBacktrackRev g d w s fuel p.1 p.2).reverse) = C _ _ ∧ _
    rw [List.reverse_cons, snoc valid]
    exact ⟨.step valid (by omega) (by omega) edge, (congrArg (· + _) actual).trans eq.symm,
      fun _ => lower⟩

theorem transpose_law (g : Grid) (a b : Nat) :
    TransposeLaw g a b := by
  have equiv (d r e : Nat) :
      flipMove (choose d r e) = choose d e r ↔ ¬ (r = e ∧ r < d) := by
    unfold choose
    repeat' split
    all_goals simp [flipMove] <;> omega
  refine ⟨equiv, ?_⟩
  have first (c : Grid) (x y n i j : Nat) :
      (runWalk c x y n i j).head? = some (i,j) := by
    cases n with
    | zero => rfl
    | succ n => rw [runWalk]; split <;> rfl
  intro fuel
  induction fuel with
  | zero => intros; simp [runWalk, onDecisions]
  | succ n ih =>
    intro i j
    by_cases stop : i = a ∨ j = b
    · simp only [runWalk, onDecisions, ite_eq_left stop, ite_eq_left (Or.symm stop)]
      simp
    have go : ¬(j = b ∨ i = a) := fun h => stop h.symm
    simp only [runWalk, onDecisions, ite_eq_right stop, ite_eq_right go, List.map_cons,
      Prod.swap_prod_mk, List.cons.injEq, true_and]
    let d := g (i+1) (j+1)
    let r := g (i+1) j
    let e := g i (j+1)
    let p := advance i j (choose d r e)
    let q := advance j i (choose d e r)
    have swapped : p.swap = q ↔ ¬ (r = e ∧ r < d) := by
      rw [← equiv]
      unfold p q
      cases choose d r e <;> cases choose d e r <;> simp [advance, flipMove]
    change (runWalk g a b n p.1 p.2).map Prod.swap = runWalk (flipGrid g) b a n q.1 q.2 ↔
      ¬ (r = e ∧ r < d) ∧ _
    constructor
    · intro equal
      have agree : p.swap = q := by
        have head := congrArg List.head? equal
        rw [List.head?_map, first, first] at head
        exact Option.some.inj head
      refine ⟨swapped.mp agree, (ih _ _).mp ?_⟩
      rw [← agree] at equal
      exact equal
    · rintro ⟨ok,tail⟩
      rw [← swapped.mpr ok]
      exact (ih _ _).mpr tail

theorem stability_gap (g other : Grid) (a b eps : Nat) :
    StableWalk g other a b eps := by
  intro close fuel
  induction fuel with
  | zero => intros; rfl
  | succ n ih =>
    intro i j hi hj secure
    by_cases stop : i = a ∨ j = b
    · simp only [runWalk, ite_eq_left stop]
    have localGap (d r e d' r' e' : Nat) (gap : separated eps d r e)
        (hd : d ≤ d' + eps ∧ d' ≤ d + eps)
        (hr : r ≤ r' + eps ∧ r' ≤ r + eps)
        (he : e ≤ e' + eps ∧ e' ≤ e + eps) :
        choose d r e = choose d' r' e' := by
      unfold choose
      unfold separated at gap
      split <;> split <;> split <;> split <;> first | rfl | omega
    simp only [onDecisions, ite_eq_right stop] at secure
    obtain ⟨gap, tail⟩ := secure
    have same := localGap _ _ _ _ _ _ gap
      (close (i+1) (j+1) (by omega) (by omega))
      (close (i+1) j (by omega) hj) (close i (j+1) hi (by omega))
    simp only [runWalk, ite_eq_right stop, ← same]
    refine congrArg (List.cons (i,j)) (ih _ _ ?_ ?_ tail)
    all_goals cases choose (g (i+1) (j+1)) (g (i+1) j) (g i (j+1)) <;> simp [advance] <;> omega

theorem rolling_refinement (g : Grid) (d w s : Nat) :
    RingRefinement g d w s := by
  have correct (n i j : Nat) (h : i + j = n) :
      (bandsAt g d w s n).2 i = dtwCost g d w s i j := by
    induction n using Nat.strongRecOn generalizing i j with
    | ind n ih =>
      cases i <;> cases j
      · subst n; rfl
      · rename_i j
        subst n
        simp only [bandsAt, nextBand, true_or, ite_true]
        rfl
      · rename_i i
        subst n
        simp only [bandsAt, nextBand, Nat.le_refl, or_true, ite_true]
        rfl
      rename_i i j
      have total : n = (i+j)+1+1 := by omega
      clear h
      subst n
      have left := ih (i+j+1) (by omega) i (j+1) (by omega)
      have right := ih (i+j+1) (by omega) (i+1) j (by omega)
      have diag := ih (i+j) (by omega) i j rfl
      rw [bandsAt]
      simp only [nextBand, ite_eq_right (show ¬ (i+1 = 0 ∨ i+j+1+1 ≤ i+1) by omega),
        Nat.add_sub_cancel, show i+j+1+1 - (i+1) = j+1 by omega]
      rw [left, right]
      change min ((bandsAt g d w s (i+j)).2 i + _) _ = _
      rw [diag]
      rfl
  have result : ringGrid g d w s = dtwCost g d w s :=
    funext fun i => funext fun j => correct _ _ _ rfl
  refine ⟨result, ?_⟩
  intro a b fuel
  induction fuel with
  | zero => intros; rfl
  | succ fuel ih =>
    intro i j
    rw [rollingWalk, runWalk]
    split
    · rfl
    let first := shiftBands g d w s (i+j) (bandsAt g d w s (i+j))
    let second := shiftBands g d w s (i+j+1) first
    have D : second.2 (i+1) = dtwCost g d w s (i+1) (j+1) :=
      correct (i+j+1+1) _ _ (by omega)
    have R : first.2 (i+1) = dtwCost g d w s (i+1) j :=
      correct (i+j+1) _ _ (by omega)
    have E : first.2 i = dtwCost g d w s i (j+1) :=
      correct (i+j+1) _ _ (by omega)
    rw [← D, ← R, ← E]
    let m := choose (second.2 (i+1)) (first.2 (i+1)) (first.2 i)
    let p := advance i j m
    have update : (if m = .diagonal then second else first) = bandsAt g d w s (p.1+p.2) := by
      unfold p
      cases m <;> simp only [advance, ite_true, ite_false, reduceCtorEq]
      · rw [show i + 1 + (j + 1) = i+j+1+1 by omega]; rfl
      · rw [show i+1+j = i+j+1 by omega]; rfl
      · rw [show i+(j+1) = i+j+1 by omega]; rfl
    exact congrArg (List.cons (i,j))
      ((congrArg (rollingWalk g d w s a b fuel p.1 p.2) update).trans (ih _ _))

theorem triangle_violation {R : Type} [OfNat R 0] [OfNat R 1] [Add R] [LT R]
    (score : Nat → Nat → Nat → Nat → Nat → R) (finish : R → R) :
    TriangleWitness score finish := by
  intro identity strict full loss addZero d w bigD bigW hd hw hb hc
  have exactSame : lastWindow score 0 0 = 1 := identity 2 24
  have mismatch : lastWindow score 1 2 < 1 := strict 3 4 20 24 20 (by decide) (by decide)
  have chooseZero : choose 0 1 1 = .diagonal := by decide
  refine ⟨?_,?_,?_,?_⟩
  · have m : choose (min d (min (w+w) (0+w))) w 0 = .estimate := by
      unfold choose
      split <;> split <;> first | rfl | omega
    simp only [threePath, runWalk, chooseZero, m, advance, Nat.reduceAdd,
      Nat.reduceEqDiff, false_or, or_false, or_true, ite_false, ite_true]
  · have m : choose (min bigD (min (0+bigW) (bigW+bigW))) 0 bigW = .reference := by
      unfold choose
      split <;> split <;> first | rfl | omega
    simp only [threePath, runWalk, chooseZero, m, advance, Nat.reduceAdd,
      Nat.reduceEqDiff, false_or, or_false, ite_false, ite_true]
  · have m : choose (min d (min (w+w) (bigW+w))) w bigW = .diagonal := by
      unfold choose
      split <;> split <;> first | rfl | omega
    simp only [threePath, runWalk, chooseZero, m, advance, Nat.reduceAdd,
      Nat.reduceEqDiff, false_or, or_false, or_true, ite_false, ite_true]
  · rw [exactSame, full, addZero]
    exact loss _ mismatch

theorem resonator_bounds (u v : Nat → Int) (n : Nat) :
    ResonanceLaw u v n := by
  have linear (a b : Int) : driven (fun i => a*u i+b*v i) n =
      (a*(driven u n).1+b*(driven v n).1,a*(driven u n).2+b*(driven v n).2) := by
    induction n with
    | zero => simp [driven]
    | succ n ih =>
      rw [driven, ih, driven, driven]
      apply Prod.ext <;> dsimp <;> grind only
  refine ⟨linear, by simpa using linear (-1) 0, ?_⟩
  clear linear
  have sq (t : Int) : 0 ≤ t*t := by
    by_cases pos : 0 ≤ t
    · exact Int.mul_nonneg pos pos
    · have := Int.mul_le_mul_of_nonpos_left (show t ≤ 0 by omega) (show t ≤ 0 by omega)
      simpa using this
  have coercive (x y : Int) : 10^15*(x*x+y*y) ≤ energy x y := by
    have aux : 0 ≤ x*x + 2*(x*y) + y*y := by
      have := sq (x+y)
      grind only
    have := sq x
    have := sq y
    unfold energy scale coeffA coeffB
    -- Pull the numerical coefficients out so omega sees the monomials.
    simp only [Int.mul_assoc]
    omega
  have contract (x y : Int) :
      let m := coeffA*x + coeffB*y
      energy m (scale*y+m) = scale*coeffA*energy x y := by
    unfold energy
    grind only
  have young (x y f : Int) :
      100*energy (x+f) (y+f) ≤ 101*energy x y + 10100*energy f f := by
    have pos := coercive (x-100*f) (y-100*f)
    have px := sq (x-100*f)
    have py := sq (y-100*f)
    have splitForm : 101*energy x y + 10100*energy f f =
        100*energy (x+f) (y+f) + energy (x-100*f) (y-100*f) := by
      unfold energy
      grind only
    omega
  intro U bound
  refine ⟨coercive _ _, ?_⟩
  induction n with
  | zero =>
    simp only [driven, energy, Int.mul_zero, Int.add_zero, Int.sub_zero]
    exact Int.mul_nonneg (by decide) (sq U)
  | succ n ih =>
    have prev := ih (fun i h => bound i (by omega))
    have input := bound n (by omega)
    let k := scale^(n+1)
    let f := k*u n
    let x := (driven u n).1
    let y := (driven u n).2
    let m := coeffA*x+coeffB*y
    have y1 := young m (scale*y+m) f
    have decay : energy m (scale*y+m) = scale*coeffA*energy x y := contract x y
    have excite : energy f f = 2*scale*(k*k)*(u n*u n) := by
      unfold energy f
      grind only
    rw [decay, excite] at y1
    have force := Int.mul_le_mul_of_nonneg_left input (sq k)
    have pos := Int.mul_nonneg (sq (scale^n)) (sq U)
    have denom : (k*k)*(U*U) = scale*scale*((scale^n*scale^n)*(U*U)) := by
      unfold k
      rw [Int.pow_succ]
      grind only
    rw [driven]
    change energy (m+f) (scale*y+(m+f)) ≤ 10^22*(k*k)*(U*U)
    rw [← Int.add_assoc]
    change energy x y ≤ _ at prev
    rw [Int.mul_assoc (10^22), denom]
    rw [Int.mul_assoc (10^22)] at prev
    rw [Int.mul_assoc (2*scale)] at y1
    rw [denom] at force
    unfold scale coeffA at y1
    unfold scale at force prev pos ⊢
    omega

theorem causal_suffix {R P : Type} [OfNat R 0] [Sub R] [Div R]
    (start : Nat) (evaluate : (Fin (start + 32) → R) → P → R) (peak : (Nat → R) → P)
    (x : R → Nat → R) (near : R → Prop) :
    SuffixLaw start evaluate peak x near := by
  intro equal sameScale subZero divZero y t ht nz
  have cone : (fun j : Fin (start+32) => x t j.val) = fun j => x 0 j.val :=
    funext fun j => equal t ht j.val j.isLt
  have hold : y t = y 0 := by
    unfold y
    rw [cone, sameScale t ht]
  rw [hold, subZero, divZero t nz]

set_option exponentiation.threshold 1024 in
theorem product_and_step (m k n l count : Nat) :
    ScalarBudget m k n l count := by
  intro hm hn hk hl hc
  have mantissa := Nat.mul_le_mul (Nat.le_of_lt hm) (Nat.le_of_lt hn)
  have allProducts := Nat.mul_le_mul hc (Nat.mul_le_mul mantissa (Nat.le_refl (2^(k+l))))
  rw [← Nat.pow_add, ← Nat.pow_add, ← Nat.pow_add] at allProducts
  exact ⟨by omega, Nat.lt_of_le_of_lt allProducts
    (Nat.pow_lt_pow_right (by decide) (by omega)), fun _ _ _ _ _ => by omega⟩

theorem finite_candidates (p r e x d w cap : Nat) :
    FiniteStep p r e x d w cap := by
  intro fits smaller bounded
  have := Nat.mul_le_mul_right x smaller
  omega

#print axioms backward_minimum
#print axioms transpose_law
#print axioms stability_gap
#print axioms rolling_refinement
#print axioms triangle_violation
#print axioms resonator_bounds
#print axioms causal_suffix
#print axioms product_and_step
#print axioms finite_candidates

#print axioms diagonal_priority
#print axioms forward_walk_incomplete_endpoint
#print axioms forward_walk_strictly_suboptimal
#print axioms forward_walk_incomplete_and_suboptimal
#print axioms gammatone_decay_strict_bounds_and_monotone
#print axioms glasberg_moore_erb_strict_order
#print axioms level_norm_contraction_vs_reversal
#print axioms dtw_lp_quasinorm_and_exponent_separation
#print axioms dtw_diagonal_discount_unique_minimizer
#print axioms monotone_path_full_diagonal_unique
#print axioms nsim_structural_clamp_kink
#print axioms unit_interval_f32_boundary_contract
#print axioms jasa_and_unit_interval_claims
#print axioms checked_int64_add_precondition
#print axioms metric_state_consistency_preserved
#print axioms metric_state_checked_addition_contract
#print axioms metric_rank_prefix_bound
#print axioms axial_priority
#print axioms choose_spec
#print axioms preferred_unique
#print axioms interior_step
#print axioms step_unique
#print axioms step_bounds
#print axioms walk_bounds
#print axioms walk_exists
#print axioms from_origin
#print axioms route_unique
#print axioms route_walk
#print axioms runWalk_route
#print axioms runWalk_spec
#print axioms zero_fuel_rejected
#print axioms fuel_required
#print axioms tie_mutation
#print axioms forced_tail_rejected

end VerifyZimtohrli
