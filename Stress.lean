import VerifyZimtohrli

/-!
We test what the statements in `VerifyZimtohrli.lean` say. Nothing here is
imported by `Challenge.lean` or named in `comparator.json`. We check that
every hypothesis can hold, that dropping any one of them breaks the claim,
which grid cells the walk reads and how much fuel it needs.
-/
namespace VerifyZimtohrli.Stress

/-- Extract the proposition proved by a theorem so each refutation family is
checked definitionally equal to the theorem statement it tests. -/
abbrev propOf {P : Prop} (_ : P) : Prop := P

/-- Toggle one hypothesis of a statement without changing its structure.
`Keep true P` reduces definitionally to `P`; `Keep false P` reduces to `True`. -/
abbrev Keep (keep : Bool) (P : Prop) : Prop :=
  @Bool.rec (fun _ => Prop) True P keep

/-! ## Auto-bound names

The lakefile turns off `autoImplicit` and `relaxedAutoImplicit`. Lean 4.36.0
enables both by default. Lean places an auto-bound name before the binders
of the declaration but after section variables. As in the score theorems,
`X` is a section variable here, so a mistyped `B` would become a new
implicit variable of type `X` and weaken the claim silently. -/

section
variable {X : Type}

/-- `autoImplicit` option is set to -/
#guard_msgs (error, substring := true) in
example (d : X → X → Nat) (a b : X) (_ab : d a B = 0) : d a b = d a b := rfl

end

/-! ## Score implications: satisfiable and necessary hypotheses

The classes `OfNat`, `Add` and `LE` carry no laws. The proof uses only the
displayed laws, so the claim covers any carrier that satisfies them. -/

/-- Distance between the halves of two naturals. Distinct points can be at
distance zero, so the substitution is not an identity. -/
def halfDist (x y : Nat) : Nat := (x / 2 - y / 2) + (y / 2 - x / 2)

theorem halfDist_tri (x y z : Nat) : halfDist x z ≤ halfDist x y + halfDist y z := by
  unfold halfDist
  omega

theorem half_substitution (c : Nat) :
    halfDist 0 c = halfDist 1 c ∧ halfDist c 0 = halfDist c 1 :=
  mutual_zero_substitution halfDist Nat.zero_add Nat.add_zero
    (fun _ _ => Nat.le_antisymm) halfDist_tri 0 1 c (by decide) (by decide)

example : halfDist 0 1 = 0 ∧ halfDist 0 2 = 1 ∧ halfDist 1 5 = 2 := by decide

/-- A distance on three points, read from rows. -/
def table (rows : List (List Nat)) (x y : Fin 3) : Nat := (rows.getD x.val []).getD y.val 0

/-- Zero is a right identity only. -/
def addRight (x y : Nat) : Nat := if y = 0 then x else 100

/-- Zero is a left identity only. -/
def addLeft (x y : Nat) : Nat := if x = 0 then y else 100

abbrev MutualZeroProp (useLeft useRight useAnti useTri useAb useBa : Bool) : Prop :=
  ∀ {X D : Type} [OfNat D 0] [Add D] [LE D] (d : X → X → D),
    Keep useLeft (∀ t : D, 0 + t = t) →
    Keep useRight (∀ t : D, t + 0 = t) →
    Keep useAnti (∀ x y : D, x ≤ y → y ≤ x → x = y) →
    Keep useTri (∀ x y z, d x z ≤ d x y + d y z) →
    ∀ a b c : X,
    Keep useAb (d a b = 0) →
    Keep useBa (d b a = 0) →
    d a c = d b c ∧ d c a = d c b

example : propOf (@mutual_zero_substitution.{0, 0}) =
    MutualZeroProp true true true true true true := rfl

-- Without `left`.
example : ¬ MutualZeroProp false true true true true true := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) ⟨addRight⟩ instLENat
    (table [[0, 0, 1], [0, 0, 2], [5, 5, 0]]) trivial (fun _ => rfl)
    (fun _ _ => Nat.le_antisymm) (by decide) 0 1 2 (by decide) (by decide)) (by decide)

-- Without `right`.
example : ¬ MutualZeroProp true false true true true true := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) ⟨addLeft⟩ instLENat
    (table [[0, 0, 7], [0, 0, 7], [1, 2, 0]]) (fun _ => rfl) trivial
    (fun _ _ => Nat.le_antisymm) (by decide) 0 1 2 (by decide) (by decide)) (by decide)

-- Without `anti`: every pair is ordered both ways.
example : ¬ MutualZeroProp true true false true true true := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat ⟨fun _ _ => True⟩
    (table [[0, 0, 1], [0, 0, 2], [0, 0, 0]]) Nat.zero_add Nat.add_zero trivial
    (fun _ _ _ => trivial) 0 1 2 (by decide) (by decide)) (by decide)

-- Without `tri`.
example : ¬ MutualZeroProp true true true false true true := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat instLENat
    (table [[0, 0, 1], [0, 0, 2], [0, 0, 0]]) Nat.zero_add Nat.add_zero
    (fun _ _ => Nat.le_antisymm) trivial 0 1 2 (by decide) (by decide)) (by decide)

/-- Truncated difference `x - y`, a quasi-metric with one-sided zeros. -/
def truncated : Fin 3 → Fin 3 → Nat := table [[0, 0, 0], [1, 0, 0], [2, 1, 0]]

-- Without `ab`: one zero direction is not enough.
example : ¬ MutualZeroProp true true true true false true := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat instLENat truncated
    Nat.zero_add Nat.add_zero (fun _ _ => Nat.le_antisymm) (by decide) 1 0 0
    trivial (by decide)) (by decide)

-- Without `ba`.
example : ¬ MutualZeroProp true true true true true false := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat instLENat truncated
    Nat.zero_add Nat.add_zero (fun _ _ => Nat.le_antisymm) (by decide) 0 1 0
    (by decide) trivial) (by decide)

/-- An asymmetric distance whose preferences form a cycle. -/
def cyclic : Fin 3 → Fin 3 → Nat := table [[0, 1, 2], [2, 0, 1], [1, 2, 0]]

-- All hypotheses hold at once on a cyclic triad with natural numbers.
theorem cyclic_obstruction :
    ¬ ∀ x y z : Fin 3, cyclic x y < cyclic x z → x.val + y.val < x.val + z.val :=
  ranking_cycle_obstruction cyclic LT.lt 0 1 2 (by decide) (by decide) (by decide)
    (fun x y => x.val + y.val) (fun _ _ => Nat.add_comm _ _) LT.lt Nat.lt_irrefl
    (fun _ _ _ => Nat.lt_trans)

/-- Symmetric distances that satisfy two of the three cyclic preferences. -/
def withoutA : Fin 3 → Fin 3 → Nat := table [[0, 3, 1], [3, 0, 2], [1, 2, 0]]
def withoutB : Fin 3 → Fin 3 → Nat := table [[0, 1, 2], [1, 0, 3], [2, 3, 0]]
def withoutC : Fin 3 → Fin 3 → Nat := table [[0, 2, 3], [2, 0, 1], [3, 1, 0]]

/-- Distinct labels on the three edges and zero on the diagonal. -/
def edges : Fin 3 → Fin 3 → Nat := table [[0, 1, 3], [1, 0, 2], [3, 2, 0]]

abbrev RankingCycleProp (useHa useHb useHc useSym useIrr useTr : Bool) : Prop :=
  ∀ {X D S : Type} (d : X → X → D) (pref : D → D → Prop) (a b c : X),
    Keep useHa (pref (d a b) (d a c)) →
    Keep useHb (pref (d b c) (d b a)) →
    Keep useHc (pref (d c a) (d c b)) →
    ∀ (s : X → X → S),
    Keep useSym (∀ x y, s x y = s y x) →
    ∀ (lt : S → S → Prop),
    Keep useIrr (∀ x, ¬ lt x x) →
    Keep useTr (∀ x y z, lt x y → lt y z → lt x z) →
    ¬ (∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z))

example : propOf (@ranking_cycle_obstruction.{0, 0, 0}) =
    RankingCycleProp true true true true true true := rfl

-- Without `ha`, a symmetric distance ranks itself.
example : ¬ RankingCycleProp false true true true true true := by
  intro h
  exact @h (Fin 3) Nat Nat withoutA LT.lt 0 1 2 trivial (by decide) (by decide) withoutA
    (by decide) LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `hb`.
example : ¬ RankingCycleProp true false true true true true := by
  intro h
  exact @h (Fin 3) Nat Nat withoutB LT.lt 0 1 2 (by decide) trivial (by decide) withoutB
    (by decide) LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `hc`.
example : ¬ RankingCycleProp true true false true true true := by
  intro h
  exact @h (Fin 3) Nat Nat withoutC LT.lt 0 1 2 (by decide) (by decide) trivial withoutC
    (by decide) LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `sym`, the asymmetric distance ranks itself.
example : ¬ RankingCycleProp true true true false true true := by
  intro h
  exact @h (Fin 3) Nat Nat cyclic LT.lt 0 1 2 (by decide) (by decide) (by decide) cyclic
    trivial LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `irr`, a total relation preserves every preference.
example : ¬ RankingCycleProp true true true true false true := by
  intro h
  exact @h (Fin 3) Nat Nat cyclic LT.lt 0 1 2 (by decide) (by decide) (by decide)
    (fun _ _ => 0) (fun _ _ => rfl) (fun _ _ => True) trivial (fun _ _ _ _ _ => trivial)
    (fun _ _ _ _ => trivial)

-- Without `tr`, inequality of symmetric edge labels preserves every preference.
example : ¬ RankingCycleProp true true true true true false := by
  intro h
  exact @h (Fin 3) Nat Nat cyclic LT.lt 0 1 2 (by decide) (by decide) (by decide) edges
    (by decide) Ne (fun _ h => h rfl) trivial (by decide)

/-! ## The selector: satisfiable and necessary hypotheses -/

abbrev DiagonalPriorityProp (useHr useHe : Bool) : Prop :=
  ∀ (d r e : Nat), Keep useHr (d ≤ r) → Keep useHe (d ≤ e) → choose d r e = .diagonal

example : propOf (@diagonal_priority) = DiagonalPriorityProp true true := rfl

abbrev AxialPriorityProp (useHr : Bool) : Prop :=
  ∀ (d r : Nat), Keep useHr (r < d) → choose d r r = .reference

example : propOf (@axial_priority) = AxialPriorityProp true := rfl

-- `diagonal_priority` holds at (0,0,1). Without `hr` or `he` another move wins.
example : choose 0 0 1 = .diagonal := diagonal_priority 0 0 1 (by decide) (by decide)

example : ¬ DiagonalPriorityProp false true := by
  intro h
  exact absurd (h 1 0 2 trivial (by decide)) (by decide)

example : ¬ DiagonalPriorityProp true false := by
  intro h
  exact absurd (h 1 2 0 (by decide) trivial) (by decide)

-- `axial_priority` holds at (1,0,0). Without `hr` the diagonal wins.
example : choose 1 0 0 = .reference := axial_priority 1 0 (by decide)

example : ¬ AxialPriorityProp false := by
  intro h
  exact absurd (h 0 0 trivial) (by decide)

/-! ## Which cells the walk reads

At an interior cell the step reads `(i+1,j+1)`, `(i+1,j)` and `(i,j+1)`.
From an in-range start it therefore reads only the closed rectangle
`[0,a] × [0,b]`, never the origin. -/

theorem runWalk_succ (c : Grid) (a b fuel i j : Nat) :
    runWalk c a b (fuel + 1) i j =
      if i = a ∨ j = b then [(i, j)] else
        (i, j) :: runWalk c a b fuel
          (advance i j (choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1)))).1
          (advance i j (choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1)))).2 := rfl

theorem step_local {c c' : Grid} {a b i j k l : Nat}
    (agree : ∀ x y, x ≤ a → y ≤ b → 0 < x + y → c x y = c' x y)
    (s : Step c a b i j k l) : Step c' a b i j k l := by
  obtain ⟨hi, hj, m, hm, hp⟩ := s
  have hd : c (i + 1) (j + 1) = c' (i + 1) (j + 1) := agree _ _ (by omega) (by omega) (by omega)
  have hr : c (i + 1) j = c' (i + 1) j := agree _ _ (by omega) (by omega) (by omega)
  have he : c i (j + 1) = c' i (j + 1) := agree _ _ (by omega) (by omega) (by omega)
  refine ⟨hi, hj, m, ?_, hp⟩
  rw [← hd, ← hr, ← he]
  exact hm

theorem walk_local {c c' : Grid} {a b i j x y n : Nat}
    (agree : ∀ x y, x ≤ a → y ≤ b → 0 < x + y → c x y = c' x y)
    (w : Walk c a b i j x y n) : Walk c' a b i j x y n := by
  induction w with
  | stop hi hj edge => exact .stop hi hj edge
  | more s _ ih => exact .more (step_local agree s) ih

theorem runWalk_local {c c' : Grid} {a b : Nat}
    (agree : ∀ x y, x ≤ a → y ≤ b → 0 < x + y → c x y = c' x y) :
    ∀ fuel i j, i ≤ a → j ≤ b → runWalk c a b fuel i j = runWalk c' a b fuel i j := by
  intro fuel
  induction fuel with
  | zero => intro i j _ _; rfl
  | succ fuel ih =>
    intro i j hi hj
    by_cases edge : i = a ∨ j = b
    · rw [runWalk_succ c a b fuel i j, runWalk_succ c' a b fuel i j, ite_eq_left edge,
        ite_eq_left edge]
    · have hd : c (i + 1) (j + 1) = c' (i + 1) (j + 1) :=
        agree _ _ (by omega) (by omega) (by omega)
      have hr : c (i + 1) j = c' (i + 1) j := agree _ _ (by omega) (by omega) (by omega)
      have he : c i (j + 1) = c' i (j + 1) := agree _ _ (by omega) (by omega) (by omega)
      let m := choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1))
      let p := advance i j m
      have s : Step c a b i j p.1 p.2 := ⟨by omega, by omega, m, choose_spec _ _ _, rfl⟩
      obtain ⟨hk, hl, _⟩ := step_bounds s
      have tail := ih p.1 p.2 hk hl
      rw [runWalk_succ c a b fuel i j, runWalk_succ c' a b fuel i j, ite_eq_right edge,
        ite_eq_right edge, ← hd, ← hr, ← he]
      exact congrArg (List.cons (i, j)) tail

-- The far corner is read: agreement on [0,a) × [0,b) is not enough.
example : runWalk (fun _ _ => 0) 1 1 2 0 0 = [(0, 0), (1, 1)] ∧
    runWalk (fun i j => if i = 1 ∧ j = 1 then 1 else 0) 1 1 2 0 0 = [(0, 0), (1, 0)] := by
  decide

-- From a start outside the rectangle the model reads beyond it. Both grids
-- agree on [0,0] × [0,0]. `runWalk_route` excludes such starts.
example : runWalk (fun _ _ => 0) 0 0 1 1 1 = [(1, 1), (2, 2)] ∧
    runWalk (fun i j => if i = 2 ∧ j = 2 then 1 else 0) 0 0 1 1 1 = [(1, 1), (2, 1)] := by
  decide

/-! ## Degenerate grids, fuel and route length

The model has no empty grid: `a` and `b` are last indices, so the smallest
rectangle is 1 × 1. A single row or column stops at the origin for every
cost and fuel. -/

theorem single_row (c : Grid) (b fuel : Nat) : runWalk c 0 b fuel 0 0 = [(0, 0)] := by
  cases fuel <;> simp [runWalk]

theorem single_column (c : Grid) (a fuel : Nat) : runWalk c a 0 fuel 0 0 = [(0, 0)] := by
  cases fuel <;> simp [runWalk]

abbrev WalkExistsProp (useHi useHj useFuel : Bool) : Prop :=
  ∀ (c : Grid) (a b fuel i j : Nat),
    Keep useHi (i ≤ a) → Keep useHj (j ≤ b) → Keep useFuel (a + b ≤ i + j + fuel) →
      ∃ x y n, Walk c a b i j x y n

example : propOf (@walk_exists) = WalkExistsProp true true true := rfl

-- Without `i ≤ a` or `j ≤ b`, no walk starts outside the rectangle, so `walk_exists`
-- needs both. Its fuel hypothesis is redundant because fuel is not in the conclusion.
example : ¬ WalkExistsProp false true true := by
  intro h
  obtain ⟨_, _, _, w⟩ := h (fun _ _ => 0) 0 0 0 1 0 trivial (by decide) (by decide)
  cases w with
  | stop hi _ _ => omega
  | more s _ => have := s.1; omega

example : ¬ WalkExistsProp true false true := by
  intro h
  obtain ⟨_, _, _, w⟩ := h (fun _ _ => 0) 0 0 0 0 1 (by decide) trivial (by decide)
  cases w with
  | stop _ hj _ => omega
  | more s _ => have := s.2.1; omega

abbrev InteriorStepProp (useHi useHj : Bool) : Prop :=
  ∀ (c : Grid) {a b i j : Nat}, Keep useHi (i < a) → Keep useHj (j < b) →
    ∃ k l, Step c a b i j k l

example : propOf (@interior_step) = InteriorStepProp true true := rfl

-- All hypotheses of `interior_step` hold at (a, b, i, j) = (1, 1, 0, 0).
example (c : Grid) : ∃ k l, Step c 1 1 0 0 k l :=
  @interior_step c 1 1 0 0 (by decide) (by decide)

-- `interior_step` needs `hi` and `hj`: no step leaves an edge.
example : ¬ InteriorStepProp false true := by
  intro h
  obtain ⟨_, _, s⟩ := @h (fun _ _ => 0) 0 1 0 0 trivial (by decide)
  have := s.1
  omega

example : ¬ InteriorStepProp true false := by
  intro h
  obtain ⟨_, _, s⟩ := @h (fun _ _ => 0) 1 0 0 0 (by decide) trivial
  have := s.2.1
  omega

abbrev RunWalkRouteProp (useHi useHj useFuel : Bool) : Prop :=
  ∀ (c : Grid) (a b fuel i j : Nat),
    Keep useHi (i ≤ a) → Keep useHj (j ≤ b) → Keep useFuel (a + b ≤ i + j + fuel) →
      ∃ x y, Route c a b i j (runWalk c a b fuel i j) x y

example : propOf (@runWalk_route) = RunWalkRouteProp true true true := rfl

-- `runWalk_route` needs `i ≤ a`, `j ≤ b` and sufficient fuel.
example : ¬ RunWalkRouteProp false true true := by
  intro h
  obtain ⟨_, _, r⟩ := h (fun _ _ => 0) 0 1 0 1 0 trivial (by decide) (by decide)
  revert r
  generalize runWalk (fun _ _ => 0) 0 1 0 1 0 = ps
  intro r
  cases r with
  | stop hi _ _ => omega
  | more s _ => have := s.1; omega

example : ¬ RunWalkRouteProp true false true := by
  intro h
  obtain ⟨_, _, r⟩ := h (fun _ _ => 0) 1 0 0 0 1 (by decide) trivial (by decide)
  revert r
  generalize runWalk (fun _ _ => 0) 1 0 0 0 1 = ps
  intro r
  cases r with
  | stop _ hj _ => omega
  | more s _ => have := s.2.1; omega

example : ¬ RunWalkRouteProp true true false := by
  intro h
  obtain ⟨x, y, r⟩ := h (fun _ _ => 0) 1 1 0 0 0 (by decide) (by decide) trivial
  exact @zero_fuel_rejected (fun _ _ => 0) 1 1 0 0 (by decide) (by decide) x y r

theorem walk_exists_any (c : Grid) {a b i j : Nat} (hi : i ≤ a) (hj : j ≤ b) :
    ∃ x y n, Walk c a b i j x y n :=
  walk_exists c a b (a + b) i j hi hj (by omega)

example : WalkExistsProp true true false :=
  fun c _ _ _ _ _ hi hj _ => walk_exists_any c hi hj

abbrev ZeroFuelRejectedProp (useHi useHj : Bool) : Prop :=
  ∀ (c : Grid) {a b i j : Nat}, Keep useHi (i < a) → Keep useHj (j < b) →
    ∀ (x y : Nat), ¬ Route c a b i j (runWalk c a b 0 i j) x y

example : propOf (@zero_fuel_rejected) = ZeroFuelRejectedProp true true := rfl

-- All hypotheses of `zero_fuel_rejected` hold at (a, b, i, j) = (1, 1, 0, 0).
example (c : Grid) (x y : Nat) : ¬ Route c 1 1 0 0 (runWalk c 1 1 0 0 0) x y :=
  @zero_fuel_rejected c 1 1 0 0 (by decide) (by decide) x y

-- `zero_fuel_rejected` needs both interior hypotheses: at an edge the singleton is a route.
example : ¬ ZeroFuelRejectedProp false true := by
  intro h
  exact @h (fun _ _ => 0) 0 1 0 0 trivial (by decide) 0 0
    (.stop (by decide) (by decide) (Or.inl rfl))

example : ¬ ZeroFuelRejectedProp true false := by
  intro h
  exact @h (fun _ _ => 0) 1 0 0 0 (by decide) trivial 0 0
    (.stop (by decide) (by decide) (Or.inr rfl))

-- A move from an interior cell ends at most one short of the far corner's index sum.
theorem walk_moves_tight {c : Grid} {a b i j x y n : Nat} (w : Walk c a b i j x y n) :
    n = 0 ∨ i + j + n + 1 ≤ a + b := by
  induction w with
  | stop => exact Or.inl rfl
  | more s _ ih =>
    have hi := s.1
    have hj := s.2.1
    obtain ⟨_, _, progress⟩ := step_bounds s
    omega

theorem runWalk_length (c : Grid) {a b : Nat} (hab : 0 < a + b) :
    (runWalk c a b (a + b) 0 0).length ≤ a + b := by
  obtain ⟨x, y, r⟩ := runWalk_route c a b (a + b) 0 0
    (Nat.zero_le _) (Nat.zero_le _) (by omega)
  obtain ⟨n, w, len⟩ := route_walk r
  have tight := walk_moves_tight w
  omega

abbrev RunWalkLengthProp (useHab : Bool) : Prop :=
  ∀ (c : Grid) {a b : Nat}, Keep useHab (0 < a + b) →
    (runWalk c a b (a + b) 0 0).length ≤ a + b

example : propOf (@runWalk_length) = RunWalkLengthProp true := rfl

-- `runWalk_length` needs `0 < a + b`: the 1 × 1 grid returns one cell.
example : ¬ RunWalkLengthProp false := by
  intro h
  exact absurd (@h (fun _ _ => 0) 0 0 trivial) (by decide)

-- Fuel beyond (a - i) + (b - j) - 1 does not change the route.
theorem runWalk_fuel_stable (c : Grid) (a b : Nat) :
    ∀ fuel i j, i ≤ a → j ≤ b → a + b ≤ i + j + fuel + 1 →
      runWalk c a b (fuel + 1) i j = runWalk c a b fuel i j := by
  intro fuel
  induction fuel with
  | zero =>
    intro i j hi hj h
    have edge : i = a ∨ j = b := by omega
    exact (runWalk_succ c a b 0 i j).trans (ite_eq_left edge)
  | succ fuel ih =>
    intro i j hi hj h
    by_cases edge : i = a ∨ j = b
    · rw [runWalk_succ c a b (fuel + 1) i j, runWalk_succ c a b fuel i j, ite_eq_left edge,
        ite_eq_left edge]
    · let m := choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1))
      let p := advance i j m
      have s : Step c a b i j p.1 p.2 := ⟨by omega, by omega, m, choose_spec _ _ _, rfl⟩
      obtain ⟨hk, hl, progress⟩ := step_bounds s
      have tail := ih p.1 p.2 hk hl (by omega)
      rw [runWalk_succ c a b (fuel + 1) i j, runWalk_succ c a b fuel i j, ite_eq_right edge,
        ite_eq_right edge]
      exact congrArg (List.cons (i, j)) tail

-- On a 3 × 3 grid the walk takes a + b - 1 = 3 moves. Fuel 3 suffices and fuel 2
-- truncates at an interior cell, so both bounds above are attained.
def detour : Grid := fun i j =>
  if i = 1 ∧ j = 0 then 0 else if i = 2 ∧ j = 2 then 0 else if i = 2 then 9 else 5

example : runWalk detour 2 2 4 0 0 = [(0, 0), (1, 0), (1, 1), (2, 2)] ∧
    runWalk detour 2 2 3 0 0 = [(0, 0), (1, 0), (1, 1), (2, 2)] ∧
    runWalk detour 2 2 2 0 0 = [(0, 0), (1, 0), (1, 1)] := by
  decide

-- Satisfiability witness for `monotone_path_full_diagonal_unique` on a 2-step diagonal path.
example : 0 = 0 ∧ 0 = 0 ∧ [(0, 0), (1, 1), (2, 2)] = diagPath 2 :=
  monotone_path_full_diagonal_unique 2 0 0 [(0, 0), (1, 1), (2, 2)]
    (MonotonePath.diag (MonotonePath.diag (MonotonePath.nil 2 2)))


-- A gap of exactly 2ε can disappear. The diagonal wins the resulting tie.
example : ¬ separated 1 3 1 5 ∧ choose 3 1 5 = .reference ∧
    choose 2 2 5 = .diagonal := by
  unfold separated
  decide

-- Reversing a grid with an axial minimum tie breaks transposition on the
-- first move. A diagonal tie still commutes with reversal.
example : flipMove (choose 2 1 1) ≠ choose 2 1 1 ∧
    flipMove (choose 1 1 2) = choose 1 2 1 := by decide

-- The largest false step spans two rows. No axial cost can certify it.
example : ¬ adjacentCell 0 0 2 1 ∧
    stepCost (fun _ _ => 3) 2 5 (0,0) (2,1) = 0 := by
  unfold adjacentCell
  decide

-- At the last valid accumulation width, one additional exponent bit
-- would exceed the positive signed range of eleven 64-bit limbs.
example : 148 + 48 + 2*253 < 11*64-1 ∧ ¬ (149 + 48 + 2*253 < 11*64-1) := by decide

/-! ## Can the newer hypotheses all hold at once?

Each example instantiates a whole statement, so an impossible premise would
fail to build here. -/

-- `triangle_violation`: a score that is one exactly on equal means.
example : (1 : Nat) - (2 + 1) / 3 + (1 - (2 + 1) / 3) < 1 - (2 + 0) / 3 := by
  have witness := triangle_violation (R := Nat)
    (fun m n p q v => if m = n ∧ p = q ∧ q = v then 1 else 0) (fun z => 1 - z)
  have law := witness (by intro m p; simp) (by
      intro m n p q v means _
      have differ : m ≠ n := by
        intro same
        subst same
        have square : (m + m) ^ 2 = 4 * m * m := by
          simp only [Nat.pow_two, Nat.add_mul, Nat.mul_add, Nat.mul_assoc]
          omega
        omega
      simp [differ]) rfl (by intro z low; omega) rfl 1 2 1 3 (by decide) (by decide)
    (by decide) (by decide)
  have positive := law.2.2.2
  revert positive
  decide

-- `causal_suffix`: the input changes after the prefix and the score does not.
example : ((fun _ : Fin 33 → Int => (0 : Int)) 0 - 0) / 1 = 0 := by decide
example : SuffixLaw (R := Int) (P := Int) 1 (fun w _ => w 0) (fun _ => 0)
    (fun t k => if k < 33 then 0 else t) (fun _ => True) :=
  causal_suffix _ _ _ _ _
example : ∀ t : Int, t ≠ 0 →
    ((fun k => if k < 33 then (0 : Int) else t) 0 - 0) / t = 0 :=
  fun t nz => causal_suffix (R := Int) (P := Int) 1 (fun w _ => w 0) (fun _ => 0)
    (fun t k => if k < 33 then 0 else t) (fun _ => True)
    (fun t _ k low => by simp [show k < 33 from low]) (fun _ _ => rfl) Int.sub_self
    (fun t _ => Int.zero_ediv t) t trivial nz

example (s : Int) : (3 * -s) * (3 * -s) + -s * -s = 3 * s * (3 * s) + s * s :=
  polarity_energy (X := Int) (R := Int) (fun s => 3 * s) (fun s => s)
    (fun s => Int.mul_neg 3 s) (fun _ => rfl) Int.neg_mul Int.mul_neg Int.neg_neg s

-- `jasa_and_unit_interval_claims`, with a two-move route that reaches the corner.
example := jasa_and_unit_interval_claims 1 2 1 2 0 1 1 2 2 1 3 1 1 1 0 1 1 9 10 1 0
  [(0, 0), (1, 0), (1, 1)] 0 1 41 41 0 1 1 1 1 0 1 1 1 1
  (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  (by decide) (by decide) (by decide) (by decide) (.ref (.est (.nil 1 1)))
  (by decide) (by decide) (by decide) (by decide) (by decide)

example := metric_state_checked_addition_contract (int64Max - 1) 1 3 1 0 0
  (by decide) (by decide) (fun h => nomatch h) (fun _ => rfl)

-- `stability_gap`: two different grids meet both premises over a whole walk.
example : runWalk (fun i j => if i = j then 0 else 10) 1 1 2 0 0 =
    runWalk (fun i j => if i = j then 1 else 11) 1 1 2 0 0 := by
  apply stability_gap (fun i j => if i = j then 0 else 10)
    (fun i j => if i = j then 1 else 11) 1 1 1
  · intro x y _ _
    by_cases same : x = y <;> simp [same]
  · decide
  · decide
  · simp [onDecisions, separated]

-- `backward_minimum`: an interior cost below the sentinel.
example : dtwCost (fun _ _ => 1) 1 1 5 2 2 < 5 := by decide

/- `finite_candidates` cannot describe a border cell. A border predecessor
holds the cap itself, which breaks the headroom premise for any positive cost. -/
example (r e x w cap : Nat) (cost : 0 < w * x) (fits : w * x ≤ cap) :
    ¬ max cap (max r e) ≤ cap - w * x := by omega

#print axioms halfDist_tri
#print axioms half_substitution
#print axioms cyclic_obstruction
#print axioms runWalk_succ
#print axioms step_local
#print axioms walk_local
#print axioms runWalk_local
#print axioms single_row
#print axioms single_column
#print axioms walk_exists_any
#print axioms walk_moves_tight
#print axioms runWalk_length
#print axioms runWalk_fuel_stable

end VerifyZimtohrli.Stress
