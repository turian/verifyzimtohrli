import VerifyZimtohrli

/-!
We test what the statements in `VerifyZimtohrli.lean` say. Nothing here is
imported by `Challenge.lean` or named in `comparator.json`. We check that
every hypothesis can hold, that dropping any one of them breaks the claim,
which grid cells the walk reads and how much fuel it needs.
-/
namespace VerifyZimtohrli.Stress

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

-- Without `left`.
example : ¬ ∀ {X D : Type} [OfNat D 0] [Add D] [LE D] (d : X → X → D),
    (∀ t : D, t + 0 = t) → (∀ x y : D, x ≤ y → y ≤ x → x = y) →
    (∀ x y z, d x z ≤ d x y + d y z) →
    ∀ a b c : X, d a b = 0 → d b a = 0 → d a c = d b c ∧ d c a = d c b := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) ⟨addRight⟩ instLENat
    (table [[0, 0, 1], [0, 0, 2], [5, 5, 0]]) (fun _ => rfl)
    (fun _ _ => Nat.le_antisymm) (by decide) 0 1 2 (by decide) (by decide)) (by decide)

-- Without `right`.
example : ¬ ∀ {X D : Type} [OfNat D 0] [Add D] [LE D] (d : X → X → D),
    (∀ t : D, 0 + t = t) → (∀ x y : D, x ≤ y → y ≤ x → x = y) →
    (∀ x y z, d x z ≤ d x y + d y z) →
    ∀ a b c : X, d a b = 0 → d b a = 0 → d a c = d b c ∧ d c a = d c b := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) ⟨addLeft⟩ instLENat
    (table [[0, 0, 7], [0, 0, 7], [1, 2, 0]]) (fun _ => rfl)
    (fun _ _ => Nat.le_antisymm) (by decide) 0 1 2 (by decide) (by decide)) (by decide)

-- Without `anti`: every pair is ordered both ways.
example : ¬ ∀ {X D : Type} [OfNat D 0] [Add D] [LE D] (d : X → X → D),
    (∀ t : D, 0 + t = t) → (∀ t : D, t + 0 = t) →
    (∀ x y z, d x z ≤ d x y + d y z) →
    ∀ a b c : X, d a b = 0 → d b a = 0 → d a c = d b c ∧ d c a = d c b := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat ⟨fun _ _ => True⟩
    (table [[0, 0, 1], [0, 0, 2], [0, 0, 0]]) Nat.zero_add Nat.add_zero
    (fun _ _ _ => trivial) 0 1 2 (by decide) (by decide)) (by decide)

-- Without `tri`.
example : ¬ ∀ {X D : Type} [OfNat D 0] [Add D] [LE D] (d : X → X → D),
    (∀ t : D, 0 + t = t) → (∀ t : D, t + 0 = t) →
    (∀ x y : D, x ≤ y → y ≤ x → x = y) →
    ∀ a b c : X, d a b = 0 → d b a = 0 → d a c = d b c ∧ d c a = d c b := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat instLENat
    (table [[0, 0, 1], [0, 0, 2], [0, 0, 0]]) Nat.zero_add Nat.add_zero
    (fun _ _ => Nat.le_antisymm) 0 1 2 (by decide) (by decide)) (by decide)

/-- Truncated difference `x - y`, a quasi-metric with one-sided zeros. -/
def truncated : Fin 3 → Fin 3 → Nat := table [[0, 0, 0], [1, 0, 0], [2, 1, 0]]

-- Without `ab`: one zero direction is not enough.
example : ¬ ∀ {X D : Type} [OfNat D 0] [Add D] [LE D] (d : X → X → D),
    (∀ t : D, 0 + t = t) → (∀ t : D, t + 0 = t) →
    (∀ x y : D, x ≤ y → y ≤ x → x = y) → (∀ x y z, d x z ≤ d x y + d y z) →
    ∀ a b c : X, d b a = 0 → d a c = d b c ∧ d c a = d c b := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat instLENat truncated
    Nat.zero_add Nat.add_zero (fun _ _ => Nat.le_antisymm) (by decide) 1 0 0
    (by decide)) (by decide)

-- Without `ba`.
example : ¬ ∀ {X D : Type} [OfNat D 0] [Add D] [LE D] (d : X → X → D),
    (∀ t : D, 0 + t = t) → (∀ t : D, t + 0 = t) →
    (∀ x y : D, x ≤ y → y ≤ x → x = y) → (∀ x y z, d x z ≤ d x y + d y z) →
    ∀ a b c : X, d a b = 0 → d a c = d b c ∧ d c a = d c b := by
  intro h
  exact absurd (@h (Fin 3) Nat (instOfNatNat 0) instAddNat instLENat truncated
    Nat.zero_add Nat.add_zero (fun _ _ => Nat.le_antisymm) (by decide) 0 1 0
    (by decide)) (by decide)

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

-- Without `ha`, a symmetric distance ranks itself.
example : ¬ ∀ {X D S : Type} (d : X → X → D) (pref : D → D → Prop) (a b c : X),
    pref (d b c) (d b a) → pref (d c a) (d c b) →
    ∀ s : X → X → S, (∀ x y, s x y = s y x) → ∀ lt : S → S → Prop,
    (∀ x, ¬ lt x x) → (∀ x y z, lt x y → lt y z → lt x z) →
    ¬ ∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z) := by
  intro h
  exact @h (Fin 3) Nat Nat withoutA LT.lt 0 1 2 (by decide) (by decide) withoutA (by decide)
    LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `hb`.
example : ¬ ∀ {X D S : Type} (d : X → X → D) (pref : D → D → Prop) (a b c : X),
    pref (d a b) (d a c) → pref (d c a) (d c b) →
    ∀ s : X → X → S, (∀ x y, s x y = s y x) → ∀ lt : S → S → Prop,
    (∀ x, ¬ lt x x) → (∀ x y z, lt x y → lt y z → lt x z) →
    ¬ ∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z) := by
  intro h
  exact @h (Fin 3) Nat Nat withoutB LT.lt 0 1 2 (by decide) (by decide) withoutB (by decide)
    LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `hc`.
example : ¬ ∀ {X D S : Type} (d : X → X → D) (pref : D → D → Prop) (a b c : X),
    pref (d a b) (d a c) → pref (d b c) (d b a) →
    ∀ s : X → X → S, (∀ x y, s x y = s y x) → ∀ lt : S → S → Prop,
    (∀ x, ¬ lt x x) → (∀ x y z, lt x y → lt y z → lt x z) →
    ¬ ∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z) := by
  intro h
  exact @h (Fin 3) Nat Nat withoutC LT.lt 0 1 2 (by decide) (by decide) withoutC (by decide)
    LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `sym`, the asymmetric distance ranks itself.
example : ¬ ∀ {X D S : Type} (d : X → X → D) (pref : D → D → Prop) (a b c : X),
    pref (d a b) (d a c) → pref (d b c) (d b a) → pref (d c a) (d c b) →
    ∀ s : X → X → S, ∀ lt : S → S → Prop,
    (∀ x, ¬ lt x x) → (∀ x y z, lt x y → lt y z → lt x z) →
    ¬ ∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z) := by
  intro h
  exact @h (Fin 3) Nat Nat cyclic LT.lt 0 1 2 (by decide) (by decide) (by decide) cyclic
    LT.lt Nat.lt_irrefl (fun _ _ _ => Nat.lt_trans) (fun _ _ _ hp => hp)

-- Without `irr`, a total relation preserves every preference.
example : ¬ ∀ {X D S : Type} (d : X → X → D) (pref : D → D → Prop) (a b c : X),
    pref (d a b) (d a c) → pref (d b c) (d b a) → pref (d c a) (d c b) →
    ∀ s : X → X → S, (∀ x y, s x y = s y x) → ∀ lt : S → S → Prop,
    (∀ x y z, lt x y → lt y z → lt x z) →
    ¬ ∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z) := by
  intro h
  exact @h (Fin 3) Nat Nat cyclic LT.lt 0 1 2 (by decide) (by decide) (by decide)
    (fun _ _ => 0) (fun _ _ => rfl) (fun _ _ => True) (fun _ _ _ _ _ => trivial)
    (fun _ _ _ _ => trivial)

-- Without `tr`, inequality of symmetric edge labels preserves every preference.
example : ¬ ∀ {X D S : Type} (d : X → X → D) (pref : D → D → Prop) (a b c : X),
    pref (d a b) (d a c) → pref (d b c) (d b a) → pref (d c a) (d c b) →
    ∀ s : X → X → S, (∀ x y, s x y = s y x) → ∀ lt : S → S → Prop,
    (∀ x, ¬ lt x x) →
    ¬ ∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z) := by
  intro h
  exact @h (Fin 3) Nat Nat cyclic LT.lt 0 1 2 (by decide) (by decide) (by decide) edges
    (by decide) Ne (fun _ h => h rfl) (by decide)

/-! ## The selector: satisfiable and necessary hypotheses -/

-- `diagonal_priority` holds at (0,0,1). Without `hr` or `he` another move wins.
-- `axial_priority` holds at (1,0,0). Without `hr` the diagonal wins.
example : choose 0 0 1 = .diagonal ∧ choose 1 0 2 = .reference ∧
    choose 1 2 0 = .estimate ∧ choose 1 0 0 = .reference ∧
    choose 0 0 0 = .diagonal := by decide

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

-- Without `i ≤ a` or `j ≤ b`, no walk starts outside the rectangle, so `walk_exists`
-- needs both. Its fuel hypothesis is redundant because fuel is not in the conclusion.
example (c : Grid) : ¬ ∃ x y n, Walk c 0 0 1 0 x y n := by
  rintro ⟨x, y, n, w⟩
  cases w with
  | stop hi _ _ => omega
  | more s _ => have := s.1; omega

example (c : Grid) : ¬ ∃ x y n, Walk c 0 0 0 1 x y n := by
  rintro ⟨x, y, n, w⟩
  cases w with
  | stop _ hj _ => omega
  | more s _ => have := s.2.1; omega

-- `interior_step` needs `hi` and `hj`: no step leaves an edge.
example (c : Grid) : ¬ ∃ k l, Step c 0 1 0 0 k l := by
  rintro ⟨k, l, s⟩
  have := s.1
  omega

example (c : Grid) : ¬ ∃ k l, Step c 1 0 0 0 k l := by
  rintro ⟨k, l, s⟩
  have := s.2.1
  omega

-- `runWalk_route` needs `i ≤ a` and `j ≤ b`: no route starts outside, for any fuel.
example (c : Grid) (fuel : Nat) : ¬ ∃ x y, Route c 0 1 1 0 (runWalk c 0 1 fuel 1 0) x y := by
  rintro ⟨x, y, r⟩
  revert r
  generalize runWalk c 0 1 fuel 1 0 = ps
  intro r
  cases r with
  | stop hi _ _ => omega
  | more s _ => have := s.1; omega

example (c : Grid) (fuel : Nat) : ¬ ∃ x y, Route c 1 0 0 1 (runWalk c 1 0 fuel 0 1) x y := by
  rintro ⟨x, y, r⟩
  revert r
  generalize runWalk c 1 0 fuel 0 1 = ps
  intro r
  cases r with
  | stop _ hj _ => omega
  | more s _ => have := s.2.1; omega

theorem walk_exists_any (c : Grid) {a b i j : Nat} (hi : i ≤ a) (hj : j ≤ b) :
    ∃ x y n, Walk c a b i j x y n :=
  walk_exists c a b (a + b) i j hi hj (by omega)

-- `zero_fuel_rejected` needs both interior hypotheses: at an edge the singleton is a route.
example (c : Grid) : Route c 0 1 0 0 (runWalk c 0 1 0 0 0) 0 0 ∧
    Route c 1 0 0 0 (runWalk c 1 0 0 0 0) 0 0 :=
  ⟨.stop (by decide) (by decide) (Or.inl rfl), .stop (by decide) (by decide) (Or.inr rfl)⟩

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

-- `runWalk_length` needs `0 < a + b`: the 1 × 1 grid returns one cell.
example : (runWalk (fun _ _ => 0) 0 0 0 0 0).length = 1 := by decide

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
