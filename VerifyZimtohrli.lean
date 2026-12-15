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

-- Fuel counts moves. Even a truncated result includes its current cell.
def runWalk (c : Grid) (a b : Nat) : Nat → Nat → Nat → List (Nat × Nat)
  | 0, i, j => [(i, j)]
  | fuel + 1, i, j =>
    if i = a ∨ j = b then [(i, j)] else
      let p := advance i j (choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1)))
      (i, j) :: runWalk c a b fuel p.1 p.2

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
    · simp only [runWalk, if_pos edge]
      exact ⟨i, j, .stop hi hj edge⟩
    · let m := choose (c (i + 1) (j + 1)) (c (i + 1) j) (c i (j + 1))
      let p := advance i j m
      have s : Step c a b i j p.1 p.2 :=
        ⟨by omega, by omega, m, choose_spec _ _ _, rfl⟩
      obtain ⟨hk, hl, progress⟩ := step_bounds s
      obtain ⟨x, y, tail⟩ := ih p.1 p.2 hk hl (by omega)
      simp only [runWalk, if_neg edge]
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
#print axioms route_unique
#print axioms route_walk
#print axioms runWalk_route
#print axioms runWalk_spec
#print axioms zero_fuel_rejected
#print axioms fuel_required
#print axioms tie_mutation
#print axioms forced_tail_rejected

end VerifyZimtohrli
