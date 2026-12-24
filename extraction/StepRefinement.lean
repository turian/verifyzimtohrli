import VerifyZimtohrli
import WalkStep

open Aeneas Aeneas.Std Result

namespace VerifyZimtohrli.Extracted

/-- With exact strict comparisons of three ranks, the checked u32 additions
succeed and the returned pair is the move that the model chooses. -/
theorem step_choose (d r e : Nat) (i j a b : U32)
    (hi : i.val < a.val) (hj : j.val < b.val) :
    walk_step.step i j a b (decide (r < d)) (decide (e < r)) (decide (e < d))
      ⦃ p => (p.1.val, p.2.val) = advance i.val j.val (choose d r e) ⦄ := by
  have insideI : ¬ i ≥ a := Nat.not_le.mpr hi
  have insideJ : ¬ j ≥ b := Nat.not_le.mpr hj
  unfold walk_step.step
  by_cases hrd : r < d <;> by_cases her : e < r <;> by_cases hed : e < d
  all_goals simp_all [choose, advance]
  all_goals step*

/-- At an interior cell we supply exact strict comparisons of the three
successor ranks. The returned pair satisfies the independent step relation,
including its tie priority. -/
theorem step_interior (c : Grid) (i j a b : U32)
    (hi : i.val < a.val) (hj : j.val < b.val) :
    let d := c (i.val + 1) (j.val + 1)
    let r := c (i.val + 1) j.val
    let e := c i.val (j.val + 1)
    walk_step.step i j a b (decide (r < d)) (decide (e < r)) (decide (e < d))
      ⦃ p => Step c a.val b.val i.val j.val p.1.val p.2.val ⦄ := by
  intro d r e
  apply WP.spec_mono (step_choose d r e i j a b hi hj)
  intro p hp
  exact ⟨hi, hj, choose d r e, choose_spec d r e, hp.symm⟩

/-- At either edge no comparison is needed. The returned pair is the
original cell and witnesses the zero-move stopping rule. -/
theorem step_boundary (c : Grid) (i j a b : U32) (rd er ed : Bool)
    (hi : i.val ≤ a.val) (hj : j.val ≤ b.val)
    (edge : i.val = a.val ∨ j.val = b.val) :
    walk_step.step i j a b rd er ed
      ⦃ p => p = (i, j) ∧ Walk c a.val b.val i.val j.val p.1.val p.2.val 0 ⦄ := by
  have stopped : walk_step.step i j a b rd er ed ⦃ p => p = (i, j) ⦄ := by
    unfold walk_step.step
    step*
    all_goals scalar_tac +split
  apply WP.spec_mono stopped
  rintro _ rfl
  exact ⟨rfl, .stop hi hj edge⟩

/-- The key stored at a cell, or zero outside the grid. -/
def cell (grid : Slice (alloc.vec.Vec U64)) : Grid := fun i j =>
  ((grid.val.getD i (alloc.vec.Vec.new U64)).val.getD j 0#u64).val

/-- The returned index pairs as natural numbers. -/
def cells (path : alloc.vec.Vec (U32 × U32)) : List (Nat × Nat) :=
  path.val.map fun p => (p.1.val, p.2.val)

theorem cell_eq (grid : Slice (alloc.vec.Vec U64)) (i j : Nat) (hi : i < grid.val.length)
    (hj : j < (grid.val[i]).val.length) : cell grid i j = ((grid.val[i]).val[j]).val := by
  simp only [cell, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some,
    List.getElem?_eq_getElem hj]

theorem runWalk_head (c : Grid) (a b fuel i j : Nat) :
    runWalk c a b fuel i j = (i, j) :: (runWalk c a b fuel i j).tail := by
  cases fuel with
  | zero => rfl
  | succ fuel =>
    unfold runWalk
    split <;> rfl

/-- From any cell, with room for the remaining moves, the extracted loop
appends exactly the cells that the model visits after the current one. Every
move advances an index, so the path has at most `i + j + 1` cells. In the
interior that is below `a + b`, and the loop's length limit never applies. -/
theorem walk_loop_path (grid : Slice (alloc.vec.Vec U64)) (a b : U32)
    (rows : grid.val.length = a.val + 1)
    (cols : ∀ row ∈ grid.val, row.val.length = b.val + 1)
    (fit : a.val + b.val ≤ Usize.max) (fuel : Nat) :
    ∀ (path : alloc.vec.Vec (U32 × U32)) (i j : U32), i.val ≤ a.val → j.val ≤ b.val →
      a.val + b.val ≤ i.val + j.val + fuel → path.val.length + fuel ≤ Usize.max →
      path.val.length ≤ i.val + j.val + 1 →
      walk_step.walk_loop grid a b path i j ⦃ out =>
        cells out = cells path ++ (runWalk (cell grid) a.val b.val fuel i.val j.val).tail ⦄ := by
  induction fuel with
  | zero =>
    intro path i j hi hj enough _ _
    have stop : ¬ i < a := by scalar_tac
    unfold walk_step.walk_loop
    simp [stop, runWalk, cells]
  | succ fuel ih =>
    intro path i j hi hj enough room short
    unfold walk_step.walk_loop
    by_cases hia : i < a
    · by_cases hjb : j < b
      · have li : i.val < a.val := hia
        have lj : j.val < b.val := hjb
        have w0 : (grid.val[i.val]'(by omega)).val.length = b.val + 1 :=
          cols _ (List.getElem_mem _)
        have w1 : (grid.val[i.val + 1]'(by omega)).val.length = b.val + 1 :=
          cols _ (List.getElem_mem _)
        have cd := cell_eq grid (i.val + 1) (j.val + 1) (by omega) (by omega)
        have cr := cell_eq grid (i.val + 1) j.val (by omega) (by omega)
        have ce := cell_eq grid i.val (j.val + 1) (by omega) (by omega)
        simp only [hia, hjb, ite_true]
        step as ⟨last_i, last_i_post⟩
        step as ⟨last_j, last_j_post⟩
        have ha : last_i.val = a.val := by rw [last_i_post]; exact U32.cast_Usize_val_eq a
        have hb : last_j.val = b.val := by rw [last_j_post]; exact U32.cast_Usize_val_eq b
        step as ⟨most, most_post⟩
        have below : (alloc.vec.Vec.len path != most) = true := by
          rw [bne_iff_ne]
          intro same
          have length : (alloc.vec.Vec.len path).val = path.val.length :=
            alloc.vec.Vec.len_val path
          rw [same] at length
          omega
        simp only [below, ite_true]
        step as ⟨row, row_post⟩
        step as ⟨col, col_post⟩
        have hrow : row.val = i.val := by rw [row_post]; exact U32.cast_Usize_val_eq i
        have hcol : col.val = j.val := by rw [col_post]; exact U32.cast_Usize_val_eq j
        step as ⟨i1, i1_post⟩
        step as ⟨v, v_post⟩
        step as ⟨i2, i2_post⟩
        step as ⟨d, d_post⟩
        step as ⟨v1, v1_post⟩
        step as ⟨r, r_post⟩
        step as ⟨v2, v2_post⟩
        step as ⟨e, e_post⟩
        have hd : cell grid (i.val + 1) (j.val + 1) = d.val := by
          rw [cd]; simp only [d_post, v_post, i1_post, i2_post, hrow, hcol]
        have hr : cell grid (i.val + 1) j.val = r.val := by
          rw [cr]; simp only [r_post, v1_post, i1_post, hrow, hcol]
        have he : cell grid i.val (j.val + 1) = e.val := by
          rw [ce]; simp only [e_post, v2_post, i2_post, hrow, hcol]
        apply WP.spec_bind (step_choose d.val r.val e.val i j a b li lj)
        rintro ⟨k, l⟩ next
        have moved : k.val ≤ a.val ∧ l.val ≤ b.val ∧ i.val + j.val + 1 ≤ k.val + l.val := by
          generalize choose d.val r.val e.val = move at next
          cases move <;> simp only [advance, Prod.mk.injEq] at next <;> omega
        have more : runWalk (cell grid) a.val b.val (fuel + 1) i.val j.val =
            (i.val, j.val) :: runWalk (cell grid) a.val b.val fuel k.val l.val := by
          have inside : ¬ (i.val = a.val ∨ j.val = b.val) := by omega
          simp only [runWalk, inside, ite_false, hd, hr, he, ← next]
        have space : path.val.length < Usize.max := by omega
        step as ⟨path1, path1_post⟩
        have grown : path1.val.length + fuel ≤ Usize.max := by
          rw [path1_post, List.length_append, List.length_singleton]; omega
        apply WP.spec_mono (ih path1 k l moved.1 moved.2.1 (by omega) grown
          (by rw [path1_post, List.length_append, List.length_singleton]; omega))
        intro out same
        rw [same, more, List.tail_cons]
        conv_rhs => rw [runWalk_head]
        simp [cells, path1_post]
      · have : j.val = b.val := by scalar_tac
        simp [hia, hjb, runWalk, cells, this]
    · have : i.val = a.val := by scalar_tac
      simp [hia, runWalk, cells, this]

/-- For every full grid of `a + 1` rows and `b + 1` columns, the extracted
walk neither panics nor overflows, and it returns exactly the model's path.
The grid holds integer keys. The caller must give equal costs equal keys and
cheaper costs smaller keys. The path has at most `a + b + 1` cells, which
must fit in `usize`.

We trust Charon and Aeneas to translate the Rust, and Lean's kernel to check
this proof. We only test the conversion from floating-point costs to keys,
which refuses NaN, infinity and negative signs. Our caller accepts at most
4,096 cells. The theorem says nothing about PyTorch: we compare an installed
torchzimtohrli with this walk on 357 cases. -/
theorem walk_path (grid : Slice (alloc.vec.Vec U64)) (a b : U32)
    (rows : grid.val.length = a.val + 1)
    (cols : ∀ row ∈ grid.val, row.val.length = b.val + 1)
    (room : a.val + b.val + 1 ≤ Usize.max) :
    walk_step.walk grid a b
      ⦃ out => cells out = runWalk (cell grid) a.val b.val (a.val + b.val) 0 0 ⦄ := by
  unfold walk_step.walk
  step as ⟨path, path_post⟩
  have start : path.val = [(0#u32, 0#u32)] := by simpa using path_post
  have origin : (0#u32 : U32).val = 0 := rfl
  have loop := walk_loop_path grid a b rows cols (by omega) (a.val + b.val) path 0#u32 0#u32
    (by omega) (by omega) (by omega) (by rw [start, List.length_singleton]; omega)
    (by rw [start, List.length_singleton]; omega)
  apply WP.spec_mono loop
  intro out same
  rw [same, origin]
  conv_rhs => rw [runWalk_head]
  simp [cells, start]

#print axioms step_choose
#print axioms step_interior
#print axioms step_boundary
#print axioms cell_eq
#print axioms runWalk_head
#print axioms walk_loop_path
#print axioms walk_path

end VerifyZimtohrli.Extracted
