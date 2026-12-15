import VerifyZimtohrli
import WalkStep

open Aeneas Aeneas.Std Result

namespace VerifyZimtohrli.Extracted

/-- At an interior cell we supply exact strict comparisons of the three
successor ranks. The checked u32 additions succeed and the returned pair
satisfies the independent step relation, including its tie priority. -/
theorem step_interior (c : Grid) (i j a b : U32)
    (hi : i.val < a.val) (hj : j.val < b.val) :
    let d := c (i.val + 1) (j.val + 1)
    let r := c (i.val + 1) j.val
    let e := c i.val (j.val + 1)
    walk_step.step i j a b (decide (r < d)) (decide (e < r)) (decide (e < d))
      ⦃ p => Step c a.val b.val i.val j.val p.1.val p.2.val ⦄ := by
  intro d r e
  have computed :
      walk_step.step i j a b (decide (r < d)) (decide (e < r)) (decide (e < d))
        ⦃ p => advance i.val j.val (choose d r e) = (p.1.val, p.2.val) ⦄ := by
    have insideI : ¬ i ≥ a := Nat.not_le.mpr hi
    have insideJ : ¬ j ≥ b := Nat.not_le.mpr hj
    unfold walk_step.step
    by_cases hrd : r < d <;> by_cases her : e < r <;> by_cases hed : e < d
    all_goals simp_all [choose, advance]
    all_goals step*
    all_goals scalar_tac +split
  apply WP.spec_mono computed
  intro p hp
  exact ⟨hi, hj, choose d r e, choose_spec d r e, hp⟩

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

#print axioms step_interior
#print axioms step_boundary

end VerifyZimtohrli.Extracted
