import StepRules
import WalkStep

-- Comparator uses only the challenge types. The solution imports neither
-- this file nor the frozen rank model and must prove both statements.
namespace VerifyZimtohrli.Extracted

open Aeneas Aeneas.Std Result

theorem step_interior (c : Grid) (i j a b : U32)
    (hi : i.val < a.val) (hj : j.val < b.val) :
    let d := c (i.val + 1) (j.val + 1)
    let r := c (i.val + 1) j.val
    let e := c i.val (j.val + 1)
    walk_step.step i j a b (decide (r < d)) (decide (e < r)) (decide (e < d))
      ⦃ p => Step c a.val b.val i.val j.val p.1.val p.2.val ⦄ := by sorry

theorem step_boundary (c : Grid) (i j a b : U32) (rd er ed : Bool)
    (hi : i.val ≤ a.val) (hj : j.val ≤ b.val)
    (edge : i.val = a.val ∨ j.val = b.val) :
    walk_step.step i j a b rd er ed
      ⦃ p => p = (i, j) ∧ Walk c a.val b.val i.val j.val p.1.val p.2.val 0 ⦄ := by sorry

end VerifyZimtohrli.Extracted
