import StepRules
import WalkStep

-- Comparator uses only the challenge types. The solution imports neither
-- this file nor the frozen rank model and must prove every statement.
namespace VerifyZimtohrli.Extracted

open Aeneas Aeneas.Std Result

def cell (grid : Slice (alloc.vec.Vec U64)) : Grid := fun i j =>
  ((grid.val.getD i (alloc.vec.Vec.new U64)).val.getD j 0#u64).val

def cells (path : alloc.vec.Vec (U32 × U32)) : List (Nat × Nat) :=
  path.val.map fun p => (p.1.val, p.2.val)

theorem walk_path (grid : Slice (alloc.vec.Vec U64)) (a b : U32)
    (rows : grid.val.length = a.val + 1)
    (cols : ∀ row ∈ grid.val, row.val.length = b.val + 1)
    (room : a.val + b.val + 1 ≤ Usize.max) :
    walk_step.walk grid a b
      ⦃ out => cells out = runWalk (cell grid) a.val b.val (a.val + b.val) 0 0 ⦄ := by sorry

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
