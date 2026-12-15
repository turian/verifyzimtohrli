import VerifyZimtohrli
import WalkStep

open Aeneas Aeneas.Std Result

namespace VerifyZimtohrli.Extracted

/-- On the constant 2 × 2 grid all three strict comparisons are false.
The extracted mutant succeeds with the reference-only move. The independent
relation admits the diagonal and rules out that mutant successor. -/
theorem step_mutant :
    (walk_step.step 0#u32 0#u32 1#u32 1#u32 false false false
      ⦃ p => (p.1.val, p.2.val) = (1, 0) ⦄) ∧
    Step (fun _ _ => 0) 1 1 0 0 1 1 ∧
    ¬ Step (fun _ _ => 0) 1 1 0 0 1 0 := by
  have diagonal : Step (fun _ _ => 0) 1 1 0 0 1 1 :=
    ⟨by decide, by decide, .diagonal, ⟨Nat.le_refl _, Nat.le_refl _⟩, rfl⟩
  refine ⟨?_, diagonal, ?_⟩
  · unfold walk_step.step
    step*
  · intro axial
    exact (by decide : ((1, 1) : Nat × Nat) ≠ (1, 0)) (step_unique diagonal axial)

#print axioms step_mutant

end VerifyZimtohrli.Extracted
