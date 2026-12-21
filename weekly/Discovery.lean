import Plausible
import VerifyZimtohrli
import Init.Data.Float.Model.Float32

open VerifyZimtohrli Plausible

-- Generate ranks against the actual Lean choice, including ties. A bad
-- strict comparison must admit a counterexample, not merely run out of tests.
def main : IO Unit := do
  let config : Plausible.Configuration := { numInst := 1000, randomSeed := some 303 }
  let result ← Testable.checkIO (∀ d r e : Nat,
    (choose d r e = .diagonal) ↔ (d ≤ r ∧ d ≤ e)) config
  match result with
  | .success _ => pure ()
  | _ => throw <| IO.userError "Ranked diagonal comparison failed or gave up"
  let changed ← Testable.checkIO (∀ d : Nat, choose d d d ≠ .diagonal) config
  match changed with
  | .failure .. => pure ()
  | _ => throw <| IO.userError "Tie mutation escaped detection"
  let one := Float32.Model.ofBits 0x3f800000
  let low := Float32.Model.ofBits 0x3f7fffff
  let two := Float32.Model.ofNat 2
  unless ((one + low) / two).toBits == one.toBits && low.toBits != one.toBits do
    throw <| IO.userError "NSIM midpoint rounded down"
  IO.println "Rank tests, tie control and binary32 midpoint passed"
