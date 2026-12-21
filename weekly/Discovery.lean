import Plausible
import VerifyZimtohrli
import Init.Data.Float.Model.Float32

open VerifyZimtohrli Plausible

-- Generate independent ranks and exercise the exact axial tie where the
-- changed selector prefers the estimate. Reject inconclusive sampling.
def main : IO Unit := do
  let config : Plausible.Configuration := { numInst := 1000, randomSeed := some 303 }
  let result ← Testable.checkIO (NamedBinder "d" <| ∀ d : Nat,
    NamedBinder "r" <| ∀ r : Nat, NamedBinder "e" <| ∀ e : Nat,
    choose d r e = (if d ≤ r ∧ d ≤ e then Move.diagonal
                    else if r ≤ e then Move.reference else Move.estimate)) config
  match result with
  | .success _ => pure ()
  | _ => throw <| IO.userError "Ranked comparison failed or gave up"
  let changed ← Testable.checkIO (NamedBinder "d" <| ∀ d : Nat,
    changedTie (d + 1) d d = choose (d + 1) d d) config
  match changed with
  | .failure .. => pure ()
  | _ => throw <| IO.userError "Axial tie mutation escaped detection"
  let one := Float32.Model.ofBits 0x3f800000
  let low := Float32.Model.ofBits 0x3f7fffff
  let two := Float32.Model.ofNat 2
  unless ((one + low) / two).toBits == one.toBits && low.toBits != one.toBits do
    throw <| IO.userError "NSIM midpoint rounded down"
  IO.println "Rank tests, tie control and binary32 midpoint passed"
