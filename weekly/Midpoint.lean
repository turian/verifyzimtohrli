import FloatLib.Floats.Formats.BinaryInterchange.Configured

open FloatLib.Floats

-- Check both sides of the NSIM midpoint using FloatLib's configured binary32
-- arithmetic. These are executable diagnostics, separate from the proof target.
def main : IO Unit := do
  let one : Binary32 := 1
  let low : Binary32 := 0.999999940395355224609375
  if low = one then throw <| IO.userError "Expected distinct neighbors"
  if (one + low) / 2 ≠ one then throw <| IO.userError "Wrong midpoint"
  if (low + low) / 2 ≠ low then throw <| IO.userError "Wrong lower neighbor"
  IO.println "FloatLib binary32 NSIM midpoint and lower neighbor passed"
