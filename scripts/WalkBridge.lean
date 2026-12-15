import VerifyZimtohrli

open VerifyZimtohrli

private def observation (path : List (Nat × Nat)) : List Nat :=
  let (i, j) := path.getLast?.getD (0, 0)
  [path.length, i, j] ++ path.flatMap fun p => [p.1, p.2]

private def firstDiff (expected actual : List Nat) : Option Nat :=
  (List.range (max expected.length actual.length)).find? fun k => expected[k]? != actual[k]?

private def checkRow (a b bits : Nat) (line : String) : IO Unit := do
  let rows := a + 1
  let cols := b + 1
  let key := [rows, cols, bits]
  let some fields := (line.splitOn " ").mapM String.toNat?
    | throw <| IO.userError s!"invalid decimal fields at {key}"
  let ranks := (fields.drop 3).take (rows * cols)
  unless fields.take 3 == key && ranks.length == rows * cols do
    throw <| IO.userError s!"missing or out-of-order grid {key}"
  for r in ranks do
    unless (ranks.filter (fun x => decide (x < r))).length == r do
      throw <| IO.userError s!"inconsistent ranks at {key}"
  let grid : Grid := fun i j => ranks[i * cols + j]!
  if key == [4, 4, 320] then
    unless grid 2 2 == grid 2 1 && grid 2 2 == grid 1 2 do
      throw <| IO.userError "missing three-way tie at (1,1)"
  let expected := observation (runWalk grid a b (a + b) 0 0)
  let actual := fields.drop (3 + rows * cols)
  let check : IO Unit := do
    if let some k := firstDiff expected actual then
      throw <| IO.userError s!"grid {key}, field {k}: Lean {expected}, Rust {actual}"
  check
  -- The tie mutant preserves both the endpoint and length. The stop mutant
  -- changes both. Each observation includes internally consistent metadata.
  let control : Option (Nat × List (Nat × Nat)) := match key with
    | [4, 4, 320] => some (8, [(0, 0), (1, 1), (2, 1), (3, 2)])
    | [1, 2, 0] => some (0, [(0, 0), (0, 1)])
    | _ => none
  if let some (index, mutant) := control then
    unless firstDiff expected (observation mutant) == some index do
      throw <| IO.userError s!"wrong mutation result at {key}"
    check

def main (args : List String) : IO Unit := do
  let [file] := args | throw <| IO.userError "usage: WalkBridge.lean WALKS.txt"
  let lines ← IO.FS.lines file
  unless lines.size == 689 do
    throw <| IO.userError s!"expected 689 grids, got {lines.size}"
  let mut count := 0
  for a in [:4] do
    for b in [:4] do
      for bits in [:(2 ^ (a * b))] do
        checkRow a b bits lines[count]!
        count := count + 1
  unless count == lines.size do
    throw <| IO.userError "incomplete enumeration"
  IO.println s!"{count} ranked Rust grids agree with runWalk. Tie and stop controls rejected and restored."
