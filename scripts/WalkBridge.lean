import VerifyZimtohrli

open VerifyZimtohrli

private def observation (path : List (Nat × Nat)) : List Nat :=
  let (i, j) := path.getLast?.getD (0, 0)
  [path.length, i, j] ++ path.flatMap fun p => [p.1, p.2]

private def firstDiff (expected actual : List Nat) : Option Nat :=
  (List.range (max expected.length actual.length)).find? fun k => expected[k]? != actual[k]?

-- The binary64 discount is exactly 2035509627558203 / 2^51.
-- On at most 3 × 3 interior cells a shortest-step path costs at most 3.
-- Each finite predecessor plus a new increment is therefore at most 4,
-- and every multiple of 2^-51 through 4 is exactly representable.
private def predictedRanks (a b bits : Nat) : List Nat :=
  let unit : Nat := 2^51
  let localCost : Grid := fun i j => (bits / 2^((i-1)*b+j-1)) % 2
  let prefixCost := dtwCost localCost 2035509627558203 unit (8*unit)
  let costs := (List.range (a+1)).flatMap fun i =>
    (List.range (b+1)).map (prefixCost i)
  costs.map fun x => (costs.filter fun y => decide (y < x)).length

private inductive Fault where
  | tie
  | stop
  deriving BEq

private structure Mutation where
  fault : Fault
  row : String
  reason : String

private def checkRow (a b bits : Nat) (line : String) : IO (Option Mutation) := do
  let rows := a + 1
  let cols := b + 1
  let key := [rows, cols, bits]
  let some fields := (line.splitOn " ").mapM String.toNat?
    | throw <| IO.userError s!"invalid decimal fields at {key}"
  let received := fields.take 3
  unless received == key do
    throw <| IO.userError s!"expected grid {key}, got {received}"
  let ranks := (fields.drop 3).take (rows * cols)
  unless ranks.length == rows * cols do
    throw <| IO.userError s!"truncated ranks at {key}"
  for r in ranks do
    unless (ranks.filter (fun x => decide (x < r))).length == r do
      throw <| IO.userError s!"inconsistent ranks at {key}"
  let grid : Grid := fun i j => ranks[i * cols + j]!
  -- Only the origin and the a × b interior are cheaper than the sentinel.
  let ordinary := 1 + a * b
  for i in [:rows] do
    for j in [:cols] do
      let border := (i == 0) != (j == 0)
      let r := grid i j
      unless (if border then r == ordinary else decide (r < ordinary)) do
        throw <| IO.userError s!"wrong border rank at {key}, cell ({i},{j}): {r}"
  let predicted := predictedRanks a b bits
  if let some k := firstDiff predicted ranks then
    throw <| IO.userError s!"grid {key}, rank {k}: expected {predicted[k]!}, got {ranks[k]!}"
  if key == [4, 4, 320] then
    unless grid 2 2 == grid 2 1 && grid 2 2 == grid 1 2 do
      throw <| IO.userError "missing three-way tie at (1,1)"
  let expected := observation (runWalk grid a b (a + b) 0 0)
  let actual := fields.drop (3 + rows * cols)
  if let some k := firstDiff expected actual then
    throw <| IO.userError s!"grid {key}, field {k}: Lean {expected}, Rust {actual}"
  -- The tie mutant preserves both the endpoint and length. The stop mutant
  -- changes both. Each observation includes internally consistent metadata.
  let control : Option (Fault × Nat × List (Nat × Nat)) := match key with
    | [4, 4, 320] => some (.tie, 8, [(0, 0), (1, 1), (2, 1), (3, 2)])
    | [1, 2, 0] => some (.stop, 0, [(0, 0), (0, 1)])
    | _ => none
  if let some (fault, index, mutant) := control then
    let changed := observation mutant
    let row := String.intercalate " " ((key ++ ranks ++ changed).map toString)
    return some ⟨fault, row, s!"grid {key}, field {index}: Lean {expected}, Rust {changed}"⟩
  return none

private def readExport (file : System.FilePath) : IO (Array String × List (Nat × Mutation)) := do
  let lines ← IO.FS.lines file
  unless lines.size == 689 do
    throw <| IO.userError s!"expected 689 grids, got {lines.size}"
  let mut count := 0
  let mut changes : List (Nat × Mutation) := []
  for a in [:4] do
    for b in [:4] do
      for bits in [:(2 ^ (a * b))] do
        if let some mutation ← checkRow a b bits lines[count]! then
          changes := (count, mutation) :: changes
        count := count + 1
  unless count == lines.size do
    throw <| IO.userError "incomplete enumeration"
  return (lines, changes)

private def controlCounts (completed : List Fault) : IO (Nat × Nat) := do
  let ties := completed.count .tie
  let stops := completed.count .stop
  unless ties == 1 && stops == 1 do
    throw <| IO.userError s!"expected one tie and one stop control, got {ties} and {stops}"
  return (ties, stops)

private def requireRejection {α : Type} (action : IO α) (reason : String) : IO Unit := do
  match ← action.toBaseIO with
  | .ok _ => throw <| IO.userError s!"expected rejection: {reason}"
  | .error err => unless err.toString == reason do throw err

def main (args : List String) : IO Unit := do
  let [file] := args | throw <| IO.userError "usage: WalkBridge.lean WALKS.txt"
  let (lines, changes) ← readExport file
  let count := lines.size
  let original ← IO.FS.readBinFile file
  let completed ← IO.FS.withTempDir fun dir => do
    let copy := dir / "walks.txt"
    let replayAll (altered : Array String) (reason : String) : IO Unit := do
      IO.FS.writeFile copy (String.intercalate "\n" altered.toList ++ "\n")
      requireRejection (readExport copy) reason
      IO.FS.writeBinFile copy original
      let (restored, _) ← readExport copy
      unless restored == lines do throw <| IO.userError "changed rows after restoration"
    let replay (index : Nat) (row reason : String) : IO Unit :=
      replayAll (lines.set! index row) reason
    -- The second row is the 1 × 2 grid. Ranks [0,0] satisfy the rank-count
    -- rule, so only the independent sentinel guard catches this change.
    let fields := (lines[1]!.splitOn " ").toArray
    let badBorder := String.intercalate " " (fields.set! 4 "0").toList
    replay 1 badBorder s!"wrong border rank at {[1, 2, 0]}, cell (0,1): 0"
    -- Mask 9 is the supplied one-band axial tie. Mask 8 immediately
    -- precedes it and takes exactly the same route on different ranks.
    let mut interior := 0
    let mut axial := 0
    for index in [:lines.size] do
      if lines[index]!.startsWith "4 4 1 " then
        -- The first bit lifts every interior prefix by the same discount.
        -- Rank multiplicities and the entire walk stay valid on mask zero.
        let previous := (lines[index - 1]!.splitOn " ").toArray
        let row := String.intercalate " " (previous.set! 2 "1").toList
        replay index row s!"grid {[4,4,1]}, rank 5: expected 1, got 0"
        interior := interior + 1
      if lines[index]!.startsWith "3 3 9 " then
        let key := [3, 3, 9]
        -- Both rows are intact, so only their order is wrong.
        let swapped := (lines.set! (index - 1) lines[index]!).set! index lines[index - 1]!
        replayAll swapped s!"expected grid {[3, 3, 8]}, got {key}"
        let previous := (lines[index - 1]!.splitOn " ").toArray
        let mislabeled := String.intercalate " " (previous.set! 2 "9").toList
        replay index mislabeled s!"grid {key}, rank 4: expected 1, got 0"
        let ranks := predictedRanks 2 2 9
        let winner := advance 1 1 (changedTie ranks[8]! ranks[7]! ranks[5]!)
        unless winner == (1, 2) do throw <| IO.userError "missing axial tie reversal"
        let expected := observation [(0, 0), (1, 1), (2, 1)]
        let wrong := observation [(0, 0), (1, 1), winner]
        let row := String.intercalate " " ((key ++ ranks ++ wrong).map toString)
        replay index row s!"grid {key}, field 1: Lean {expected}, Rust {wrong}"
        axial := axial + 1
    unless interior == 1 do throw <| IO.userError "missing 4×4 rank control"
    unless axial == 1 do throw <| IO.userError "missing axial control"
    let mut rejected : List Fault := []
    for (index, mutation) in changes do
      replay index mutation.row mutation.reason
      rejected := mutation.fault :: rejected
    return rejected
  let (ties, stops) ← controlCounts completed
  let rejection := "expected one tie and one stop control, got "
  requireRejection (controlCounts (completed.erase .tie)) (rejection ++ "0 and 1")
  requireRejection (controlCounts (completed.erase .stop)) (rejection ++ "1 and 0")
  requireRejection (controlCounts (.tie :: completed)) (rejection ++ "2 and 1")
  requireRejection (controlCounts (.stop :: completed)) (rejection ++ "1 and 2")
  IO.println s!"{count} ranked Rust grids agree with runWalk. Tie and stop controls rejected and restored. tie={ties}, stop={stops}."
