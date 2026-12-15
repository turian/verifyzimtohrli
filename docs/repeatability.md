# Do native distances repeat in fresh processes?

We compare two synthetic replays of the same staged binaries on one worker.
We run each profile in its own Python process on each replay. After the
[first fixture run](../adapters/reference/README.md#reproduce-on-a-linux-x86-64-build-worker),
we preserve the receipt and start a second container.

```sh
stage="$RUNNER_TEMP/zimt"
python3 -I adapters/reference/test_repeat.py
mv "$stage/fixtures.json" "$stage/first.json"
python3 -I adapters/reference/stage.py "$stage" --replay --fixtures "$RUNNER_TEMP/inputs"
python3 -I adapters/reference/repeat.py "$stage" "$RUNNER_TEMP/inputs"
```

We use the trusted build and smoke records for the execution environment.
We check pins, staged files, loaded paths, controls and both receipt headers.
We reconstruct each channel hash from the [pinned inputs](synthetic.md).
We require all 154 ordered channels in each profile. Google must score all
154. The challenge wheel must score 88 and explicitly exclude the remaining
66 because we cannot guarantee an eight-frame NSIM window. We compare each
profile only with its own previous run.

We require bitwise equality of finite binary32 outputs, including zero signs.
The private `repeat.json` records the input inventory and receipt hashes,
first differing words, changed counts and maximum absolute and ULP differences
with their locations. We count signed zeros as zero ULPs apart and flag a sign
change separately through the bit comparison. Invalid evidence or any changed
word makes the command fail. We log counts, digests and the first affected channel.
We keep individual distances and operands in the private receipts.

## Can a change repeat exactly?

Two runs can repeat the same incorrect output. To detect a change across
jobs, we first pin the [inventory bytes](../fixtures/synthetic/v1.json)
to the [v1 SHA-256](synthetic.md) and check both coverage counts per profile.
Only after both profiles repeat exactly do we print one
`synthetic-scores-v1` digest per profile. We preserve the corresponding
receipt and commit when choosing a baseline. We never derive that baseline
from the candidate.

We hash the compact ASCII JSON array
`["synthetic-scores-v1",inventory_sha256,profile,observations]` with SHA-256,
without whitespace or a final newline. We list observations in inventory
order, then ascending zero-based channel order. Each scored observation is
`[id,channel,"scored",word]`, where the word is the eight lowercase hex
digits of the binary32 bits, most significant first. Each excluded observation
is `[id,channel,"unsupported","cannot ensure eight frames"]`.
We keep machine metadata in the full receipt so the score digest remains
comparable across hosts. The [control](../adapters/reference/test_repeat.py)
changes the same score by one ULP in both runs. The two runs still agree
and the digest changes. A digest alone cannot locate a difference or
reconstruct individual reference outputs.

The [workflow](../.github/workflows/reference.yml) establishes separate runs.
Two copied receipts alone cannot establish process independence. This check
contributes zero real-audio pairs. It leaves compiler, dispatch and thread
variation, intermediate operands and candidate tolerances open under
[V10](https://github.com/turian/verifyzimtohrli/issues/17).
