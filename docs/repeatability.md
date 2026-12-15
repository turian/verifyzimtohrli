# Do native distances repeat in fresh processes?

We compare two synthetic replays of the same staged binaries on one worker.
We run each profile in its own Python process on each replay. After the
[first fixture run](../adapters/reference/README.md#reproduce-on-a-linux-x86-64-build-worker),
we preserve the receipt and start a second container.

```sh
stage="$RUNNER_TEMP/zimt"
mv "$stage/fixtures.json" "$stage/first.json"
python3 -I adapters/reference/stage.py "$stage" --replay --fixtures "$RUNNER_TEMP/inputs"
python3 -I adapters/reference/repeat.py "$stage" "$RUNNER_TEMP/inputs"
python3 -I adapters/reference/test_repeat.py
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
word makes the command fail. Only counts, a digest and the first affected
channel can appear in the normal job log.

The [workflow](../.github/workflows/reference.yml) establishes separate runs.
Two copied receipts alone cannot establish process independence. This check
contributes zero real-audio pairs. It leaves compiler, dispatch and thread
variation, intermediate operands and candidate tolerances open under
[V10](https://github.com/turian/verifyzimtohrli/issues/17).
