# Does the CUDA walk preserve a native near tie?

We use the [Google supplied-frame probe](https://github.com/turian/verifyzimtohrli/blob/f99c52eb94ae66564e3d75ba90e9af37d04b6459/docs/alignment.md#can-rounding-turn-a-unique-winner-into-a-tie).
On the pinned build we first run the existing pristine, instrumented,
narrowed and restored controls. In the same build container we retain
the unmodified observer's separate trace and compare its output with
the pristine executable.

```sh
/tmp/observed --near-tie > /tmp/near-tie.json 2> /stage/near-tie.jsonl
/stage/native --near-tie | cmp - /tmp/near-tie.json
```

We keep the trace private. We check the reader with the staged file,
then run the [challenge](../scripts/challenge_walk.py) with the candidate
installed and the trace mounted read-only. We record the verifier and
candidate revisions, trace digest, Torch version and device with the run.

```sh
python3 -I -B scripts/test_challenge_walk.py "$RUNNER_TEMP/zimt/near-tie.jsonl"
"$VIRTUAL_ENV/bin/python" -I -B /challenge_walk.py /stage/near-tie.jsonl --device cuda
```

We put the native samples in band zero and append 127 zeros to each
frame. This preserves the squared differences and reaches the
[128-band dispatch](https://github.com/turian/torchzimtohrli/blob/7367fba9559cfb59538bbd128e32a015cc91a74c/src/torchzimtohrli/_alignment.py#L208-L223).
We require one actual CUDA walk call, replay its input grid with auditing
enabled and compare all nine binary64 prefixes and the complete route
against the native observations. With `--device cpu` we check the rolling
route and its diagnostic replay separately.

As a sensitivity check we round the reference frames through binary16.
Only $2^{-56}$ changes, to zero. We require the prefix at (2,1) to fall
to the value at (1,2), the last pair to switch from (1,2) to (2,1) and
all other prefixes to stay fixed. We then restore the original inputs.
This input change differs from narrowing the native comparator. We make
no claim about waveform reachability, Torch NSIM or end-to-end scores.
