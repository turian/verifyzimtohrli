# Timing Google CPU and PyTorch on the same inputs

We time a batch of 14 stereo pairs, each eight seconds at 48 kHz. The
[measurement script](https://github.com/turian/torchzimtohrli/blob/5fd588f44533256b16a28928c00f890d60b30374/benchmarks/measure.py)
generates the same `zim-bench-v1` controls in each process. These inputs
contribute zero licensed benchmark pairs. We use separate inputs for
[regression checks](controls.md) and [whole ODAQ listening trials](odaq.md).

On one logical CPU, the portable C++ build scored 71.9 seconds of audio per wall
second on a two-second input, within 3% of the approximate 70× in Google’s README.
On the matched batch of 14 eight-second stereo pairs, Google’s host-tuned build
took 3.645 s with one worker and 1.098 s with four. The earlier eager Torch
implementation took 85.279 s on one NVIDIA L4, and the
[torchzimtohrli README](https://github.com/turian/torchzimtohrli#how-fast-is-scoring)
reports later fused timings. Each number describes one run on the hardware we
name below.

## What Google reported

[Google’s README](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/README.md#L87)
reports approximately 70 seconds of audio per second on one 2.5 GHz core.
It gives no model or workload for that figure. [Table 2 of the paper](https://arxiv.org/pdf/2509.26133#page=4)
reports 1.01 s ± 11.1 ms and 250.10 MiB for ten seconds via Python on an
Intel Core i9-9900K. That is about 9.9 times real time. We cannot identify
the exact recording, build, channel count or thread settings from the table.
These are separate published observations.

## Time the C++ workload

Our [C++ timer](../scripts/profile_google.cc) follows the
[upstream full-pipeline loop](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/distance_benchmark_test.cc#L27-L59).
We create the model and two mono 48 kHz tones at 440 and 445 Hz outside
the timer. We time both analyses and their distance. We require a positive
unchanged distance, separate the first call and warmup, and retain 31 wall
and process CPU durations. We divide two seconds by the median wall time.
The upstream source does not identify this loop as the basis for the
README number. We use the loop as a reproducible comparison.

The [hosted workflow](../.github/workflows/reference.yml) runs
`target/debug/profile_reference "$STAGE"` on a completed native stage.
We link against the portable build’s objects in the pinned offline image
and select one available logical CPU. Elapsed time has no pass threshold.
For a host build we link the same probe against that build’s objects with
the corresponding flags instead. We keep the two configurations separate.

On two Linux workers the portable medians were 50.14 and 48.61 ms. With
host tuning we measured 24.803 and 24.924 ms (80.6 and 80.2 times real time).
Both virtual CPUs exposed Intel family 6 model 85. GCC 14.2.0 selected
`cascadelake`. Both guests reported about 2.20 GHz. Their physical processor
models and effective frequencies were unavailable. We ran one scoring
thread with four virtual CPUs available on each of these workers. We
did not bind that thread to one CPU for those two runs.

## The same workload on one logical CPU

In a second environment we selected one of two logical CPUs with
`taskset` and timed the same two-second C++ program. The E2B guest
reported Intel Xeon, family 6 model 106 stepping 6, and a 2.60 GHz
snapshot. We could not verify a physical SKU or exclusive access.
We used the same guest for all three builds in the order shown.

| GCC target | Min / median / max wall time (ms) | Median process CPU (ms) | Audio seconds per wall second |
| --- | ---: | ---: | ---: |
| `x86-64` | 26.79 / 27.83 / 31.63 | 27.83 | 71.9 |
| `x86-64-v3` | 18.74 / 20.37 / 30.21 | 20.37 | 98.2 |
| `x86-64-v4` | 25.19 / 25.74 / 41.52 | 25.74 | 77.7 |

All 31 measurements in each build and the two workers above returned
the same distance, 0.000006496906280517578. The portable median is
within 3% of Google’s approximate 70× throughput. This agreement on
one input does not identify their original workload. The builds ran
in a fixed order, so we cannot separate the target effect from changing
host load. We use these numbers to describe one run.

We built static executables with GCC 14.2.0 in a separate Linux builder.
From the pinned Google tree with Highway staged as below, we set
`PROBE` to the absolute path of `scripts/profile_google.cc`. We run
each binary only on a compatible CPU. We check its digest again after
copying it to the timing worker. We pin to one permitted logical CPU,
for example with `taskset -c "$CPU" ./profile-x86-64`.

```bash
set -eu
for target in x86-64 x86-64-v3 x86-64-v4
do
  g++ -O3 -march="$target" -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC \
    -std=c++17 -Icpp -Ithird_party/highway -static -s "$PROBE" \
    cpp/zimt/zimtohrli.cc third_party/highway/hwy/{abort,aligned_allocator,nanobenchmark,per_target,perf_counters,print,profiler,stats,targets,timer}.cc \
    -o "profile-$target"
  sha256sum "profile-$target"
done
```

## Measure CPU frequency when available

We run the [CPU wrapper](../scripts/profile_cpu.rs) on Linux around one
command. For example, once the C++ executable has been built we run

```sh
cargo build --locked --bin profile_cpu
target/debug/profile_cpu -- ./profile_google > samples.json 2> cpu.json
```

We retain the timing program’s stdout. The CPU record goes to stderr.
We distinguish [nominal frequencies and snapshots](https://docs.kernel.org/admin-guide/pm/cpufreq.html)
from an estimate using [perf stat](https://man7.org/linux/man-pages/man1/perf-stat.1.html).
The wrapper keeps child stderr private. If the child fails, we return its
exit code and record it in `CPU_PROFILE`. We run the command directly in
a private workspace for detailed diagnostics.

We divide counted cycles by scheduled task time across the entire invocation,
including staging and inherited workers. Missing access, unsupported events
or partial counter coverage leave the estimate unmeasured. A virtual CPU
model, affinity mask and clock snapshot cannot establish hardware exclusivity
or a sustained physical frequency. We make no GHz-based correction.

## Identify the CPU build

We use Google’s unmodified [C++ binding](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
and [Highway](https://github.com/google/highway/tree/7fff3c667fb62475cdfb2b6c441452c8223c1a67).
We verify both archives against the [download lock](../adapters/reference/pins.json).
With GCC 14.2.0 we use two distinct builds.

| Build | `CXXFLAGS` |
| --- | --- |
| Portable x86-64 | `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC` |
| Worker CPU | `-O3 -march=native -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC` |

Our [reference build](../adapters/reference/README.md) uses CPython 3.13.9.
We [check static SSE2](dispatch.md) in its preprocessed scoring object and
verify the linked extension. To time that build, we start in the verifier
checkout on a compatible Linux x86-64 worker with the trusted stage at
`STAGE`. We read the extension digest from the sealed build receipt.

```sh
set -eu
umask 077
python3 -I adapters/reference/dispatch.py --check "$STAGE"
CPU_PYTHON="$STAGE/python/bin/python3.13"
NATIVE="$STAGE/google_latest"
GOOGLE_SHA256=$(jq -er '.files.google_latest["_pyohrli.cpython-313-x86_64-linux-gnu.so"]' "$STAGE/built.json")
```

For a **same-worker comparison** we build both variants separately on the
profiling worker with Debian, CPython 3.13.18, four virtual CPUs, 16 GiB
of host memory and an NVIDIA L4. We use a fresh source tree per variant,
with Highway at `third_party/highway`, and the pinned setuptools, NumPy and
SciPy. In each tree we set `CPU_PYTHON` to that environment’s interpreter,
`NATIVE` to a fresh absolute output directory and `CXXFLAGS` to the row above.
We run `CC=gcc CXX=g++ CXXFLAGS="$CXXFLAGS" "$CPU_PYTHON" setup.py build --build-lib "$NATIVE"`.
We save the compiler version, actual compile command and SHA-256 of the
single `_pyohrli*.so` with each build and use its own digest as
`GOOGLE_SHA256`. The sealed stage’s dispatch check applies only to its
binary. We cannot infer the host build’s vector target from the CPU name.

## Replay one build at a time

We use a fresh private `OUT` directory for each variant and point `TORCH`
at the [harness checkout](https://github.com/turian/torchzimtohrli/tree/5fd588f44533256b16a28928c00f890d60b30374).
We check the script hash before timing. We launch one fresh interpreter
per profile and worker count.

```sh
set -eu
umask 077
measure="$TORCH/benchmarks/measure.py"
echo "ae3ab4acc7eb61809061b7d4f26480455af39dcc25bdea0276b06cea8aa6a404  $measure" | sha256sum -c -
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for workers in 1 4
do
  "$CPU_PYTHON" -I -B "$measure" google --native-dir "$NATIVE" \
    --google-sha256 "$GOOGLE_SHA256" --workers "$workers" --device cpu \
    --case checkpoint --batch 14 --channels 2 --scope host --warmup 1 --repeats 3 \
    > "$OUT/google-$workers.json"
done
```

For the matched CUDA observation we use a separately staged GPU build of
Torch with the candidate installed. We set `GPU_PYTHON` to its interpreter,
record the candidate revision and retain the environment and driver details.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  "$GPU_PYTHON" -I -B "$measure" functional --device cuda \
  --case checkpoint --batch 14 --channels 2 --scope host --warmup 1 --repeats 3 \
  > "$OUT/functional.json"
```

For the [ten-second Python and CUDA trials](https://github.com/turian/torchzimtohrli/issues/89#issuecomment-7731569124)
we used `--case stress --batch 1`, one worker, one or two channels,
one warmup and three repeats. The portable build took 0.305 s mono and
0.603 s stereo. The host build took 0.166 s and 0.336 s. We measured
stereo by scoring the channels separately inside one pair. We exclude file
input, setup and the first invocation. We cannot attribute the gap from
the paper to clock frequency, Python overhead or a single algorithm change.

On [the matched batch](https://github.com/turian/torchzimtohrli/issues/89#issuecomment-7731459786)
we timed Google with host tuning on one and four workers (3.645 s and
1.098 s). At [the measured Torch revision](https://github.com/turian/torchzimtohrli/tree/5fd588f44533256b16a28928c00f890d60b30374)
we timed the same 14 eight-second stereo pairs with the earlier eager implementation on one NVIDIA L4 (85.279 s). See the [later fused timings](https://github.com/turian/torchzimtohrli#how-fast-is-scoring).
The linked run records the input hashes, driver and individual durations.
The [hosted CPU run](https://github.com/turian/verifyzimtohrli/actions/runs/49516954797/job/152446001687)
also measured a median 18.494 ms for the two-second C++ program with the
portable build on one AMD EPYC 9V45 vCPU. The 4.307 GHz reading is a snapshot.
We track [replays on identified hardware](https://github.com/turian/verifyzimtohrli/issues/92).

## Interpret the records

We require `MEASURED` and repeatable channel values. We match the harness,
recipe, shape `[14, 2, 384000]`, sample rate and both SHA-256 values per
pair in reference–estimate order. The inputs are channel-major little-endian
binary32. Google calls `Pyohrli.distance(reference, estimate)` per channel.
Torch calls `zimtohrli(preds=estimate, target=reference, fs=48000)` once.
We compare the raw `[14, 2]` results in pair and channel order, preserving
any differences. Within each CPU build we check that both worker counts
return the same results.

We start and end with data in host memory. The CPU timer includes the
Python binding and, for four workers, process-pool transfers. The CUDA
timer includes both transfers, with synchronization before and after the
call. A separate `--scope resident` run keeps inputs and results on the
GPU during timing. We exclude it from the host comparison.

We retain the first call separately, discard one warmup and report the
median of three further wall times. Input generation, hashing, setup and
file I/O sit outside this interval. Throughput counts each stereo pair
once. Dividing a Google median by the CUDA median describes only that
build, worker count and workload. It establishes neither
[numerical parity](https://github.com/turian/verifyzimtohrli/issues/17)
nor [application throughput](https://github.com/turian/torchzimtohrli/issues/15).
