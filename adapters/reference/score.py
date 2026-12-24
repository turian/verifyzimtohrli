"""Score supplied mono binary32 pairs with the sealed Pyohrli build, without clipping.

The public Google caller accepts samples outside [-1, 1]. We pass them through so
that the Rust verdict can measure them, and refuse only nonfinite samples.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from observe import WORKER_RLIMIT_AS_BYTES, apply_rlimit_as, load_metric, verified_build


def main(directory, names):
    apply_rlimit_as(WORKER_RLIMIT_AS_BYTES)
    metric, _, np = load_metric("google_latest", verified_build())
    for name in names:
        reference, estimate = (
            np.fromfile(directory / f"{name}.{side}", dtype="<f4")
            for side in ("reference", "estimate")
        )
        if not (np.isfinite(reference).all() and np.isfinite(estimate).all()):
            raise ValueError(f"{name}: nonfinite waveform sample")
        # One line per pair, so a crash still names the last completed case.
        print(name, repr(float(metric.distance(reference, estimate))), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
