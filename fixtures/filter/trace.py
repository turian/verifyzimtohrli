"""Trace the pinned Google drive and compare against unmodified analyzers."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SOURCE = "83ece07c8702ca7a0fe9f645a46a4d86953a107d91812eb52183a277299a698d"
HEADER = "a8f52791a5ec89e505605f3eecd8e89d91ebe50260f42609e23732d477955814"
FIELDS = [
    "sample",
    "first",
    "last",
    "reso_fir",
    "linear_fir",
    "x_before",
    "y_before",
    "x_after",
    "y_after",
    "drive",
    "weight",
]

# Adapted from Zimtohrli, Copyright 2025 The Zimtohrli Authors, Apache-2.0.
# Split the expression into its existing binary32 operands and record them.
ORIGINAL = """    rotators_.IncrementAndAccumulate(
        resonator_.Update(Dot32(in, &reso_kernel[0])) +
            Dot32(in, &linear_kernel[0]),"""
OBSERVED = """    const float x = resonator_.acc0, y = resonator_.acc1;
    const float u = Dot32(in, &reso_kernel[0]);
    const float v = Dot32(in, &linear_kernel[0]);
    const float returned = resonator_.Update(u);
    const float drive = std::getenv("V07_DROP_LINEAR") ? returned : returned + v;
    const float row[] = {float(num_steps_ * downsample_ + dix_), in[0], in[31],
                         u, v, x, y, resonator_.acc0, resonator_.acc1, drive, weight};
    std::cerr.write(reinterpret_cast<const char*>(row), sizeof(row));
    rotators_.IncrementAndAccumulate(drive,"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def instrument(source, target):
    raw = source.read_bytes()
    if digest(raw) != SOURCE or raw.count(ORIGINAL.encode()) != 1:
        raise ValueError("V07: changed Google analyzer")
    target.write_bytes(raw.replace(ORIGINAL.encode(), OBSERVED.encode()))


def run(executable, samples, *, split=False, perturb=False):
    command = ["/tmp/filter-" + executable]
    if split:
        command.append("--split")
    env = os.environ.copy()
    env.pop("V07_DROP_LINEAR", None)
    if perturb:
        env["V07_DROP_LINEAR"] = "1"
    result = subprocess.run(
        command, input=samples, capture_output=True, check=True, env=env
    )
    return result.stdout, result.stderr


def validate(np, name, signal, raw, kernels):
    if len(raw) != signal.size * len(FIELDS) * 4:
        raise ValueError(f"{name}: expected one complete observation per sample")
    rows = np.frombuffer(raw, dtype="<f4").reshape(signal.size, len(FIELDS))
    if not np.isfinite(rows).all():
        raise ValueError(f"{name}: nonfinite observation")
    sample, first, last, u, v, x, y, nx, ny, drive, weight = rows.T
    # Each input has at most one nonzero term per dot product. Hence these
    # predictions are independent of SIMD reduction order on the test cases.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(signal, (0, 31)), 32)
    for field, measured, expected in [
        ("sample", sample, np.arange(signal.size)),
        ("first", first, windows[:, 0]),
        ("last", last, windows[:, -1]),
        ("reso_fir", u, windows @ kernels[0]),
        ("linear_fir", v, windows @ kernels[1]),
        ("x_before", x, np.r_[np.float32(0), nx[:-1]]),
        ("y_before", y, np.r_[np.float32(0), ny[:-1]]),
        (
            "x_after",
            nx,
            np.float32(0.97018703367139569) * x
            + np.float32(-0.02209312182872265) * y
            + u,
        ),
        ("y_after", ny, y + nx),
        ("drive", drive, nx + v),
    ]:
        bad = np.flatnonzero(measured != expected)
        if bad.size:
            i = bad[0]
            raise ValueError(
                f"{name} {field}[{i}]: observed {measured[i]}, expected {expected[i]}"
            )
    if not ((0 < weight) & (weight < 1)).all() or weight[564] != weight[0]:
        raise ValueError(f"{name}: overlap clock did not restart at 564")
    return rows


def check(target):
    sys.path.insert(0, "/stage/google_latest")
    import numpy as np
    import pyohrli

    header = Path("cpp/zimt/zimtohrli.h").read_bytes()
    if digest(header) != HEADER:
        raise ValueError("V07: changed Google header")
    kernels = []
    for field in ("reso_kernel", "linear_kernel"):
        block = (
            header.decode().split(field + "[kKernelSize] = {", 1)[1].split("};", 1)[0]
        )
        kernels.append(np.asarray(re.findall(r"(-?\d+\.\d+)f", block), dtype="<f4"))
    model = pyohrli.Pyohrli()
    cases = []
    control = None
    for name, index, gain in [
        ("silence", 0, 0),
        ("leading", 0, 1),
        ("delayed", 31, 1),
        ("negative", 31, -0.25),
        ("final", 564, 1),
    ]:
        signal = np.zeros(565, dtype="<f4")
        signal[index] = gain
        samples = signal.tobytes()
        frames = model.analyze(signal)
        if frames.shape != (2, 128) or not np.isfinite(frames).all():
            raise ValueError(f"{name}: invalid pristine Python frames")
        expected = frames.tobytes()
        pristine, _ = run("pristine", samples)
        observed, raw = run("observed", samples)
        if pristine != expected or observed != expected:
            raise ValueError(f"{name}: pristine and observed frames differ")
        rows = validate(np, name, signal, raw, kernels)
        split, split_raw = run("observed", samples, split=True)
        if (
            split != expected
            or split_raw != raw
            or run("pristine", samples, split=True)[0] != expected
        ):
            raise ValueError(f"{name}: split changed frames or transitions")
        if name == "delayed":
            altered, altered_raw = run("observed", samples, perturb=True)
            if altered == expected or len(altered) != len(expected):
                raise ValueError(
                    "V07: perturbation did not change the completed frames"
                )
            try:
                validate(np, name, signal, altered_raw, kernels)
            except ValueError as error:
                if not str(error).startswith("delayed drive[0]:"):
                    raise
            else:
                raise ValueError("V07: missing linear path passed")
            control = {
                "case": name,
                "fault": "omit_linear",
                "sample": 0,
                "drive": float(rows[0, FIELDS.index("drive")]),
                "altered_drive": float(
                    np.frombuffer(altered_raw, "<f4")[FIELDS.index("drive")]
                ),
                "altered_frames_sha256": digest(altered),
            }
            if run("observed", samples) != (expected, raw):
                raise ValueError("V07: failure to restore observer")
        cases.append(
            {
                "id": name,
                "impulse": [index, gain],
                "input_sha256": digest(samples),
                "frames_sha256": digest(expected),
                "rows": [
                    [i, *[f"{word:08x}" for word in row[1:]]]
                    for i, row in enumerate(rows.view("<u4"))
                ],
            }
        )
    target.write_text(
        json.dumps(
            {
                "schema": "filter-drive/1",
                "profile": "google_latest",
                "revision": "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94",
                "compiler": subprocess.check_output(
                    ["g++", "-dumpfullversion"], text=True
                ).strip(),
                "cxxflags": os.environ["CXXFLAGS"],
                "control": control,
                "rate": 48000,
                "source_sha256": SOURCE,
                "header_sha256": HEADER,
                "instrumented_sha256": digest(Path("/tmp/filter.cc").read_bytes()),
                "adapter_sha256": digest(Path(__file__).read_bytes()),
                "probe_sha256": digest(
                    Path(__file__).with_name("native.cc").read_bytes()
                ),
                "fields": FIELDS,
                "cases": cases,
            },
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(Path(sys.argv[2]))
    else:
        instrument(Path(sys.argv[1]), Path(sys.argv[2]))
