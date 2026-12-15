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

BANDS = 128
BLOCK = 564
PHASOR_FIELDS = [
    "frequency_hz",
    "bandwidth_hz",
    "decay",
    "gain",
    "step_re",
    "step_im",
    "initial_re",
    "initial_im",
    "before_re",
    "before_im",
    "after_re",
    "after_im",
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


INITIAL = "    rot[3][i] = 0.0f;"
CAPTURE_INITIAL = (
    INITIAL
    + """
    const float init[] = {Freq(i), bandwidth, window[i], gain[i], rot[0][i],
                          rot[1][i], rot[2][i], rot[3][i]};
    std::cerr.write(reinterpret_cast<const char*>(init), sizeof(init));"""
)
RENORMALIZE = "  HWY_DYNAMIC_DISPATCH(RenormalizePhasors)(gain, rot);"
CAPTURE_BOUNDARY = (
    """
  const auto record = [&]() {
    for (int j : {2, 3})
      std::cerr.write(reinterpret_cast<const char*>(rot[j]), sizeof(rot[j]));
  };
  record();
  if (!std::getenv("V07_SKIP_RENORM")) {
  """
    + RENORMALIZE
    + """
  }
  record();"""
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def instrument(source, target):
    raw = source.read_bytes()
    if digest(raw) != SOURCE:
        raise ValueError("V07: changed Google analyzer")
    for old, new in [
        (ORIGINAL, OBSERVED),
        (INITIAL, CAPTURE_INITIAL),
        (RENORMALIZE, CAPTURE_BOUNDARY),
    ]:
        if raw.count(old.encode()) != 1:
            raise ValueError("V07: missing or ambiguous observer site")
        raw = raw.replace(old.encode(), new.encode())
    target.write_bytes(raw)


def run(executable, samples, *, split=False, fault=None):
    command = ["/tmp/filter-" + executable]
    if split:
        command.append("--split")
    env = os.environ.copy()
    env.pop("V07_DROP_LINEAR", None)
    env.pop("V07_SKIP_RENORM", None)
    if fault:
        env[fault] = "1"
    result = subprocess.run(
        command, input=samples, capture_output=True, check=True, env=env
    )
    return result.stdout, result.stderr


def unpack(np, raw):
    # Constructor, 564 drive rows, one renormalization, final drive row.
    init_end = 8 * BANDS * 4
    start = init_end + BLOCK * len(FIELDS) * 4
    end = start + 4 * BANDS * 4
    if len(raw) != end + len(FIELDS) * 4:
        raise ValueError("V07: incomplete or extra rotator observations")
    init = np.frombuffer(raw[:init_end], "<f4").reshape(BANDS, 8)
    boundary = np.frombuffer(raw[start:end], "<f4").reshape(4, BANDS)
    return raw[init_end:start] + raw[end:], np.vstack((init.T, boundary))


def phasor_error(np, state, frequencies):
    # Replay the SSE2 path with a separate binary32 rounding at each operation.
    decay, c, s = state[2], state[4], state[5]
    if not (
        np.isfinite(state).all()
        and (state[3] > 0).all()
        and ((decay > 0) & (decay < 1)).all()
    ):
        raise ValueError("V07: invalid rotator parameters or state")
    centers = frequencies[1:-1]
    widths = np.diff(np.sqrt(frequencies[1:] * frequencies[:-1]))
    d = np.float32(1) - decay
    gainer = np.float32(np.sqrt(931912404783.44507 / BLOCK))
    gain = gainer * (d * d * d) * centers / widths
    re, im = gain, np.zeros_like(gain)
    for _ in range(BLOCK):
        re, im = c * re - s * im, c * im + s * re
    scale = gain / np.sqrt(re * re + im * im)
    expected = {
        "frequency_hz": centers,
        "bandwidth_hz": widths,
        "gain": gain,
        "initial_re": gain,
        "initial_im": np.zeros_like(gain),
        "before_re": re,
        "before_im": im,
        "after_re": re * scale,
        "after_im": im * scale,
    }
    for field, want in expected.items():
        actual = state[PHASOR_FIELDS.index(field)]
        bad = np.flatnonzero(actual.view("<u4") != want.view("<u4"))
        if bad.size:
            i = int(bad[0])
            return {
                "field": field,
                "band": i,
                "observed": f"{actual.view('<u4')[i]:08x}",
                "expected": f"{want.view('<u4')[i]:08x}",
            }
    return None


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
    table = header.decode().split("kFreq[130] = {", 1)[1].split("};", 1)[0]
    frequencies = np.fromstring(table.rstrip().rstrip(","), sep=",", dtype="<f4")
    if frequencies.shape != (BANDS + 2,):
        raise ValueError("V07: incomplete frequency table")
    kernels = []
    for field in ("reso_kernel", "linear_kernel"):
        block = (
            header.decode().split(field + "[kKernelSize] = {", 1)[1].split("};", 1)[0]
        )
        kernels.append(np.asarray(re.findall(r"(-?\d+\.\d+)f", block), dtype="<f4"))
    model = pyohrli.Pyohrli()
    cases = []
    control = phasors = renorm_control = None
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
        drive, state = unpack(np, raw)
        rows = validate(np, name, signal, drive, kernels)
        if phasors is None:
            if error := phasor_error(np, state, frequencies):
                raise ValueError(f"{name} phasor mismatch: {error}")
            phasors = state
        elif state.tobytes() != phasors.tobytes():
            raise ValueError(f"{name}: input changed the autonomous phasors")
        split, split_raw = run("observed", samples, split=True)
        if (
            split != expected
            or split_raw != raw
            or run("pristine", samples, split=True)[0] != expected
        ):
            raise ValueError(f"{name}: split changed frames or transitions")
        if name == "delayed":
            altered, altered_raw = run("observed", samples, fault="V07_DROP_LINEAR")
            altered_drive, _ = unpack(np, altered_raw)
            if altered == expected or len(altered) != len(expected):
                raise ValueError(
                    "V07: perturbation did not change the completed frames"
                )
            try:
                validate(np, name, signal, altered_drive, kernels)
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
                    np.frombuffer(altered_drive, "<f4")[FIELDS.index("drive")]
                ),
                "altered_frames_sha256": digest(altered),
            }
            skipped, skipped_raw = run("observed", samples, fault="V07_SKIP_RENORM")
            same_drive, mutant = unpack(np, skipped_raw)
            if (
                skipped != expected
                or same_drive != drive
                or mutant[:-2].tobytes() != state[:-2].tobytes()
                or mutant[-2:].tobytes() != state[-4:-2].tobytes()
            ):
                raise ValueError(
                    "V07: skipped normalization changed unrelated observations"
                )
            error = phasor_error(np, mutant, frequencies)
            if not error or error["field"] not in ("after_re", "after_im"):
                raise ValueError("V07: skipped normalization escaped detection")
            renorm_control = {
                "case": name,
                "fault": "skip_renorm",
                "altered_frames_sha256": digest(skipped),
                **error,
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
                "phasors": {
                    "after_samples": BLOCK,
                    "fields": PHASOR_FIELDS,
                    "bands": [
                        [f"{word:08x}" for word in row] for row in phasors.T.view("<u4")
                    ],
                    "control": renorm_control,
                },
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
