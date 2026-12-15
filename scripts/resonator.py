"""Recompute the fixed resonator trajectories directly from the pinned header."""

import argparse
import hashlib
import json
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def word(value):
    return struct.pack(">f", value).hex()


def trajectory(name, a, b, inputs):
    x = y = older = prev = 0.0
    first = None
    errors = ([], [])
    states = hashlib.sha256()
    for i, u in enumerate(inputs):
        before = (x, y)
        ax, by = f32(a * x), f32(b * y)
        x = f32(f32(ax + by) + u)
        y = f32(y + x)
        states.update(struct.pack("<ff", x, y))

        # This second-order predictor stays in binary64, including its history.
        next_y = (1 + a + b) * prev - a * older + u
        next_x = next_y - prev
        errors[0].append(abs(x - next_x))
        errors[1].append(abs(y - next_y))
        rounded = (f32(next_x), f32(next_y))
        if first is None and rounded != (x, y):
            first = {
                "sample": i,
                "u": word(u),
                "before": list(map(word, before)),
                "after": [word(x), word(y)],
                "scalar_y_history": [prev, older],
                "scalar_rounded": list(map(word, rounded)),
            }
        older, prev = prev, next_y
    raw = struct.pack(f"<{len(inputs)}f", *inputs)
    return {
        "id": name,
        "samples": len(inputs),
        "a_word": word(a),
        "u_sha256": hashlib.sha256(raw).hexdigest(),
        "xy_sha256": states.hexdigest(),
        "final_xy": [word(x), word(y)],
        "first_rounded_difference": first,
        "max_abs_xy": [max(e) for e in errors],
        "worst_sample_xy": [e.index(max(e)) for e in errors],
    }


def predictions(header):
    path = Path(__file__).resolve().parents[1] / "provenance/source.json"
    google = json.loads(path.read_bytes())["google"]
    if hashlib.sha256(header).hexdigest() != google["files"]["cpp/zimt/zimtohrli.h"]:
        raise ValueError("unexpected Google header digest")
    text = header.decode()
    a, b = (f32(float(text.split(f"kMul{i} = ")[1].split(";")[0])) for i in (0, 1))
    block = text.split("reso_kernel[kKernelSize] = {")[1].split("};")[0]
    taps = [f32(float(token)) for token in re.findall(r"(-?\d+\.\d+)f", block)]
    raw = struct.pack("<32f", *taps)
    bound = sum(Fraction(abs(tap)) for tap in taps)
    impulse = [0.125] + [0.0] * 1023
    return {
        "authority": "predicted",
        "source_revision": google["revision"],
        "fir": {
            "taps": len(taps),
            "first_tap_word": word(taps[0]),
            "taps_sha256": hashlib.sha256(raw).hexdigest(),
            "bound_numerator": bound.numerator,
            "bound_denominator": bound.denominator,
        },
        "cases": [
            trajectory("leading", a, b, [taps[0]] + [0.0] * 564),
            trajectory("sustained", a, b, [0.125] * 1024),
            trajectory("alternating", a, b, [0.125, -0.125] * 512),
            trajectory("decay", a, b, [0.125] * 128 + [0.0] * 896),
            trajectory("impulse", a, b, impulse),
            trajectory("unstable", 17 / 16, b, impulse),
        ],
    }


def check(report, expected):
    for field in ("authority", "source_revision", "fir"):
        if report[field] != expected[field]:
            raise ValueError(f"resonator mismatch in {field}")
    for case, prediction in zip(report["cases"], expected["cases"], strict=True):
        for field, value in prediction.items():
            if case[field] != value:
                raise ValueError(f"{prediction['id']} mismatch in {field}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path, help="pinned cpp/zimt/zimtohrli.h")
    parser.add_argument(
        "--check", action="store_true", help="compare the Rust report on stdin"
    )
    args = parser.parse_args()
    expected = predictions(args.header.read_bytes())
    if args.check:
        check(json.load(sys.stdin), expected)
    else:
        print(json.dumps(expected, indent=2, allow_nan=False))
