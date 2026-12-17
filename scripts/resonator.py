"""Recompute the fixed resonator trajectories directly from the pinned header."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

GOOGLE = json.loads(
    (Path(__file__).resolve().parents[1] / "provenance/source.json").read_bytes()
)["google"]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def word(value):
    return struct.pack(">f", value).hex()


def direct_tap(token):
    """Round a normal FIR literal to 24 significant bits before using float."""
    value = Fraction(token)
    if not Fraction(1, 1 << 126) <= abs(value) < 2:
        raise ValueError("expected a normal tap with magnitude below two")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if abs(value) < Fraction(2) ** exponent:
        exponent -= 1
    step = Fraction(2) ** (exponent - 23)
    return float(round(value / step) * step)  # Fraction rounds ties to even.


def fir_roundoff(limit):
    """32 products and 31 binary additions, in any reduction order."""
    limit = Fraction(limit)
    c = 1 + Fraction(1, 1 << 24)
    # At most 32 roundings on one leaf-to-root path. Each absolute
    # underflow term passes through at most 31 later rounding factors.
    error = (c**32 - 1) * limit + 63 * Fraction(1, 1 << 150) * c**31
    if not 0 <= limit <= limit + error < 1:
        raise ValueError("FIR intermediate range not established")
    return error


def rounding_envelope(a, b, limit, *, input_error=0):
    """Bound the Q-norm error for separate binary32 operations, starting at zero."""
    a, b, limit, input_error = map(Fraction, (a, b, limit, input_error))
    radius, x, y = 9, 10, 61
    decay, gain = Fraction(197, 200), Fraction(3, 20)
    det = -a * b - (1 + b - a) ** 2 / 4
    if not (
        0 < a <= decay**2 and 0 < -b <= gain**2 and det > 0
        and x**2 * det >= -b * radius**2 and y**2 * det >= a * radius**2
        and limit >= 0 and input_error >= 0
    ):
        raise ValueError("invalid resonator norm enclosure")

    def rounding(magnitude):
        if not 0 <= magnitude < 1 << 127:
            raise ValueError("binary32 range not established")
        return magnitude / (1 << 24) + Fraction(1, 1 << 150)

    # Two products, their sum, addition of u, then addition of the computed x.
    limit += input_error  # Magnitude of the rounded input to the recurrence.
    products = a * x - b * y
    eta = rounding(a * x) + rounding(-b * y)
    eta += rounding(products + eta)
    eta += rounding(products + eta + limit)
    zeta = rounding(y + products + limit + eta)
    local = eta + gain * zeta
    if decay * radius + limit + local > radius:
        raise ValueError("rounding exceeds resonator enclosure")
    return (local + input_error) / (1 - decay)


def trajectory(name, a, b, inputs, capture=None):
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
        if capture is not None:
            capture.append([word(x), word(y)])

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


def kernel(text, name):
    block = text.split(name + "[kKernelSize] = {")[1].split("};")[0]
    tokens = re.findall(r"(-?\d+\.\d+)f", block)
    taps = [direct_tap(token) for token in tokens]
    for i, (token, tap) in enumerate(zip(tokens, taps, strict=True)):
        if tap != f32(float(token)):
            raise ValueError(f"binary64 intermediate changes tap {i}")
    return taps


def predictions(header, leading=None):
    if hashlib.sha256(header).hexdigest() != GOOGLE["files"]["cpp/zimt/zimtohrli.h"]:
        raise ValueError("unexpected Google header digest")
    text = header.decode()
    a, b = (f32(float(text.split(f"kMul{i} = ")[1].split(";")[0])) for i in (0, 1))
    taps = kernel(text, "reso_kernel")
    raw = struct.pack("<32f", *taps)
    bound = sum(Fraction(abs(tap)) for tap in taps)
    if rounding_envelope(a, b, bound) >= Fraction(1, 5000):
        raise ValueError("resonator error bound not established")
    if rounding_envelope(a, b, bound, input_error=fir_roundoff(bound)) >= Fraction(1, 5000):
        raise ValueError("FIR and resonator error bound not established")
    impulse = [0.125] + [0.0] * 1023
    return {
        "authority": "predicted",
        "source_revision": GOOGLE["revision"],
        "fir": {
            "taps": len(taps),
            "first_tap_word": word(taps[0]),
            "taps_sha256": hashlib.sha256(raw).hexdigest(),
            "bound_numerator": bound.numerator,
            "bound_denominator": bound.denominator,
        },
        "cases": [
            trajectory("leading", a, b, [taps[0]] + [0.0] * 564, leading),
            trajectory("sustained", a, b, [0.125] * 1024),
            trajectory("alternating", a, b, [0.125, -0.125] * 512),
            trajectory("decay", a, b, [0.125] * 128 + [0.0] * 896),
            trajectory("impulse", a, b, impulse),
            trajectory("unstable", 17 / 16, b, impulse),
        ],
    }


def check_tap_command(header, resonator_digest):
    linear = struct.pack("<32f", *kernel(header.decode(), "linear_kernel"))
    digests = {"reso_fir": resonator_digest, "linear_fir": hashlib.sha256(linear).hexdigest()}
    expected = {
        field: {"count": 32, "direct_sha256": digest, "via_binary64_sha256": digest}
        for field, digest in digests.items()
    }
    probe = Path(__file__).resolve().parents[1] / "fixtures/filter/trace.py"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "zimtohrli.h"
        command = [sys.executable, "-I", "-B", probe, "--taps", path]
        # The constants still parse unchanged. Only the file digest distinguishes this copy.
        path.write_bytes(header + b" ")
        bad = subprocess.run(command, capture_output=True)
        if (
            bad.returncode != 1 or bad.stdout
            or not bad.stderr.rstrip().endswith(b"ValueError: filter trace: changed Google header")
        ):
            raise ValueError("unexpected taps command result for a changed header")
        path.write_bytes(header)
        good = subprocess.run(command, capture_output=True)
        if good.returncode or json.loads(good.stdout) != expected:
            raise ValueError("taps command failed to reproduce both FIR digests")
    return expected


def check_native(stage, predicted, kernels):
    smoke = json.loads((stage / "smoke.json").read_bytes())
    raw = (stage / "v07-v08.json").read_bytes()
    trace = json.loads(raw)
    fields = "sample first last reso_fir linear_fir x_before y_before x_after y_after drive weight"
    if (
        smoke["schema"] != "native-smoke-v1"
        or smoke["filter_sha256"] != hashlib.sha256(raw).hexdigest()
        or smoke["build"]["google_dispatch"] != "Highway static SSE2"
        or trace["schema"] != "filter-drive/1"
        or trace["profile"] != "google_latest"
        or trace["rate"] != 48000
        or trace["revision"] != GOOGLE["revision"]
        or trace["source_sha256"] != GOOGLE["files"]["cpp/zimt/zimtohrli.cc"]
        or trace["header_sha256"] != GOOGLE["files"]["cpp/zimt/zimtohrli.h"]
        or trace["fields"] != fields.split()
    ):
        raise ValueError("native resonator trace provenance")
    (delayed,) = (case for case in trace["cases"] if case["id"] == "delayed")
    rows = delayed["rows"][:32]
    impulse = bytes(31 * 4) + struct.pack("<f", 1.0) + bytes(533 * 4)
    if (
        delayed["impulse"] != [31, 1]
        or delayed["input_sha256"] != hashlib.sha256(impulse).hexdigest()
        or len(rows) != 32
        or any(type(row[0]) is not int or row[0] != i for i, row in enumerate(rows))
    ):
        raise ValueError("native tap impulse or sample order")
    for field, record in kernels.items():
        column = trace["fields"].index(field)
        words = [row[column] for row in reversed(rows)]
        if not all(re.fullmatch("[0-9a-f]{8}", value) for value in words):
            raise ValueError(f"native {field} tap word encoding")
        raw = struct.pack("<32I", *(int(value, 16) for value in words))
        digest = hashlib.sha256(raw).hexdigest()
        if digest != record["direct_sha256"] or trace["fir"][field] != {
            **record, "observed_sha256": digest
        }:
            raise ValueError(f"native {field} tap digest mismatch")
    (leading,) = (case for case in trace["cases"] if case["id"] == "leading")
    impulse = struct.pack("<f", 1.0) + bytes(564 * 4)
    if (
        leading["impulse"] != [0, 1]
        or leading["input_sha256"] != hashlib.sha256(impulse).hexdigest()
    ):
        raise ValueError("native leading impulse")

    def first_difference():
        for i, row, state in zip(range(565), leading["rows"], predicted, strict=True):
            if len(row) != len(trace["fields"]) or type(row[0]) is not int or row[0] != i:
                raise ValueError("native resonator sample order")
            for j, expected in enumerate(state, start=7):
                if row[j] != expected:
                    return {
                        "sample": i,
                        "field": trace["fields"][j],
                        "expected": expected,
                        "observed": row[j],
                    }
        return None

    if fault := first_difference():
        # Keep operand words private, even when the runner logs the exception.
        witness = {
            "filter_sha256": smoke["filter_sha256"],
            "revision": trace["revision"],
            "case": leading["id"],
            "input_sha256": leading["input_sha256"],
            **fault,
        }
        with tempfile.NamedTemporaryFile(
            mode="w", dir=stage, prefix="resonator-difference-", suffix=".json", delete=False
        ) as output:
            json.dump(witness, output)
        raise ValueError(
            f"native resonator mismatch at leading sample {fault['sample']} ({fault['field']})"
        )
    # Distinguish a truncated comparison that misses the last physical sample.
    last = leading["rows"][-1]
    saved = last[8]
    last[8] = f"{int(saved, 16) ^ 1:08x}"
    if first_difference() != {
        "sample": 564, "field": "y_after", "expected": saved, "observed": last[8]
    }:
        raise ValueError("missed changed last resonator state")
    last[8] = saved
    if first_difference() is not None:
        raise ValueError("failed to restore leading impulse")


def fir_evidence(record):
    fields = record.copy()
    n, d = fields.pop("bound_numerator"), fields.pop("bound_denominator")
    if type(n) is not int or type(d) is not int or d <= 0:
        raise ValueError("invalid FIR fraction")
    return fields, Fraction(n, d)


def check(report, expected):
    if fir_evidence(report["fir"]) != fir_evidence(expected["fir"]):
        raise ValueError("resonator mismatch in fir")
    for field in ("authority", "source_revision"):
        if report[field] != expected[field]:
            raise ValueError(f"resonator mismatch in {field}")
    for case, prediction in zip(report["cases"], expected["cases"], strict=True):
        for field, value in prediction.items():
            if case[field] != value:
                raise ValueError(f"{prediction['id']} mismatch in {field}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path, help="pinned cpp/zimt/zimtohrli.h")
    parser.add_argument("--stage", type=Path, help="also check both staged FIRs and leading states")
    parser.add_argument(
        "--check", action="store_true", help="compare the Rust report on stdin"
    )
    args = parser.parse_args()
    leading = []
    header = args.header.read_bytes()
    expected = predictions(header, leading)
    if args.stage:
        kernels = check_tap_command(header, expected["fir"]["taps_sha256"])
        check_native(args.stage, leading, kernels)
    if args.check:
        check(json.load(sys.stdin), expected)
    else:
        print(json.dumps(expected, indent=2, allow_nan=False))
