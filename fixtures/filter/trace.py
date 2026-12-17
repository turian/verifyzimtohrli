"""Trace the pinned Google drive and compare against unmodified analyzers."""

import ctypes
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from fractions import Fraction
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


LOUDNESS = "void LoudnessDb(float* channels) {"
CAPTURE_ENERGY = LOUDNESS + """
  std::cerr.write(reinterpret_cast<const char*>(channels),
                  kNumRotators * sizeof(float));"""
SWAP = "      std::swap(current_frame_energy_, pending_next_frame_energy_);"
CAPTURE_CARRY = """
      if (std::getenv("V07_DROP_CARRY")) {
        std::fill(pending_next_frame_energy_.begin(),
                  pending_next_frame_energy_.end(), 0.0f);
      }
      std::cerr.write(
          reinterpret_cast<const char*>(pending_next_frame_energy_.data()),
          kNumRotators * sizeof(float));
""" + SWAP


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tap_word(token):
    """Round a normal, nonzero FIR decimal directly to nearest binary32, ties to even."""
    x = Fraction(token)
    magnitude = abs(x)
    if not Fraction(1, 1 << 126) <= magnitude < 2:
        raise ValueError("filter trace: outside the FIR coefficient domain")
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Fraction(2) ** exponent:
        exponent -= 1
    significand = round(magnitude * (1 << (23 - exponent)))
    # Include the leading bit in the sum so rounding up can carry into the exponent.
    return ((x < 0) << 31) + ((exponent + 126) << 23) + significand


def via_binary64(token):
    return struct.unpack("<I", struct.pack("<f", float(token)))[0]


def tap_kernels(header):
    if digest(header) != HEADER:
        raise ValueError("filter trace: changed Google header")
    # At 1 + 2^-24 the lower neighbor is even. An increment of 10^-24
    # changes the exact answer but disappears when rounded to binary64.
    for token, direct, indirect in (
        ("1.000000059604644775390625", 0x3F800000, 0x3F800000),
        ("1.000000059604644775390626", 0x3F800001, 0x3F800000),
        ("-1.000000178813934326171875", 0xBF800002, 0xBF800002),
        ("-1.000000178813934326171874", 0xBF800001, 0xBF800002),
        ("0.9999999701976776123046875", 0x3F800000, 0x3F800000),
    ):
        if (tap_word(token), via_binary64(token)) != (direct, indirect):
            raise ValueError("filter trace: failed FIR rounding control")

    expected = {
        "reso_fir": "d195a8464bb8e0ed2d4a6a69ad4506ca869ddda0ce6479cabf6b95d81cd21f4d",
        "linear_fir": "4fcbf95db61ea7e0d053e86e0844e97546eee0ab7b516480122e1d6c91f7bed6",
    }
    kernels, report = {}, {}
    for field, name in (("reso_fir", "reso_kernel"), ("linear_fir", "linear_kernel")):
        block = (
            header.decode().split(name + "[kKernelSize] = {", 1)[1].split("};", 1)[0]
        )
        tokens = re.findall(r"(-?\d+\.\d+)f", block)
        if len(tokens) != 32:
            raise ValueError(f"filter trace: operand {field}: incomplete FIR")
        direct = struct.pack("<32I", *map(tap_word, tokens))
        indirect = struct.pack("<32I", *map(via_binary64, tokens))
        if direct != indirect:
            raise ValueError(f"filter trace: operand {field}: unexpected double rounding")
        if digest(direct) != expected[field]:
            raise ValueError(f"filter trace: operand {field}: changed coefficient digest")
        kernels[field] = direct
        report[field] = {
            "count": len(tokens),
            "direct_sha256": digest(direct),
            "via_binary64_sha256": digest(indirect),
        }
    return kernels, report


def instrument(source, target):
    raw = source.read_bytes()
    if digest(raw) != SOURCE:
        raise ValueError("filter trace: changed Google analyzer")
    for old, new in [
        (ORIGINAL, OBSERVED),
        (INITIAL, CAPTURE_INITIAL),
        (RENORMALIZE, CAPTURE_BOUNDARY),
        (LOUDNESS, CAPTURE_ENERGY),
        (SWAP, CAPTURE_CARRY),
    ]:
        if raw.count(old.encode()) != 1:
            raise ValueError("filter trace: missing or ambiguous observer site")
        raw = raw.replace(old.encode(), new.encode())
    target.write_bytes(raw)


def run(executable, samples, *, split=False, fault=None):
    command = ["/tmp/filter-" + executable]
    if split:
        command.append("--split")
    env = os.environ.copy()
    env.pop("V07_DROP_LINEAR", None)
    env.pop("V07_SKIP_RENORM", None)
    env.pop("V07_DROP_CARRY", None)
    if fault:
        env[fault] = "1"
    result = subprocess.run(
        command, input=samples, capture_output=True, check=True, env=env
    )
    return result.stdout, result.stderr


def unpack(np, raw):
    # After 564 drive rows we see the first emission, its carry and the
    # phasors bracketing renormalization. One drive and the tail emission follow.
    init_end = 8 * BANDS * 4
    start = init_end + BLOCK * len(FIELDS) * 4
    end = start + 6 * BANDS * 4
    tail = end + len(FIELDS) * 4
    if len(raw) != tail + BANDS * 4:
        raise ValueError("filter trace: incomplete or extra rotator observations")
    init = np.frombuffer(raw[:init_end], "<f4").reshape(BANDS, 8)
    block = np.frombuffer(raw[start:end], "<f4").reshape(6, BANDS)
    state = np.vstack((init.T, block[2:]))
    energies = np.vstack((block[0], np.frombuffer(raw[tail:], "<f4")))
    return raw[init_end:start] + raw[end:tail], state, energies, block[1]


def libm_f32(np, function, values):
    # Match the pinned C++ float overloads. Calling the binary64 variants
    # and converting to float can change the last bit.
    libm = ctypes.CDLL("libm.so.6" if sys.platform == "linux" else None)
    fn = getattr(libm, function)
    fn.argtypes = [ctypes.c_float]
    fn.restype = ctypes.c_float
    return np.array([fn(float(x)) for x in values.flat], dtype="<f4").reshape(
        values.shape
    )


def phasor_expectations(np, frequencies):
    # The constructor rounds the power once, after evaluating it in binary64.
    centers = frequencies[1:-1]
    widths = np.diff(np.sqrt(frequencies[1:] * frequencies[:-1]))
    decay = np.array(
        [math.pow(0.9996073584827937, float(w) * 0.73227703638356523) for w in widths],
        dtype="<f4",
    )
    angles = centers * np.float32(math.tau / 48000)
    c = libm_f32(np, "cosf", angles)
    s = -libm_f32(np, "sinf", angles)

    # Replay the SSE2 path with a separate binary32 rounding at each operation.
    d = np.float32(1) - decay
    gainer = np.float32(np.sqrt(931912404783.44507 / BLOCK))
    gain = gainer * (d * d * d) * centers / widths
    re, im = gain, np.zeros_like(gain)
    for _ in range(BLOCK):
        re, im = c * re - s * im, c * im + s * re
    scale = gain / np.sqrt(re * re + im * im)
    return {
        "frequency_hz": centers,
        "bandwidth_hz": widths,
        "decay": decay,
        "gain": gain,
        "step_re": c,
        "step_im": s,
        "initial_re": gain,
        "initial_im": np.zeros_like(gain),
        "before_re": re,
        "before_im": im,
        "after_re": re * scale,
        "after_im": im * scale,
    }


def phasor_error(np, state, expected):
    for field, actual in zip(PHASOR_FIELDS, state, strict=True):
        want = expected[field]
        bad = np.flatnonzero(actual.view("<u4") != want.view("<u4"))
        if bad.size:
            i = int(bad[0])
            return {
                "field": field,
                "band": i,
                "observed": f"{actual.view('<u4')[i]:08x}",
                "expected": f"{want.view('<u4')[i]:08x}",
            }
    if not (
        np.isfinite(state).all()
        and (state[3] > 0).all()
        and ((state[2] > 0) & (state[2] < 1)).all()
    ):
        raise ValueError("filter trace: invalid rotator parameters or state")
    return None


def check_constants(np, state, expected):
    controls = []
    for field in ("decay", "step_re", "step_im"):
        altered = state.copy()
        altered.view("<u4")[PHASOR_FIELDS.index(field), 0] ^= 1
        error = phasor_error(np, altered, expected)
        if not error or error["field"] != field or error["band"] != 0:
            raise ValueError(f"filter trace: operand {field}: missed changed constructor word")
        controls.append(error)
    if phasor_error(np, state, expected):
        raise ValueError("filter trace: failure to restore constructor observations")
    return controls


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
        ("weight", weight, overlap_weights(np)),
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


def overlap_weights(np):
    # The final sample starts a new block at index zero.
    position = np.arange(BLOCK + 1, dtype="<f4") % BLOCK + np.float32(0.5)
    exponent = np.float32(8.0246040186567118) * (
        (np.float32(2) / np.float32(BLOCK)) * position - np.float32(1)
    )
    return np.float32(1) / (np.float32(1) + libm_f32(np, "expf", exponent))


def loudness_parameters(np, source):
    if digest(source) != SOURCE:
        raise ValueError("filter trace: changed loudness source")
    text = source.decode()

    def table(name, count):
        raw = text.split(f"{name}[{count}] = {{", 1)[1].split("};", 1)[0]
        values = np.fromstring(raw.rstrip().rstrip(","), sep=",", dtype="<f4")
        if values.size != count:
            raise ValueError(f"filter trace: incomplete {name} table")
        return values

    slope = table("kBaseNoiseSlope", 32)
    noise = np.empty(BANDS, dtype="<f4")
    noise[0] = float(text.split("kBaseNoise = ", 1)[1].split(";", 1)[0])
    for i in range(1, BANDS):
        noise[i] = noise[i - 1] + slope[(i - 1) // 4]
    return noise, table("kMul", BANDS)


def replay_energy(np, drive, weights, phasors, *, drop_carry=False):
    # One full block and a one-sample tail. Keep the three complex states
    # separate so the new drive cannot affect this sample's squared magnitude.
    if len(drive) != BLOCK + 1:
        raise ValueError("filter trace: operand drive: expected one block and one tail sample")
    first, second, third = np.zeros((3, 2, BANDS), dtype="<f4")
    energy = np.zeros((3, BANDS), dtype="<f4")
    decay = phasors["decay"]
    c, s = phasors["step_re"], phasors["step_im"]
    re, im = phasors["initial_re"], phasors["initial_im"]
    for i, (sample, weight) in enumerate(zip(drive, weights, strict=True)):
        first = first * decay
        second = second * decay + first
        third = third * decay + second
        first[0] += sample * re
        first[1] += sample * im
        squared = third[0] * third[0] + third[1] * third[1]
        step = i // BLOCK
        energy[step] += weight * squared
        energy[step + 1] += (np.float32(1) - weight) * squared
        if i + 1 == BLOCK:
            re, im = phasors["after_re"], phasors["after_im"]
            if drop_carry:
                energy[1].fill(0)
            carry = energy[1].copy()
        else:
            re, im = c * re - s * im, c * im + s * re
    energy[1] += energy[2]  # Flush merges pending energy into the partial frame.
    return energy[:2], carry


def frame_error(np, frames, energy, parameters):
    noise, multiplier = parameters
    predicted = libm_f32(np, "logf", energy + noise) * multiplier
    return word_error(np, frames, predicted)


def word_error(np, frames, predicted):
    bad = np.argwhere(frames.view("<u4") != predicted.view("<u4"))
    if bad.size:
        step, band = map(int, bad[0])
        return {
            "step": step,
            "band": band,
            "observed": f"{frames.view('<u4')[step, band]:08x}",
            "predicted": f"{predicted.view('<u4')[step, band]:08x}",
        }
    return None


def words(values):
    return [[f"{word:08x}" for word in row] for row in values.view("<u4")]


def require_frames(name, actual, expected):
    if actual != expected:
        raise ValueError(f"filter trace: operand frames: {name} frame bytes differ")


def check_tail_reset(np, signal, rows, silence_tail, kernels, prediction, energy):
    # At this boundary both inputs have an all-zero FIR window. Splice in
    # the measured silent transition to reset the resonator alone.
    altered = rows.copy()
    altered[BLOCK] = silence_tail
    x, drive, weight = map(FIELDS.index, ("x_before", "drive", "weight"))
    if altered[BLOCK, drive] == rows[BLOCK, drive]:
        raise ValueError("filter trace: operand drive: reset did not alter the tail")
    replay, _ = replay_energy(np, altered[:, drive], altered[:, weight], prediction)
    if replay.tobytes() != energy.tobytes():
        raise ValueError("filter trace: operand drive: final drive leaked into energy")
    try:
        validate(np, "delayed", signal, altered.tobytes(), kernels)
    except ValueError as error:
        if not str(error).startswith(f"delayed x_before[{BLOCK}]:"):
            raise
    else:
        raise ValueError("filter trace: operand x_before: accepted a boundary reset")
    witness = {
        "case": "delayed",
        "fault": "reset_resonator",
        "sample": BLOCK,
        "field": "x_before",
        "expected": f"{rows.view('<u4')[BLOCK, x]:08x}",
        "observed": f"{altered.view('<u4')[BLOCK, x]:08x}",
        "energy_sha256": digest(replay.tobytes()),
    }
    altered[BLOCK] = rows[BLOCK]
    restored = validate(np, "delayed", signal, altered.tobytes(), kernels)
    if restored.tobytes() != rows.tobytes():
        raise ValueError("filter trace: operand x_before: failed to restore the tail")
    return witness


def check_signed_zero(np, signal, rows, kernels, frames):
    # Change only the sign of the first silent drive sample. The numerical
    # check accepts it while keeping its original bits available to readers.
    altered = rows.copy()
    column = FIELDS.index("drive")
    if altered[0, column] != 0:
        raise ValueError("filter trace: operand drive: expected silence")
    altered.view("<u4")[0, column] ^= 0x80000000
    checked = validate(np, "silence", signal, altered.tobytes(), kernels)
    if checked.tobytes() == rows.tobytes() or checked.tobytes() != altered.tobytes():
        raise ValueError("filter trace: operand drive: lost zero sign")
    altered[0, column] = np.finfo(np.float32).tiny
    try:
        validate(np, "silence", signal, altered.tobytes(), kernels)
    except ValueError as error:
        if not str(error).startswith("silence drive[0]:"):
            raise
    else:
        raise ValueError("filter trace: operand drive: accepted nonzero silence")

    # Use a constructed pair of full frames. Silence may map to nonzero dB.
    pair = frames.copy()
    pair[0, 0] = 0.0
    positive = pair.tobytes()
    pair[0, 0] = -0.0
    try:
        require_frames("zero sign", pair.tobytes(), positive)
    except ValueError:
        pass
    else:
        raise ValueError("filter trace: operand frames: ignored zero sign")
    pair[0, 0] = 0.0
    require_frames("restored", pair.tobytes(), positive)
    validate(np, "silence", signal, rows.tobytes(), kernels)


def check(target):
    sys.path.insert(0, "/stage/google_latest")
    import numpy as np
    import pyohrli

    header = Path("cpp/zimt/zimtohrli.h").read_bytes()
    try:
        tap_kernels(header + b" ")
    except ValueError as error:
        if str(error) != "filter trace: changed Google header":
            raise
    else:
        raise ValueError("filter trace: accepted a changed Google header")
    taps, tap_report = tap_kernels(header)
    kernels = [np.frombuffer(raw, dtype="<f4") for raw in taps.values()]
    table = header.decode().split("kFreq[130] = {", 1)[1].split("};", 1)[0]
    frequencies = np.fromstring(table.rstrip().rstrip(","), sep=",", dtype="<f4")
    if frequencies.shape != (BANDS + 2,):
        raise ValueError("filter trace: incomplete frequency table")
    prediction = phasor_expectations(np, frequencies)
    parameters = loudness_parameters(np, Path("cpp/zimt/zimtohrli.cc").read_bytes())
    model = pyohrli.Pyohrli()
    cases = []
    carry_control = reset_control = native_carry_control = None
    control = phasors = renorm_control = constant_controls = None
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
        require_frames(f"{name} pristine", pristine, expected)
        require_frames(f"{name} observed", observed, expected)
        drive, state, observed_energy, observed_carry = unpack(np, raw)
        rows = validate(np, name, signal, drive, kernels)
        if name == "silence":
            check_signed_zero(np, signal, rows, kernels, frames)
            silence_tail = rows[BLOCK].copy()
        if error := phasor_error(np, state, prediction):
            raise ValueError(
                f"filter trace: operand {error['field']}: {name} phasor mismatch: {error}"
            )
        if phasors is None:
            constant_controls = check_constants(np, state, prediction)
            phasors = state
        elif state.tobytes() != phasors.tobytes():
            raise ValueError(f"{name}: input changed the autonomous phasors")
        inputs = (
            np,
            rows[:, FIELDS.index("drive")],
            rows[:, FIELDS.index("weight")],
            prediction,
        )
        energy, carry = replay_energy(*inputs)
        if error := word_error(np, observed_energy, energy):
            raise ValueError(f"filter trace: operand frames: {name} energy mismatch: {error}")
        if error := word_error(np, observed_carry[None], carry[None]):
            raise ValueError(f"filter trace: operand frames: {name} carry mismatch: {error}")
        if error := frame_error(np, frames, energy, parameters):
            raise ValueError(f"filter trace: operand frames: {name} replay mismatch: {error}")
        split, split_raw = run("observed", samples, split=True)
        if (
            split != expected
            or split_raw != raw
            or run("pristine", samples, split=True)[0] != expected
        ):
            raise ValueError(f"{name}: split changed frames or transitions")
        if name == "delayed":
            for field, raw_taps in taps.items():
                observed_taps = rows[:32, FIELDS.index(field)][::-1].tobytes()
                if observed_taps != raw_taps:
                    raise ValueError(f"filter trace: operand {field}: native tap words differ")
                tap_report[field]["observed_sha256"] = digest(observed_taps)
            swapped = rows.copy()
            swapped[[281, 282], FIELDS.index("weight")] = swapped[
                [282, 281], FIELDS.index("weight")
            ]
            try:
                validate(np, name, signal, swapped.tobytes(), kernels)
            except ValueError as error:
                if not str(error).startswith("delayed weight[281]:"):
                    raise
            else:
                raise ValueError("filter trace: operand weight: swapped midpoint weights passed")
            validate(np, name, signal, drive, kernels)
            reset_control = check_tail_reset(
                np, signal, rows, silence_tail, kernels, prediction, energy
            )
            dropped, cleared = replay_energy(*inputs, drop_carry=True)
            error = frame_error(np, frames, dropped, parameters)
            if not error or error["step"] != 1:
                raise ValueError(
                    "filter trace: operand frames: missing carry was not isolated to the tail"
                )
            carry_control = {"case": name, "fault": "drop_carry", **error}
            if frame_error(np, frames, replay_energy(*inputs)[0], parameters):
                raise ValueError("filter trace: operand frames: failed to restore carry")
            lost, lost_raw = run("observed", samples, fault="V07_DROP_CARRY")
            lost_drive, lost_state, lost_energy, lost_carry = unpack(np, lost_raw)
            lost_frames = np.frombuffer(lost, "<f4").reshape(frames.shape)
            mismatch = word_error(np, lost_carry[None], carry[None])
            changed_energy = word_error(np, lost_energy, energy)
            if (
                not mismatch
                or mismatch["band"] != 0
                or not changed_energy
                or changed_energy["step"] != 1
                or lost_drive != drive
                or lost_state.tobytes() != state.tobytes()
                or lost_carry.tobytes() != cleared.tobytes()
                or lost_energy.tobytes() != dropped.tobytes()
                or frame_error(np, lost_frames, dropped, parameters)
            ):
                raise ValueError("filter trace: operand frames: unexpected native carry effect")
            native_carry_control = {
                "case": name,
                "fault": "drop_carry",
                "field": "observed_carry",
                "energy": changed_energy,
                "altered_frames_sha256": digest(lost),
                **mismatch,
            }
            if run("observed", samples) != (expected, raw):
                raise ValueError("filter trace: operand frames: failed to restore native carry")
            altered, altered_raw = run("observed", samples, fault="V07_DROP_LINEAR")
            altered_drive, *_ = unpack(np, altered_raw)
            if altered == expected or len(altered) != len(expected):
                raise ValueError(
                    "filter trace: perturbation did not change the completed frames"
                )
            try:
                validate(np, name, signal, altered_drive, kernels)
            except ValueError as error:
                if not str(error).startswith("delayed drive[0]:"):
                    raise
            else:
                raise ValueError("filter trace: missing linear path passed")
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
            same_drive, mutant, same_energy, same_carry = unpack(np, skipped_raw)
            if (
                skipped != expected
                or same_energy.tobytes() != observed_energy.tobytes()
                or same_carry.tobytes() != observed_carry.tobytes()
                or same_drive != drive
                or mutant[:-2].tobytes() != state[:-2].tobytes()
                or mutant[-2:].tobytes() != state[-4:-2].tobytes()
            ):
                raise ValueError(
                    "filter trace: skipped normalization changed unrelated observations"
                )
            error = phasor_error(np, mutant, prediction)
            if not error or error["field"] not in ("after_re", "after_im"):
                raise ValueError("filter trace: skipped normalization escaped detection")
            renorm_control = {
                "case": name,
                "fault": "skip_renorm",
                "altered_frames_sha256": digest(skipped),
                **error,
            }
            if run("observed", samples) != (expected, raw):
                raise ValueError("filter trace: failure to restore observer")
        cases.append(
            {
                "id": name,
                "impulse": [index, gain],
                "input_sha256": digest(samples),
                "frames_sha256": digest(expected),
                "observed_frames": words(frames),
                "derived_energy": words(energy),
                "observed_energy": words(observed_energy),
                "observed_carry": words(observed_carry[None])[0],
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
                "carry_control": carry_control,
                "native_carry_control": native_carry_control,
                "reset_control": reset_control,
                "phasors": {
                    "after_samples": BLOCK,
                    "fields": PHASOR_FIELDS,
                    "bands": words(phasors.T),
                    "control": renorm_control,
                    "constant_controls": constant_controls,
                },
                "rate": 48000,
                "source_sha256": SOURCE,
                "header_sha256": HEADER,
                "fir": tap_report,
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
    if sys.argv[1] == "--taps":
        print(json.dumps(tap_kernels(Path(sys.argv[2]).read_bytes())[1], indent=2))
    elif sys.argv[1] == "--check":
        check(Path(sys.argv[2]))
    else:
        instrument(Path(sys.argv[1]), Path(sys.argv[2]))
