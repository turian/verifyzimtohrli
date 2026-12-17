"""Insert alignment observers in a separate copy of the exact Google translation unit."""

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

PIN = "83ece07c8702ca7a0fe9f645a46a4d86953a107d91812eb52183a277299a698d"


def instrument(source, target):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("alignment trace: changed Google zimtohrli.cc")
    code = raw.decode()

    def after(anchor, observer, count=1):
        nonlocal code
        if code.count(anchor) != count:
            raise ValueError(f"alignment trace: unexpected occurrences of {anchor!r}")
        code = code.replace(anchor, anchor + "\n" + observer)

    after("#define ZIMTOHRLI_ALIGNMENT_DEFINED", r"""
template <class... Values>
void V09Trace(const char* tag, Values... values) {
  std::cerr.precision(17);
  std::cerr << "[\"" << tag << "\"";
  ((std::cerr << ',' << values), ...);
  std::cerr << "]\n";
}""")
    after("const double max_b = spectrogram_b.max();", """
  const bool peak_pair = spectrogram_a.num_steps == 1 && spectrogram_a.num_dims == 2;
  if (peak_pair) V09Trace("peaks", max_a, max_b);
  if (peak_pair && max_a == 0 && max_b == 0 && std::getenv("V05_ZERO_GAIN")) {
    spectrogram_b.rescale(1.0f);
  }""")
    after("if (max_a != max_b && max_a > 0.0 && max_b > 0.0) {", """
    if (const char* order = std::getenv("V05_FIXED_A"); peak_pair && order) {
      double sum = 0.18 * max_b + 0.82 * max_a;
      if (std::strcmp(order, "fma-a") == 0)
        sum = std::fma(0.82, max_a, 0.18 * max_b);
      if (std::strcmp(order, "fma-b") == 0)
        sum = std::fma(0.18, max_b, 0.82 * max_a);
      const double gain = sum / max_b;
      spectrogram_b.rescale(gain);
      V09Trace("fixed64", gain);
      return;
    }""")
    after("void Spectrogram::rescale(float f) {", """
  if (num_steps == 1 && num_dims == 2) V09Trace("gain", f);""")
    # Mutate only the comparator in separate replays. The finite binary64
    # border exceeds the binary32 range, so never cast it to float.
    strict = "if (cost < min_cost) {"
    if code.count(strict) != 1:
        raise ValueError("alignment trace: expected a single strict successor comparison")
    code = code.replace(strict, """const bool compare32 = narrow &&
          cost <= std::numeric_limits<float>::max() &&
          min_cost <= std::numeric_limits<float>::max();
      if (compare32 ? static_cast<float>(cost) < static_cast<float>(min_cost)
                    : (last_tie ? cost <= min_cost : cost < min_cost)) {""")
    after("namespace zimtohrli {", "extern bool v09_axial, v09_zip_a;")
    after("  auto step_a = [&](size_t step) {", "    if (v09_zip_a) return step;")
    after("CostMatrix cost_matrix(spec_a.num_steps, spec_b.num_steps);", """
  const bool tiny = (spec_a.num_dims == 1 || v09_axial) &&
                    spec_a.num_steps <= 3 && spec_b.num_steps <= 3;
  const bool last_tie = tiny && std::getenv("V09_LAST_TIE") != nullptr;
  const bool narrow = tiny && std::getenv("V09_NARROW") != nullptr;
  if (tiny && spec_a.num_steps == 3 && spec_b.num_steps == 3) {
    V09Trace("border", cost_matrix.get(0,0), cost_matrix.get(0,1),
             cost_matrix.get(0,2), cost_matrix.get(1,0), cost_matrix.get(2,0));
  } else if (tiny) {
    V09Trace("rectangle", spec_a.num_steps, spec_b.num_steps, cost_matrix.get(0,0));
    for (size_t j = 1; j < spec_b.num_steps; ++j)
      V09Trace("edge", 0, j, cost_matrix.get(0,j));
    for (size_t i = 1; i < spec_a.num_steps; ++i)
      V09Trace("edge", i, 0, cost_matrix.get(i,0));
  }""")
    after("cost_matrix.set(spec_a_index, spec_b_index, costmin);", """
      if (tiny) V09Trace("cost", spec_a_index, spec_b_index,
          spec_a[spec_a_index][0], spec_b[spec_b_index][0], cost_at_index,
          sync_cost + kMul00 * cost_at_index, bwd_cost + cost_at_index,
          fwd_cost + cost_at_index, costmin);""")
    after("double min_cost = std::numeric_limits<double>::max();", """
    const auto from = pos;
    std::array<double, 3> inspected{};
    size_t n = 0;""")
    after("double cost = cost_matrix.get(test_pos.first, test_pos.second);", """
      if (tiny) inspected[n++] = cost;""")
    after("    result.push_back(pos);", """
    if (tiny) {
      auto ranked = inspected;
      std::sort(ranked.begin(), ranked.end());
      V09Trace("walk", from.first, from.second, inspected[0], inspected[1],
               inspected[2], pos.first, pos.second, ranked[1] - ranked[0]);
    }""")
    clamp = "hn::IfThenElse(hn::Lt(structure_base, C8), C8, structure_base)"
    if code.count(clamp) != 2:
        raise ValueError("alignment trace: expected full-vector and tail structure floors")
    code = code.replace(clamp, "skip_floor ? structure_base : " + clamp)
    after("double nsim_sum = 0.0;", """
  const bool tiny = num_steps == 3 && (num_channels == 1 || v09_axial);
  const bool skip_floor = tiny && std::getenv("V09_NO_FLOOR") != nullptr;""")
    after("const Vf structure = hn::Pow(df, structure_clamped, P1);", """
      if (tiny && channel_index == 0) {
        V09Trace("window", step_index, step_a(step_index), step_b(step_index),
                 step_window, channel_window,
                 a[step_a(step_index)][0], b[step_b(step_index)][0],
                 hn::GetLane(mean_a_vec), hn::GetLane(mean_b_vec),
                 var_a[step_index][0], var_b[step_index][0], hn::GetLane(cov_vec));
        V09Trace("terms", step_index,
                 hn::GetLane(hn::Add(hn::Add(hn::Abs(mean_a_vec), hn::Abs(mean_b_vec)), C1)),
                 hn::GetLane(intensity), hn::GetLane(hn::MulAdd(std_a_vec, std_b_vec, C3)),
                 hn::GetLane(structure_base), hn::GetLane(structure_clamped),
                 hn::GetLane(structure));
      }""", count=2)
    after("    nsim_sum += hn::ReduceSum(d, hn::Add(nsim_accu1, nsim_accu2));", """
    if (tiny) V09Trace("sum", step_index, nsim_sum);""")
    target.write_text(code)
    print("alignment instrumented source SHA-256", hashlib.sha256(target.read_bytes()).hexdigest())


class WalkMismatch(ValueError):
    def __init__(self, row, index, expected, observed):
        self.row = row
        super().__init__(
            f"alignment trace: unexpected walk coordinate at row {row}, path index {index}: "
            f"expected {expected}, got {observed}"
        )


def check_windows(baseline, shortened, restored):
    # Exact moments for [4,0,0] and [0,4,0] with a fixed divisor of two.
    # The residuals at their own means are [2,-2,0] and [0,2,-2].
    expected = [
        [4, 0, 2, 0, 2, 0, 0],
        [0, 4, 2, 2, 4, 2, -2],
        [0, 0, 0, 2, 2, 4, -2],
    ]
    names = ("A", "B", "mean_A", "mean_B", "var_A", "var_B", "covariance")

    def first_difference(block):
        for i, (row, target) in enumerate(zip(block[::3], expected, strict=True)):
            for name, want, got in zip(names, target, row[6:], strict=True):
                if got != want:
                    return i, name, want, got
        return None

    if difference := first_difference(baseline):
        i, name, want, got = difference
        raise ValueError(f"alignment trace: operand {name}: step {i}, expected {want}, got {got}")

    # C8 and clamp in https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L315-L344
    floor = binary32(0.6325126087671703)
    for i, (window, terms) in enumerate(zip(shortened[::3], baseline[1::3], strict=True)):
        x, y = expected[i][:2]
        for name, want, got in zip(names, (x, y, x, y, 0, 0, 0), window[6:], strict=True):
            if got != want:
                raise ValueError(
                    f"alignment trace: operand {name}: one-step window {i}, expected {want}, got {got}"
                )
        # The covariance of -2 makes covariance + C3 strictly negative.
        ratio, clamped = terms[5:7]
        if (i == 0 and ratio != 1) or (i > 0 and ratio >= 0):
            raise ValueError(f"alignment trace: operand structure_ratio: step {i}, got {ratio}")
        want = 1 if i == 0 else floor
        if clamped != want:
            raise ValueError(
                f"alignment trace: operand structure_clamped: step {i}, expected {want}, got {clamped}"
            )

    if first_difference(shortened) != (0, "mean_A", 2, 4):
        raise ValueError("alignment trace: operand mean_A: shortening must first change mean_A[0] from 2 to 4")
    if baseline != restored:
        raise ValueError("alignment trace: restoring the two-step window changed the trace")


def validate(rows, *, zero_only=False, floor_only=False):
    # Preserve invocation order. The public wrapper repeats the supplied path.
    pos = 0

    def take(name, width):
        nonlocal pos
        if pos >= len(rows):
            raise ValueError(f"alignment trace: missing {name} at row {pos}")
        row = rows[pos]
        pos += 1
        if len(row) != width + 1 or row[0] != name or not all(map(math.isfinite, row[1:])):
            raise ValueError(f"alignment trace: malformed {name} at row {pos - 1}")
        return row[1:]

    m = sys.float_info.max

    def rectangle(height, width):
        # All interior cells cost zero. The first row and column are
        # unreachable except at the origin, so the first move is diagonal.
        if take("rectangle", 3) != [height, width, 0]:
            raise ValueError(f"alignment trace: wrong grid shape or origin at row {pos - 1}")
        for j in range(1, width):
            if take("edge", 3) != [0, j, m]:
                raise ValueError(f"alignment trace: wrong top border at row {pos - 1}")
        for i in range(1, height):
            if take("edge", 3) != [i, 0, m]:
                raise ValueError(f"alignment trace: wrong left border at row {pos - 1}")
        for i in range(1, height):
            for j in range(1, width):
                totals = [0 if i == j else m, m if i == 1 else 0, m if j == 1 else 0]
                if take("cost", 9) != [i, j, 0, 0, 0, *totals, 0]:
                    raise ValueError(f"alignment trace: wrong rectangular cost at cell {(i, j)}")
        if min(height, width) == 2 and take("walk", 8) != [0, 0, 0, m, m, 1, 1, m]:
            raise ValueError(f"alignment trace: wrong first-edge walk at row {pos - 1}")

    def dtw(endpoint, operands=None):
        if take("border", 5) != [0] + [m] * 4:
            raise ValueError("alignment trace: unexpected border")
        if operands is not None:
            # For both tie fixtures the local costs are (q, 0, 0, q).
            a, b = operands
            q = abs(a[1] - b[1])
            d = q * 0.90394786214451761
            totals = ([d, m, m, d], [m, m, d, d], [m, d, m, d], [2 * d, d + q, d + q, 2 * d])
        for i, coord in enumerate(([1, 1], [1, 2], [2, 1], [2, 2])):
            cell = take("cost", 9)
            if cell[:2] != coord:
                raise ValueError("alignment trace: unexpected cost coordinate")
            if operands is not None:
                x, y = a[coord[0]], b[coord[1]]
                # The squared differences here are zero or one, unchanged by the power.
                if cell[2:5] != [x, y, abs(x - y)]:
                    raise ValueError(f"alignment trace: wrong tie operands at row {pos - 1}")
                for field, want, got in zip(
                    ("diagonal", "A-only", "B-only", "prefix"), totals[i], cell[5:], strict=True
                ):
                    if got != want:
                        raise ValueError(
                            f"alignment trace: operand {field}: cell {coord}, expected {want}, got {got}"
                        )
        for index, (origin, target) in enumerate((([0, 0], [1, 1]), ([1, 1], endpoint)), 1):
            step = take("walk", 8)
            if step[:2] != origin:
                raise ValueError(f"alignment trace: wrong walk origin at row {pos - 1}")
            if operands is not None:
                costs = [d, m, m] if index == 1 else [2 * d, d, d]
                if step[2:5] != costs or step[7] != (m if index == 1 else 0):
                    raise ValueError(f"alignment trace: wrong successor costs or gap at row {pos - 1}")
            if step[5:7] != target:
                raise WalkMismatch(pos - 1, index, target, step[5:7])
        return pos - 1

    def nsim(endpoint, width=3):
        start = pos
        for index, coord in enumerate(([0, 0], [1, 1], endpoint)):
            if take("window", 12)[:5] != [index, *coord, width, 1]:
                raise ValueError("alignment trace: unexpected aligned window")
            if take("terms", 7)[0] != index or take("sum", 2)[0] != index:
                raise ValueError("alignment trace: unexpected NSIM order")
        return rows[start:pos]

    if floor_only:
        nsim([2, 2], 2)
        if pos != len(rows):
            raise ValueError("alignment trace: trailing structure-floor observations")
        return

    zeros = [0, 0, 0]
    zero_walk = dtw([2, 2], (zeros, zeros))
    if zero_only:
        for window in nsim([2, 2])[::3]:
            if window[6:] != [0] * 7:
                raise ValueError(f"alignment trace: nonzero sample or moment at step {window[1]}")
        if pos != len(rows):
            raise ValueError("alignment trace: trailing zero-tie observations")
        return zero_walk
    for height, width in ((1, 3), (3, 1), (2, 3), (3, 2)):
        rectangle(height, width)
    supplied = dtw([1, 2])
    nsim([1, 2])
    nsim([2, 2])  # counterfactual
    dtw([1, 2])
    nsim([1, 2])
    early, late = [0, 1, 0], [0, 0, 1]
    first = dtw([2, 1], (early, late))
    second = dtw([2, 1], (late, early))
    baseline = nsim([2, 2], 2)
    shortened = nsim([2, 2], 1)
    restored = nsim([2, 2], 2)
    check_windows(baseline, shortened, restored)
    for tag, *values in peak_predictions()[1]:
        if take(tag, len(values)) != values:
            raise ValueError(f"peak scaling: unexpected {tag} at row {pos - 1}")
    if pos != len(rows):
        raise ValueError("alignment trace: trailing observations")
    return supplied, first, second


def probe(case, *, binary="/tmp/observed", mutation=None, value="1"):
    env = os.environ.copy()
    for flag in ("V09_LAST_TIE", "V09_NARROW", "V09_NO_FLOOR", "V05_FIXED_A", "V05_ZERO_GAIN"):
        env.pop(flag, None)
    if mutation:
        env[mutation] = value
    return subprocess.run([binary, case], env=env, capture_output=True, check=True)


def pristine_control(case):
    pristine = probe(case, binary="/stage/native")
    baseline = probe(case)
    if pristine.stdout != baseline.stdout or pristine.stderr:
        raise ValueError(f"alignment trace: pristine {case} probe differs")
    return baseline


def check_zero_tie():
    baseline = pristine_control("--zero-tie")
    result = json.loads(baseline.stdout)
    if result["path"] != [[0, 0], [1, 1], [2, 2]] or not math.isfinite(result["similarity"]):
        raise ValueError("alignment trace: invalid zero-tie result")
    rows = [json.loads(line) for line in baseline.stderr.splitlines()]
    walk = validate(rows, zero_only=True)

    mutant = probe("--zero-tie", mutation="V09_LAST_TIE")
    altered = [json.loads(line) for line in mutant.stderr.splitlines()]
    try:
        validate(altered, zero_only=True)
    except WalkMismatch as error:
        if error.row != walk:
            raise
        first = str(error)
    else:
        raise ValueError("alignment trace: changing strict tie priority escaped detection")

    # Only the winning pair and its use in the last NSIM window may change.
    # All samples, moments, nonlinear terms and the final score must agree.
    expected = [row.copy() for row in rows]
    expected[walk][6:8] = [1, 2]
    expected[-3][2:4] = [1, 2]
    result["path"][2] = [1, 2]
    if altered != expected or json.loads(mutant.stdout) != result:
        raise ValueError("alignment trace: wrong first difference or side effect of last-tie mutation")
    restored = probe("--zero-tie")
    if restored.stdout != baseline.stdout or restored.stderr != baseline.stderr:
        raise ValueError("alignment trace: restoring strict tie priority changed the result or trace")
    print(first, "(last-tie control, unchanged similarity, restored)")


def binary32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def check_near_tie():
    baseline = pristine_control("--near-tie")
    rows = [json.loads(line) for line in baseline.stderr.splitlines()]
    if len(rows) != 16 or len(rows[3]) != 10 or len(rows[11]) != 8:
        raise ValueError("alignment trace: incomplete near-tie trace")

    # Only (2,1) has a non-integral local cost. Predict its contribution
    # to the stored prefix independently of the native pow implementation.
    x = 2.0**-56
    m, d = sys.float_info.max, 0.90394786214451761
    p = Decimal(binary32(0.32264042946823823))
    q = float(Decimal(x * x) ** p)
    r = d + q
    local = rows[3][5]
    if binary32(local) != binary32(q) or d + local != r:
        raise ValueError(f"alignment trace: wrong near-tie powered delta at (2,1): {local}")
    if not d < r < 2 * d or binary32(d) != binary32(r):
        raise ValueError("alignment trace: expected distinct axial costs that round to the same binary32")

    # The mismatched middle pair contributes the only non-unit intensity.
    c1, c3 = binary32(26.426389124321354), binary32(1.9522719384622791)
    # Means (1, 0) zero the geometric mean. Round the ratio before the power.
    ratio = binary32(c1 / (c1 + 1))
    intensity = binary32(float(Decimal(ratio) ** Decimal(binary32(1.0500187278772866))))
    expected = [
        ["border", 0, m, m, m, m],
        ["cost", 1, 1, 1, 0, 1, d, m, m, d],
        ["cost", 1, 2, 1, 1, 0, m, m, d, d],
        ["cost", 2, 1, x, 0, local, m, r, m, r],
        ["cost", 2, 2, x, 1, 1, 2 * d, d + 1, r + 1, 2 * d],
        ["walk", 0, 0, d, m, m, 1, 1, m],
        ["walk", 1, 1, 2 * d, r, d, 1, 2, r - d],
        ["window", 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        ["terms", 0, c1, 1, c3, 1, 1, 1],
        ["sum", 0, 1],
        ["window", 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0],
        ["terms", 1, c1 + 1, intensity, c3, 1, 1, 1],
        ["sum", 1, 1 + intensity],
        ["window", 2, 1, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        ["terms", 2, c1 + 2, 1, c3, 1, 1, 1],
        ["sum", 2, 2 + intensity],
    ]

    def require_trace(observed):
        for i, (want, got) in enumerate(zip(expected, observed, strict=True)):
            if want != got:
                if i == 6 and want[:6] == got[:6] and want[8:] == got[8:]:
                    raise WalkMismatch(i, 2, want[6:8], got[6:8])
                raise ValueError(f"alignment trace: wrong near-tie {want[0]} at row {i}: {want} != {got}")

    require_trace(rows)
    result = {"path": [[0, 0], [1, 1], [1, 2]], "similarity": binary32((2 + intensity) / 3)}
    if result["similarity"] >= 1 or json.loads(baseline.stdout) != result:
        raise ValueError("alignment trace: wrong near-tie path or similarity")
    mutant = probe("--near-tie", mutation="V09_NARROW")
    altered = [json.loads(line) for line in mutant.stderr.splitlines()]
    try:
        require_trace(altered)
    except WalkMismatch as error:
        first = str(error)
    else:
        raise ValueError("alignment trace: narrowed comparison escaped detection")

    # The new final A sample disappears in the binary32 prefix 1 + x.
    # Its mean is zero and the centered square survives in the variance.
    expected[6][6:8] = [2, 1]
    expected[13] = ["window", 2, 2, 1, 1, 1, x, 0, 0, 0, x * x, 0, 0]
    expected[14][2] = c1
    require_trace(altered)
    result["path"][2] = [2, 1]
    if json.loads(mutant.stdout) != result:
        raise ValueError("alignment trace: expected changed near-tie path with unchanged similarity")
    restored = probe("--near-tie")
    if restored.stdout != baseline.stdout or restored.stderr != baseline.stderr:
        raise ValueError("alignment trace: restoring binary64 comparisons changed the result or trace")
    Path("/stage/near-tie.jsonl").write_bytes(baseline.stderr)
    print(first, "(binary32 comparison, unchanged similarity, restored)")


def fixed_gain64(a, b, order):
    # Represent the binary64 literals exactly. In a fused operation only
    # the other product rounds before we round the sum.
    x, y = Fraction(0.82) * a, Fraction(0.18) * b
    if order != "fma-a":
        x = Fraction(float(x))
    if order != "fma-b":
        y = Fraction(float(y))
    return float(x + y) / b


def peak_predictions(*, fixed_a=False, order="1"):
    # Use independent decimal powers, then round the gain and each product
    # separately to binary32. The second column exposes changes below the peak.
    inputs = (
        (1, 12, 2, 1), (2, 1, 1, 12), (5, 1, 1, 5), (10, 1, 0, 0),
        (0, 0, 10, 1), (0, 0, 0, 0), (10, 1, 5, 1), (100, 1, 1, 1),
        (1, 1, 10, 1),
    )

    def gain(own, other):
        exponent = 0.5828284197882053 if own > other else 0.6310239126768997
        return binary32(float((Decimal(other) / own) ** Decimal(binary32(exponent))))

    pairs, events = [], []
    for a0, a1, b0, b1 in inputs:
        a, b = max(a0, a1), max(b0, b1)
        events.append(["peaks", a, b])
        ga = gb = 1
        if a != b and min(a, b) > 0:
            if fixed_a:
                gb = binary32((18 * b + 82 * a) / (100 * b))
                events.extend((["gain", gb], ["fixed64", fixed_gain64(a, b, order)]))
            else:
                ga, gb = gain(a, b), gain(b, a)
                events.extend((["gain", gb], ["gain", ga]))
        before = [a, b, a0, a1, b0, b1]
        after = list(map(binary32, (a * ga, b * gb, a0 * ga, a1 * ga, b0 * gb, b1 * gb)))
        pairs.append([before, after])
    return pairs, events


def peak_mismatch(pairs, events, *, fixed_a=False, order="1"):
    expected, trace = peak_predictions(fixed_a=fixed_a, order=order)
    for field, want, got in (("event", trace, events), ("pair", expected, pairs)):
        for i, (target, value) in enumerate(zip(want, got, strict=True)):
            if target != value:
                return field, i, target, value


def check_peaks():
    def capture(result):
        return json.loads(result.stdout), [json.loads(line) for line in result.stderr.splitlines()]

    baseline = pristine_control("--peaks")
    pairs, events = capture(baseline)
    if mismatch := peak_mismatch(pairs, events):
        raise ValueError(f"peak scaling: native peak mismatch {mismatch}")
    for before, after in pairs:
        a, b = before[:2]
        if a != b and min(a, b) > 0:
            residual = math.log(after[0] / after[1]) / math.log(a / b)
            if not -1 < residual < -0.18:
                raise ValueError(f"peak scaling: expected log-gap overshoot for peaks {(a, b)}")

    # Fixed A and a multiplicative correction to B close 82% of the linear gap.
    mutant = probe("--peaks", mutation="V05_FIXED_A")
    changed, altered = capture(mutant)
    if mismatch := peak_mismatch(changed, altered, fixed_a=True):
        raise ValueError(f"peak scaling: unexpected fixed-A control {mismatch}")
    # The native code rescales B first. With peaks (12,2), B overtakes A
    # under the two powers but remains below it under this linear reading.
    a, b = pairs[0][1][:2]
    fixed_a, fixed_b = changed[0][1][:2]
    first = peak_mismatch(changed, altered)
    if first != ("event", 1, events[1], altered[1]) or a >= b or fixed_a <= fixed_b:
        raise ValueError("peak scaling: missed first gain or peak-order reversal")
    for order in ("fma-a", "fma-b"):
        fused = probe("--peaks", mutation="V05_FIXED_A", value=order)
        result, calls = capture(fused)
        if mismatch := peak_mismatch(result, calls, fixed_a=True, order=order):
            raise ValueError(f"peak scaling: unexpected {order} control {mismatch}")
        if fused.stdout != mutant.stdout:
            raise ValueError(f"peak scaling: {order} changed a binary32 output")
        # (100,1) distinguishes fusing A and (1,10) distinguishes fusing B.
        if calls == altered:
            raise ValueError(f"peak scaling: no binary64 gain distinguished {order}")

    # A unit gain on silence changes the call trace alone. Reject exactly
    # that extra event even though the two zero arrays stay byte-identical.
    identity = probe("--peaks", mutation="V05_ZERO_GAIN")
    same, extra = capture(identity)
    index = events.index(["peaks", 0, 0]) + 1
    if (
        identity.stdout != baseline.stdout
        or extra != events[:index] + [["gain", 1]] + events[index:]
        or peak_mismatch(same, extra) != ("event", index, events[index], ["gain", 1])
    ):
        raise ValueError("peak scaling: missed the extra zero-pair scaling call")
    restored = probe("--peaks")
    if restored.stdout != baseline.stdout or restored.stderr != baseline.stderr:
        raise ValueError("peak scaling: restoring peak scaling changed the result or trace")
    print("peak scaling: first B gain (Google, fixed A)", events[1][1], altered[1][1], "restored")


def check_floor(rows, similarity, *, skip=False):
    validate(rows, floor_only=True)
    # Each pulse has height 2. Each nonzero centered residual is ±1.
    moments = (
        [2, 0, 1, 0, 0.5, 0, 0],
        [0, 2, 1, 1, 1, 0.5, -0.5],
        [0, 0, 0, 1, 0.5, 1, -0.5],
    )
    c1, c3, floor = map(binary32, (26.426389124321354, 1.9522719384622791, 0.6325126087671703))
    total = 0.0
    for i, expected in enumerate(moments):
        window, terms, running = rows[3 * i : 3 * i + 3]
        if window[6:] != expected:
            raise ValueError(f"alignment trace: wrong half-pulse samples or moments at step {i}")
        # The stddev product is zero, then 1 * sqrt(1/2) in either order.
        divisor = c3 if i == 0 else binary32(c3 + binary32(math.sqrt(0.5)))
        ratio = binary32(binary32(c3 + expected[-1]) / divisor)
        if terms[2] != binary32(c1 + expected[2] + expected[3]) or terms[4] != divisor:
            raise ValueError(f"alignment trace: wrong half-pulse divisor at step {i}")
        if terms[5] != ratio:
            raise ValueError(
                f"alignment trace: operand structure_ratio: step {i}, expected {ratio}, got {terms[5]}"
            )
        want = ratio if skip else max(floor, ratio)
        if terms[6] != want:
            return i, want, terms[6]
        # Single active lane. Both binary32 powers are promoted before multiplication.
        total += terms[3] * terms[7]
        if running[2] != total:
            raise ValueError(f"alignment trace: wrong half-pulse accumulation at step {i}")
    if not 0 < similarity < 1 or binary32(similarity) != binary32(total / 3):
        raise ValueError("alignment trace: wrong half-pulse similarity")


def check_structure_floor():
    baseline = pristine_control("--structure-floor")
    rows = [json.loads(line) for line in baseline.stderr.splitlines()]
    score = json.loads(baseline.stdout)
    if mismatch := check_floor(rows, score):
        i, want, got = mismatch
        raise ValueError(f"alignment trace: operand structure_clamped: step {i}, expected {want}, got {got}")

    mutant = probe("--structure-floor", mutation="V09_NO_FLOOR")
    changed = [json.loads(line) for line in mutant.stderr.splitlines()]
    lower = json.loads(mutant.stdout)
    # The first difference must be the clamp at step 1. At both affected
    # steps everything up to and including the raw ratio must stay equal.
    first = check_floor(changed, lower)
    if first != (1, rows[4][6], rows[4][5]) or changed[:3] != rows[:3]:
        raise ValueError("alignment trace: missed the first structure-floor difference")
    if check_floor(changed, lower, skip=True) or not lower < score:
        raise ValueError("alignment trace: bypassing the floor did not lower similarity as predicted")
    for j in (4, 7):
        if changed[j][:6] != rows[j][:6] or not 0 < changed[j][7] < rows[j][7]:
            raise ValueError(f"alignment trace: unexpected structure response at step {rows[j][1]}")
    restored = probe("--structure-floor")
    if restored.stdout != baseline.stdout or restored.stderr != baseline.stderr:
        raise ValueError("alignment trace: restoring the structure floor changed the result or trace")
    print("alignment trace: structure_clamped (step, expected, observed)", first, "restored")


def axial_mismatch(rows, result, *, zip_a=False):
    # Direct DTW + NSIM and the public Distance call must give the same
    # complete trace. Scaling leaves the zero estimate untouched.
    if len(rows) != 32 or rows[16:] != rows[:16]:
        raise ValueError("alignment trace: incomplete or inconsistent axial replay")
    m, d = sys.float_info.max, 0.90394786214451761
    expected = [
        ["border", 0, m, m, m, m],
        ["cost", 1, 1, 0, 0, 0, 0, m, m, 0],
        ["cost", 1, 2, 0, 0, 0, m, m, 0, 0],
        ["cost", 2, 1, 1, 0, 1, m, 1, m, 1],
        ["cost", 2, 2, 1, 0, 1, d, 1, 2, d],
        ["walk", 0, 0, 0, m, m, 1, 1, m],
        ["walk", 1, 1, d, 1, 0, 1, 2, d],
    ]
    path = [[0, 0], [1, 1], [1, 2]]
    if result["path"] != path or rows[:7] != expected:
        raise ValueError("alignment trace: expected a unique B-only winner at (1,1)")
    for i, pair in enumerate(path):
        window, terms, running = rows[7 + 3 * i : 10 + 3 * i]
        target = [i, i] if zip_a else pair
        if window[:2] != ["window", i] or window[4:6] != [3, 5]:
            raise ValueError(f"alignment trace: wrong axial window at step {i}")
        if window[2:4] != target:
            return i, target, window[2:4]
        # At band 0 a single nonzero sample contributes to a 3x5 window.
        sample = int(zip_a and i == 2)
        mean = binary32(sample / 15)
        delta = binary32(sample - mean)
        variance = binary32(binary32(delta * delta) * binary32(1 / 15))
        if window[6:] != [sample, 0, mean, 0, variance, 0, 0]:
            raise ValueError(f"alignment trace: wrong axial band-0 operands at step {i}")
        if (
            len(terms) != 8 or terms[:2] != ["terms", i]
            or len(running) != 3 or running[:2] != ["sum", i]
            or not all(map(math.isfinite, terms[2:] + running[2:]))
        ):
            raise ValueError(f"alignment trace: missing axial terms at step {i}")
        c1, c3 = binary32(26.426389124321354), binary32(1.9522719384622791)
        if terms[2] != binary32(c1 + mean) or terms[4:] != [c3, 1, 1, 1]:
            raise ValueError(f"alignment trace: wrong axial divisor or structure at step {i}")
        # Exactly five trailing band windows contain band 0. All other
        # terms are one, so this binary64 sum is exact in any order.
        if sample:
            if not 0 < terms[3] < 1 or running[2] != 379 + 5 * terms[3]:
                raise ValueError("alignment trace: expected five reduced intensity terms")
        elif terms[3] != 1 or running[2] != 128 * (i + 1):
            raise ValueError(f"alignment trace: wrong axial intensity or sum at step {i}")
    similarity = binary32(rows[15][2] / 384)
    if result["similarity"] != similarity or result["distance"] != binary32(1 - similarity):
        raise ValueError("alignment trace: axial result differs from the captured sum")


def check_axial():
    baseline = pristine_control("--axial")
    rows = [json.loads(line) for line in baseline.stderr.splitlines()]
    if mismatch := axial_mismatch(rows, json.loads(baseline.stdout)):
        raise ValueError(f"alignment trace: expected repeated A coordinate, got {mismatch}")
    mutant = probe("--zip-a")
    altered = [json.loads(line) for line in mutant.stderr.splitlines()]
    result = json.loads(mutant.stdout)
    first = axial_mismatch(altered, result)
    if first != (2, [1, 2], [2, 2]) or rows[:13] != altered[:13]:
        raise ValueError("alignment trace: missed the first changed NSIM coordinate")
    if axial_mismatch(altered, result, zip_a=True) or result["distance"] <= 0:
        raise ValueError("alignment trace: unexpected zipped NSIM result")
    restored = probe("--axial")
    if restored.stdout != baseline.stdout or restored.stderr != baseline.stderr:
        raise ValueError("alignment trace: restoring repeated A changed the result or trace")
    print("alignment trace: NSIM (step, expected, observed)", first, "restored")


def check(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    supplied, first, second = validate(rows)
    # Alter only the selected pair. Both axial alternatives are structurally
    # valid, so the rejection must identify the first changed choice.
    for row, replacement in ((supplied, [2, 2]), (first, [1, 2]), (second, [1, 2])):
        altered = [entry.copy() for entry in rows]
        altered[row][6:8] = replacement
        try:
            validate(altered)
        except WalkMismatch as error:
            if error.row != row:
                raise
        else:
            raise ValueError(f"alignment trace: undetected walk mutation at row {row}")
    validate(rows)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(Path(sys.argv[2]))
        check_zero_tie()
        check_near_tie()
        check_axial()
        check_structure_floor()
        check_peaks()
    else:
        instrument(Path(sys.argv[1]), Path(sys.argv[2]))
