"""Challenge Torch alignment with a private Google --near-tie observation."""

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from unittest.mock import patch


def read_case(raw):
    """Read the native rows checked by fixtures/alignment/trace.py."""
    rows = [json.loads(line) for line in raw.splitlines()]
    layout = [("border", 6)] + [("cost", 10)] * 4 + [("walk", 9)] * 2
    layout += [("window", 13), ("terms", 8), ("sum", 3)] * 3
    for row, (tag, size) in zip(rows, layout, strict=True):
        if not isinstance(row, list) or len(row) != size or row[0] != tag or not all(
            type(x) in (int, float) and math.isfinite(x) for x in row[1:]
        ):
            raise ValueError(f"invalid native {tag} row")
    if rows[0][1:] != [0] + [sys.float_info.max] * 4:
        raise ValueError("wrong native border")
    # The pinned one-band probe supplies zeros at the uncharged origin.
    a = [0, rows[1][3], rows[3][3]]
    b = [0, rows[1][4], rows[2][4]]
    if a != [0, 1, 2**-56] or b != [0, 0, 1]:
        raise ValueError("wrong native near-tie inputs")
    grid = [rows[0][1:4], [rows[0][4]], [rows[0][5]]]
    for cell, (i, j) in zip(rows[1:5], ((1, 1), (1, 2), (2, 1), (2, 2)), strict=True):
        if cell[1:5] != [i, j, a[i], b[j]]:
            raise ValueError("wrong native cell order or operands")
        grid[i].append(cell[-1])

    path = [rows[5][1:3], rows[5][6:8], rows[6][6:8]]
    if (
        any(type(x) is not int for pair in path for x in pair)
        or path != [[0, 0], [1, 1], [1, 2]] or rows[6][1:3] != path[1]
        or rows[5][3:6] != [grid[1][1], grid[1][0], grid[0][1]]
        or rows[5][8] != sys.float_info.max
    ):
        raise ValueError("expected the original native route")
    for k, (i, j) in enumerate(path):
        if rows[7 + 3 * k][1:8] != [k, i, j, 1, 1, a[i], b[j]]:
            raise ValueError("native NSIM did not consume the recorded route")
    diagonal, down, right = rows[6][3:6]
    if (
        [diagonal, down, right] != [grid[2][2], grid[2][1], grid[1][2]]
        or not right < down < diagonal or rows[6][8] != down - right
        or struct.pack("<f", down) != struct.pack("<f", right)
    ):
        raise ValueError("expected a native axial win lost on binary32 rounding")
    return a, b, path, grid


def first_difference(expected, observed):
    if len(expected) != len(observed):
        raise ValueError("wrong path length")
    for index, (want, got) in enumerate(zip(expected, observed, strict=True)):
        if want != got:
            return index, want, got
    return None


def observe(a, b):
    import torch
    from torchzimtohrli import _alignment as alignment

    if a.is_cuda:
        # A one-band call silently uses rolling alignment. Require the real
        # fused dispatch and audit the very grid passed to the kernel.
        with patch.object(alignment, "_cuda_walk", wraps=alignment._cuda_walk) as walk:
            paths, lengths = alignment.align(a, b, fused=True)
        walk.assert_called_once()
        audit_paths, audit_lengths, costs = alignment._cuda_walk(walk.call_args.args[0], audit=True)
    else:
        paths, lengths = alignment.align(a, b)
        trace = alignment.alignment_trace(a, b)
        audit_paths, audit_lengths, costs = trace.paths, trace.lengths, trace.costs
    if (
        costs.dtype != torch.float64 or costs.device != a.device or costs.shape != (1, 3, 3)
        or paths.device != a.device or paths.dtype != torch.long or paths.shape != (1, 5, 2)
        or lengths.device != a.device or lengths.dtype != torch.long or lengths.tolist() != [3]
        or not torch.equal(audit_paths, paths) or not torch.equal(audit_lengths, lengths)
    ):
        raise ValueError("unexpected alignment extent, device, dtype or audit replay")
    return paths[0, :3].tolist(), costs[0].tolist()


def challenge(raw, device):
    import torch

    a, b, expected, grid = read_case(raw)
    frames = torch.zeros((2, 3, 128), device=device, dtype=torch.float32)
    frames[:, :, 0] = torch.tensor([a, b], device=device, dtype=torch.float32)
    ref, est = frames.split(1)

    def baseline():
        path, costs = observe(ref, est)
        if difference := first_difference(expected, path):
            raise ValueError(f"native path mismatch at (index, expected, observed) {difference}")
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                if costs[i][j] != value:
                    raise ValueError(f"prefix ({i},{j}): expected {value}, got {costs[i][j]}")

    baseline()
    # A half-precision round trip erases just the last reference value.
    # This leaves the two axial prefixes equal, so the other axis wins.
    changed, costs = observe(ref.half().float(), est)
    if first_difference(expected, changed) != (2, [1, 2], [2, 1]):
        raise ValueError("missed the expected first change at path index 2")
    tied = [row.copy() for row in grid]
    tied[2][1] = grid[1][2]
    if costs != tied:
        raise ValueError("expected only the reference-only prefix to change")
    baseline()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    challenge(raw, args.device)
    print(
        f"Native near-tie {args.device} path, prefixes, control and restoration passed",
        hashlib.sha256(raw).hexdigest(),
    )
