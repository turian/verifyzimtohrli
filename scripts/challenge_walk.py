"""Compare the installed walk with the validated V09 supplied-frame trace."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch


def read_case(raw):
    # check_near_tie validates all rows before staging the original bytes.
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 16:
        raise ValueError("incomplete near-tie trace")
    border, c11, c12, c21, c22, first, second = rows[:7]
    a = [0, c11[3], c21[3]]
    b = [0, c11[4], c12[4]]
    path = [first[1:3], first[6:8], second[6:8]]
    grid = [border[1:4], [border[4], c11[-1], c12[-1]], [border[5], c21[-1], c22[-1]]]
    if (
        a != [0, 1, 2**-56] or b != [0, 0, 1] or path != [[0, 0], [1, 1], [1, 2]]
        or second[1:3] != path[1] or second[3:6] != [c22[-1], c21[-1], c12[-1]]
        or not c12[-1] < c21[-1] < c22[-1] or second[8] != c21[-1] - c12[-1]
    ):
        raise ValueError("expected the pristine native near tie")
    return a, b, path, grid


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


def check_walk(observation, expected, grid):
    path, costs = observation
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            if costs[i][j] != value:
                raise ValueError(f"prefix ({i},{j}): expected {value}, got {costs[i][j]}")
    for i, (want, got) in enumerate(zip(expected, path, strict=True)):
        if want != got:
            raise ValueError(f"path index {i}: expected {want}, got {got}")


def challenge(raw, device):
    import torch

    a, b, expected, grid = read_case(raw)
    frames = torch.zeros((2, 3, 128), device=device, dtype=torch.float32)
    frames[:, :, 0] = torch.tensor([a, b], device=device, dtype=torch.float32)
    ref, est = frames.split(1)

    check_walk(observe(ref, est), expected, grid)
    # A binary16 round trip erases only 2**-56. The axial prefixes tie,
    # so reference-only wins at the last step.
    tied = [row.copy() for row in grid]
    tied[2][1] = grid[1][2]
    check_walk(observe(ref.half().float(), est), expected[:2] + [[2, 1]], tied)
    check_walk(observe(ref, est), expected, grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    challenge(args.trace.read_bytes(), args.device)
    print("near-tie passed")
