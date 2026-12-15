"""Check a single Lean 4.36 paranoid Comparator run, separately from lake check."""

from collections import Counter
from pathlib import Path
import sys


KERNELS = ("Lean default", "Lean paranoid", "lean4lean", "nanoda", "con-leche", "con-ron")
EXPECTED = {f"{name} kernel accepts the solution" for name in KERNELS}
EXPECTED.add("Your solution is okay!")


def check(lines):
    verdicts = Counter(
        line for line in lines
        if "kernel accepts" in line or "kernel rejected" in line
        or "Error while interacting with" in line or "Your solution is okay!" in line
    )
    if verdicts != Counter(EXPECTED):
        raise ValueError(f"incomplete or conflicting Comparator results: {verdicts}")


def main(path):
    lines = path.read_text().splitlines()
    check(lines)
    # Remove each receipt separately from the real log. A duplicate or an
    # explicit rejection alongside the success lines must also fail.
    for receipt in sorted(EXPECTED):
        altered = lines.copy()
        altered.remove(receipt)
        require_rejection(altered)
    require_rejection(lines + ["nanoda kernel accepts the solution"])
    require_rejection(lines + ["nanoda kernel rejected the solution"])
    check(lines)


def require_rejection(lines):
    try:
        check(lines)
    except ValueError:
        return
    raise ValueError("accepted a damaged Comparator log")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
