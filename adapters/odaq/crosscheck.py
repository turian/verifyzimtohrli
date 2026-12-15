"""Check both study summaries against an independent implementation on a private worker."""

import json
import math
import sys
from pathlib import Path


def check(root, pairs, profile, source):
    record = json.loads((root / source).read_bytes())
    summary = json.loads((root / (profile + "-summary.json")).read_bytes())
    distances = {
        row["id"]: math.sqrt(sum(d * d for d in row["distances"]) / 2)
        for row in record["rows"]
    }
    predictions = [distances[p["id"]] for p in pairs]

    from scipy.stats import spearmanr

    rho = spearmanr([p["mos"] for p in pairs], predictions).statistic
    if (
        summary["profile"] != profile or summary["pairs"] != len(distances) or len(distances) != 210
        or not math.isclose(rho, summary["spearman_signed"], rel_tol=0, abs_tol=1e-12)
        or not math.isclose(abs(rho), summary["spearman_abs"], rel_tol=0, abs_tol=1e-12)
    ):
        raise SystemExit(f"{profile} study disagrees with the independent rank calculation")
    print(profile, "210 complete stereo rows, signed and absolute rank checks passed")


if __name__ == "__main__":
    try:
        root = Path(sys.argv[1])
        pairs = json.loads((root / "odaq/manifest.json").read_bytes())["pairs"]
        check(root, pairs, "google", "zimt/odaq.json")
        check(root, pairs, "torch", "torch.json")
    except Exception:
        # The hosted log is public. Exceptions can include stage paths and pair IDs.
        sys.exit("Private ODAQ cross-check failed")
