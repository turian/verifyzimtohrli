"""Check both study summaries against an independent implementation on a private worker."""

import json
import math
import sys
from pathlib import Path

from scipy.stats import spearmanr

root = Path(sys.argv[1])
pairs = json.loads((root / "odaq/manifest.json").read_bytes())["pairs"]
for profile, source in [("google", "zimt/odaq.json"), ("torch", "torch.json")]:
    record = json.loads((root / source).read_bytes())
    summary = json.loads((root / (profile + "-summary.json")).read_bytes())
    distances = {
        row["id"]: math.sqrt(sum(d * d for d in row["distances"]) / 2)
        for row in record["rows"]
    }
    rho = spearmanr([p["mos"] for p in pairs], [distances[p["id"]] for p in pairs]).statistic
    if (
        summary["profile"] != profile or summary["pairs"] != len(distances) or len(distances) != 210
        or not math.isclose(rho, summary["spearman_signed"], rel_tol=0, abs_tol=1e-12)
        or not math.isclose(abs(rho), summary["spearman_abs"], rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError(f"{profile} study disagrees with the independent rank calculation")
    print(profile, "210 complete stereo rows, signed and absolute rank checks passed")
