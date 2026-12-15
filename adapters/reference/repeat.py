"""Compare two native synthetic replays against one trusted, sealed stage."""

import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INVENTORY = ROOT / "fixtures/synthetic/v1.json"
INVENTORY_SHA256 = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee"
SCORE_VERSION = "synthetic-scores-v1"
# Native observations recorded in https://github.com/turian/verifyzimtohrli/issues/18
BASELINE_REVISION = "217f45e2ec3a92c26873258f1630d1dab09da94d"
BASELINE_PINS = "7f12c0fd3b9bf14eaaae0ff978efc3b729d3a170fb9456ca1970e4314c42cc9e"
BASELINE_SCORES = {
    "challenge_era": "1e9758ebb25c78dbb0564ee24d1f876c93a8ec5201ea6ab5288542c63a9cbb24",
    "google_latest": "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be",
}
# (scored channels, unsupported channels)
COVERAGE = {"challenge_era": (88, 66), "google_latest": (154, 0)}
PROFILES = tuple(COVERAGE)
CONTROLS = {
    "corrupt": "google: SHA-256",
    "missing": "challenge_era: missing",
    "swapped": "google_latest: SHA-256",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hashed(path, expected_sha256=None):
    """Return the digest of the same bytes that supplied the decoded object."""

    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("duplicate JSON key")
        return data

    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        require(sha256 == expected_sha256, "synthetic-v1 inventory SHA-256")
    return json.loads(raw, object_pairs_hook=unique), sha256


def load(path, expected_sha256=None):
    return load_hashed(path, expected_sha256)[0]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def exact(actual, expected, label):
    # JSON equality distinguishes false from 0, and -0.0 from 0.0.
    def encode(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    require(encode(actual) == encode(expected), label)


def input_channels(case, fixture):
    """Validate the layout as well as the planar bytes before splitting channels."""
    name = case["id"]
    channels, n = case["shape"]
    roles = ("reference", "estimate")
    exact(
        {k: v for k, v in fixture.items() if k not in roles},
        {"recipe": "synthetic-v1/" + name, "sample_rate": 48000, "units": "normalized"},
        name + " input metadata",
    )
    pair = [{"id": name, "channel": i, "samples": n} for i in range(channels)]
    for role in roles:
        array = fixture[role]
        key = role + "_sha256"
        exact(
            {k: v for k, v in array.items() if k != "words"},
            {
                "shape": case["shape"],
                "valid": case["shape"],
                "axes": ["channel", "sample"],
                "origin": [0, 0],
                "dtype": "f32",
                "sha256": case[key],
            },
            f"{name} {role} layout or digest",
        )
        words = array["words"]
        require(
            isinstance(words, list)
            and len(words) == channels * n
            and all(isinstance(w, str) and re.fullmatch("[0-9a-f]{8}", w) for w in words),
            f"{name} {role} words",
        )
        raw = b"".join(struct.pack("<I", int(word, 16)) for word in words)
        require(hashlib.sha256(raw).hexdigest() == case[key], f"{name} {role} bytes")
        for i, row in enumerate(pair):
            row[key] = hashlib.sha256(raw[4 * n * i : 4 * n * (i + 1)]).hexdigest()
    return pair


def inputs(directory):
    inventory = load(INVENTORY, INVENTORY_SHA256)
    require(len(inventory) == len({c["id"] for c in inventory}) == 129, "synthetic-v1 pair count")
    require(
        {p.name for p in directory.iterdir()} == {c["id"] + ".json" for c in inventory},
        "synthetic-v1 files",
    )
    rows = []
    for case in inventory:
        rows.extend(input_channels(case, load(directory / (case["id"] + ".json"))))
    require(len(rows) == 154, "synthetic-v1 channel count")
    return rows


def check_clip_boundaries(observed):
    # Google profile expectations only. The publication leaves this case open.
    expected = {
        "shapes": {"0": [0, 128], "1": [1, 128], "564": [1, 128], "565": [2, 128]},
        "distances": {"0,0": 1.0, "0,1": 1.0, "1,0": 1.0, "1,1": 0.0},
    }
    exact(observed, expected, "Google empty-clip control")


def metadata(stage):
    smoke = load(stage / "smoke.json")
    built = load(stage / "built.json")
    pins, pins_sha256 = load_hashed(HERE / "pins.json")
    exact(built["inputs"], pins, "build inputs")
    exact(built["native"], digest(stage / "native"), "native binary")
    exact(built["google_dispatch"], "Highway static SSE2", "Google dispatch")
    exact(built["challenge_dispatch"], "UNMEASURED", "challenge dispatch")
    require("14.2.0" in built["compiler"], "compiler")
    exact(smoke["negative_controls"], CONTROLS, "negative controls")
    exact(smoke["build"], built, "smoke build")
    exact(smoke["adapter_sha256"], digest(HERE / "observe.py"), "observer")
    exact(smoke["v09_sha256"], digest(stage / "v09.jsonl"), "alignment trace")
    exact(smoke["filter_sha256"], digest(stage / "v07-v08.json"), "filter trace")
    exact(smoke["dispatch_sha256"], digest(stage / "dispatch.json"), "dispatch")
    require(
        smoke["schema"] == "native-smoke-v1"
        and smoke["dtype"] == "f32le"
        and smoke["sample_rate"] == 48000
        and smoke["abi"] == "cpython-313-x86_64-linux-gnu"
        and smoke["python"].startswith("3.13.9 ")
        and smoke["cpu_model"]
        and smoke["os"]
        and smoke["alignment"]["supplied_path"] == [[0, 0], [1, 1], [1, 2]],
        "smoke metadata",
    )
    require(set(smoke["profiles"]) == set(built["files"]) == set(PROFILES), "profile set")
    source = load(ROOT / "provenance/source.json")
    exact(built["files"]["challenge_era"], source["challenge"]["wheel"]["files"], "wheel files")
    exact(
        built["files"]["google_latest"]["pyohrli.py"],
        source["google"]["files"]["cpp/zimt/pyohrli.py"],
        "Google wrapper",
    )
    for profile in PROFILES:
        files = built["files"][profile]
        extension = "_pyohrli.cpython-313-x86_64-linux-gnu.so"
        wrapper = "pyohrli.py" if profile == "google_latest" else "zimtohrli.py"
        require(set(files) == {extension, wrapper}, profile + " file names")
        for name, sha in files.items():
            exact(digest(stage / profile / name), sha, profile + " staged hash")
        loaded = {f"/stage/{profile}/{name}": sha for name, sha in files.items()}
        exact(smoke["profiles"][profile]["loaded"], loaded, profile + " loaded files")
        exact(smoke["profiles"][profile]["numpy"], "2.5.5", profile + " numpy")
        exact(smoke["profiles"][profile]["exit_status"], 0, profile + " exit")
        del smoke["profiles"][profile]["rows"]
    boundaries = smoke["profiles"]["google_latest"].pop("clip_boundaries", None)
    print("Google empty-clip control", json.dumps(boundaries, sort_keys=True))
    check_clip_boundaries(boundaries)
    return smoke, pins_sha256


def word(value, location):
    require(type(value) is float and math.isfinite(value), location + " nonfinite or wrong type")
    packed = struct.pack(">f", value)
    require(struct.unpack(">f", packed)[0] == value, location + " not binary32")
    return int.from_bytes(packed, "big")


def rank(bits):
    return -(bits & 0x7FFFFFFF) if bits >> 31 else bits


def check_coverage(profiles):
    actual = {p: (stats["scored"], stats["unsupported"]) for p, stats in profiles.items()}
    exact(actual, COVERAGE, "synthetic-v1 scored/unsupported counts")


def score_payload(profile, rows):
    """Keep the exact ordered inputs to the profile digest in the private receipt."""
    observations = []
    for row in rows:
        key = [row["id"], row["channel"]]
        if "unsupported" in row:
            observations.append([*key, "unsupported", row["unsupported"]])
        else:
            observations.append([*key, "scored", struct.pack(">f", row["distance"]).hex()])
    return [SCORE_VERSION, INVENTORY_SHA256, profile, observations]


def score_digest(profile, rows):
    payload = score_payload(profile, rows)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


def baseline_scope(report, runner, pins_sha256):
    # metadata() already checks the ABI, compiler, dispatch, libraries and sample format.
    return (
        runner.get("GITHUB_ACTIONS") == "true"
        and runner.get("RUNNER_OS") == "Linux"
        and runner.get("RUNNER_ARCH") == "X64"
        and report["os"].startswith("Linux-")
        and pins_sha256 == BASELINE_PINS
    )


def cross_run(observed, supported, expected=BASELINE_SCORES):
    require(set(observed) == set(expected) == set(PROFILES), "cross-run profiles")
    if not supported:
        return {"status": "UNSUPPORTED", "reason": "outside baseline configuration"}
    changed = [p for p in PROFILES if observed[p] != expected[p]]
    return {"status": "MISMATCH" if changed else "MATCH", "changed_profiles": changed}


def compare(first, second, expected, rows):
    summary = {
        "schema": "native-repeat-v1",
        "profiles": {},
        "first_difference": None,
        "channel_scores": {},
    }
    for run, report in enumerate((first, second), 1):
        headers = {
            **report,
            "profiles": {
                p: {k: v for k, v in record.items() if k != "rows"}
                for p, record in report["profiles"].items()
            },
        }
        exact(headers, expected, f"run {run} metadata")
    for profile in PROFILES:
        runs = [r["profiles"][profile]["rows"] for r in (first, second)]
        require(all(len(run) == len(rows) for run in runs), profile + " channel count")
        stats = {"scored": 0, "unsupported": 0, "changed": 0, "max_abs": 0, "max_ulp": 0}
        summary["profiles"][profile] = stats
        changes = []
        for index, (target, a, b) in enumerate(zip(rows, *runs, strict=True)):
            label = f"{profile} {target['id']} channel {target['channel']}"
            if profile == "challenge_era" and target["samples"] <= 3948:
                for row in (a, b):
                    exact(row, {**target, "unsupported": "cannot ensure eight frames"}, label)
                stats["unsupported"] += 1
                continue
            for row in (a, b):
                exact({k: v for k, v in row.items() if k != "distance"}, target, label)
            x, y = word(a.get("distance"), label), word(b.get("distance"), label)
            stats["scored"] += 1
            if x != y:
                stats["changed"] += 1
                if summary["first_difference"] is None:
                    summary["first_difference"] = [label, f"{x:08x}", f"{y:08x}"]
                absolute = abs(a["distance"] - b["distance"])
                ulp = abs(rank(x) - rank(y))
                changes.append(
                    {"row": index, "second_word": f"{y:08x}", "abs": absolute, "ulp": ulp}
                )
                for key, delta in (("max_abs", absolute), ("max_ulp", ulp)):
                    if delta > stats[key]:
                        stats[key], stats[key + "_at"] = delta, label
        # Index the complete inventory, including unsupported rows. Applying
        # just these substitutions to the first payload reconstructs the second.
        summary["channel_scores"][profile] = {
            "first": score_payload(profile, runs[0]),
            "changes": changes,
        }
    return summary


def main(stage, directory):
    first, second = stage / "first.json", stage / "fixtures.json"
    (stage / "repeat.json").unlink(missing_ok=True)
    require(not first.samefile(second), "same receipt file")
    baseline, first_sha256 = load_hashed(first)
    replay, second_sha256 = load_hashed(second)
    expected, pins_sha256 = metadata(stage)
    result = compare(baseline, replay, expected, inputs(directory))
    check_coverage(result["profiles"])
    result["receipt_sha256"] = [first_sha256, second_sha256]
    result["pins_sha256"] = pins_sha256
    result["inventory_sha256"] = INVENTORY_SHA256
    result["baseline_revision"] = BASELINE_REVISION
    if result["first_difference"] is None:
        result["score_version"] = SCORE_VERSION
        scores = {p: score_digest(p, baseline["profiles"][p]["rows"]) for p in PROFILES}
        for profile, stats in result["profiles"].items():
            stats["score_sha256"] = scores[profile]
        result["cross_run"] = cross_run(scores, baseline_scope(baseline, os.environ, pins_sha256))
    else:
        result["cross_run"] = {"status": "SKIPPED", "reason": "fresh processes differed"}
    status = result["cross_run"]["status"]
    result["result"] = {
        "MATCH": "PASS",
        "MISMATCH": "BLOCKED",
        "UNSUPPORTED": "UNSUPPORTED",
        "SKIPPED": "FAIL",
    }[status]
    return write_result(stage, result)


def write_result(stage, result):
    # Keep all words private, even on a worker with a permissive umask.
    raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii")
    fd = os.open(stage / "repeat.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(raw)
    print("repeat.json SHA-256", digest(stage / "repeat.json"))
    for profile, stats in result["profiles"].items():
        print(
            f"{profile} {stats['scored']} scored, {stats['unsupported']} unsupported, "
            f"{stats['changed']} different"
        )
        if "score_sha256" in stats:
            print(SCORE_VERSION, profile, "SHA-256", stats["score_sha256"])
    if result["first_difference"]:
        print("First changed channel", result["first_difference"][0])
    cross = result["cross_run"]
    print("Native baseline comparison", cross["status"], *cross.get("changed_profiles", []))
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2, "UNSUPPORTED": 2}[result["result"]]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: repeat.py STAGE EXPORTED_FIXTURES")
    try:
        sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
    except (OSError, TypeError, KeyError, ValueError, OverflowError, struct.error) as error:
        detail = error if type(error) is ValueError else type(error).__name__
        sys.exit(f"Invalid repeatability evidence ({detail})")
