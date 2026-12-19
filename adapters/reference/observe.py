"""Private measurements from fresh, isolated Pyohrli processes."""

import hashlib
import importlib
import json
import platform
import re
import resource
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import PINS, check

STAGE = Path("/stage")
MODULES = {"challenge_era": "zimtohrli", "google_latest": "pyohrli"}
EXT = "_pyohrli" + sysconfig.get_config_var("EXT_SUFFIX")
MANIFEST = STAGE / "built.json"
NATIVE_RLIMIT_AS_BYTES = 2 * 1024**3
WORKER_RLIMIT_AS_BYTES = 4 * 1024**3
NATIVE_TIMEOUT_SECS = 60
WORKER_TIMEOUT_SECS = 120
ODAQ_TIMEOUT_SECS = 600


def apply_rlimit_as(limit_bytes):
    if limit_bytes <= 0:
        raise ValueError("RLIMIT_AS limit must be positive")
    if sys.platform != "linux":
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    target_hard = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
    target_soft = (
        min(target_hard, limit_bytes)
        if soft == resource.RLIM_INFINITY
        else min(target_hard, soft, limit_bytes)
    )
    resource.setrlimit(resource.RLIMIT_AS, (target_soft, target_hard))


def rlimit_as_preexec(limit_bytes):
    if limit_bytes <= 0:
        raise ValueError("RLIMIT_AS limit must be positive")
    if sys.platform != "linux":
        return None

    def _apply():
        apply_rlimit_as(limit_bytes)

    return _apply


def check_waveform_preconditions(signal, name, np, *, allow_empty=False):
    """Fail closed before crossing into uninstrumented Google C++ FFI."""
    if signal.ndim != 1:
        raise ValueError(f"{name}: expected 1D waveform")
    if signal.dtype != np.dtype("<f4") and signal.dtype != np.float32:
        raise ValueError(f"{name}: expected binary32 waveform")
    if signal.size == 0:
        if not allow_empty:
            raise ValueError(f"{name}: empty waveform")
        return
    if not bool(np.isfinite(signal).all()):
        raise ValueError(f"{name}: nonfinite waveform sample")
    if float(np.abs(signal).max()) > 1.0:
        raise ValueError(f"{name}: sample outside [-1, 1]")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seal():
    source = json.loads(Path("/source.json").read_text())
    challenge = source["challenge"]["wheel"]
    if challenge["sha256"] != PINS["downloads"]["challenge_era"]["sha256"]:
        raise ValueError("challenge_era: provenance disagrees with wheel pin")
    if source["google"]["archive_sha256"] != PINS["downloads"]["google"]["sha256"]:
        raise ValueError("google_latest: provenance disagrees with source pin")
    google = STAGE / "google_latest" / EXT
    files = {
        "challenge_era": challenge["files"],
        "google_latest": {
            EXT: digest(google.read_bytes()),
            "pyohrli.py": source["google"]["files"]["cpp/zimt/pyohrli.py"],
        },
    }
    for profile, hashes in files.items():
        verify(profile, STAGE / profile, hashes)
    compiler = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    MANIFEST.write_text(
        json.dumps(
            {
                "inputs": PINS,
                "files": files,
                "native": digest((STAGE / "native").read_bytes()),
                "compiler": compiler,
                "google_dispatch": "Highway static SSE2",
                "challenge_dispatch": "UNMEASURED",
            }
        )
    )


def verify(profile, directory, hashes):
    for name in (EXT, MODULES[profile] + ".py"):
        check(directory / name, profile, hashes[name])


def controls(files):
    """Reject real pin failures before loading the substituted extension."""
    rejected = {}
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        bad = directory / "corrupt.tgz"
        bad.write_bytes(b"corrupt")
        cases = {
            "corrupt": (
                "google",
                lambda: check(bad, "google", PINS["downloads"]["google"]["sha256"]),
            ),
            "missing": (
                "challenge_era",
                lambda: verify("challenge_era", directory, files["challenge_era"]),
            ),
            "swapped": (
                "google_latest",
                lambda: verify("google_latest", directory, files["google_latest"]),
            ),
        }
        for name, (pin, probe) in cases.items():
            if name == "swapped":
                shutil.copyfile(STAGE / "challenge_era" / EXT, directory / EXT)
                shutil.copyfile(STAGE / "google_latest/pyohrli.py", directory / "pyohrli.py")
            try:
                probe()
            except ValueError as error:
                reason = "missing" if name == "missing" else "SHA-256"
                if not str(error).startswith(pin + ":") or reason not in str(error):
                    raise
                rejected[name] = f"{pin}: {reason}"
            else:
                raise ValueError(f"{pin}: unexpectedly accepted {name}")
    return rejected


def smoke(np):
    # Integer excitation and dyadic gains pin exact normalized binary32 samples.
    t = np.arange(9024, dtype=np.int32)
    left = ((t * 17 % 1024) - 512).astype("<f4") / 1024
    right = ((t * 23 % 256) - 128).astype("<f4") / 512
    tail = left[:4513].copy()
    tail[-1] = 1
    yield "identity", left[None], left[None]
    yield "gain", left[None], left[None] / 4
    yield "delay", left[None], np.pad(left[:-1200], (1200, 0))[None]
    yield "short-tail", left[None, :4513], tail[None]
    yield "asymmetric-stereo", np.stack([left, right]), np.stack([left, np.zeros_like(right)])


def synthetic(np, directory):
    inventory = json.loads(Path("/inventory.json").read_text())
    if {p.name for p in directory.iterdir()} != {case["id"] + ".json" for case in inventory}:
        raise ValueError("synthetic-v1: fixture inventory differs")
    for case in inventory:
        key, shape = case["id"], case["shape"]
        data = json.loads((directory / (key + ".json")).read_text())
        if data["sample_rate"] != 48000 or data["units"] != "normalized":
            raise ValueError(f"{key}: incorrect rate or units")
        signals = []
        for side in ("reference", "estimate"):
            array = data[side]
            if not (
                array["shape"] == array["valid"] == shape
                and array["dtype"] == "f32"
                and array["axes"] == ["channel", "sample"]
                and array["origin"] == [0, 0]
            ):
                raise ValueError(f"{key}: invalid {side} layout")
            signal = np.asarray([int(word, 16) for word in array["words"]], dtype="<u4")
            if (
                digest(signal.tobytes()) != array["sha256"]
                or array["sha256"] != case[side + "_sha256"]
            ):
                raise ValueError(f"{key}: incorrect {side} digest")
            signals.append(signal.view("<f4").reshape(shape))
        yield key, *signals


def verified_build():
    built = json.loads(MANIFEST.read_text())
    if built["inputs"] != PINS:
        raise ValueError("build inputs differ from pins.json")
    return built


def load_metric(profile, built):
    return load_from(profile, STAGE / profile, built["files"][profile])


def load_from(profile, directory, hashes):
    verify(profile, directory, hashes)
    sys.path.insert(0, str(directory))
    wrapper = importlib.import_module(MODULES[profile])
    import numpy as np

    loaded = {}
    for module in (wrapper, sys.modules["_pyohrli"]):
        path = Path(module.__file__).resolve()
        if path.parent != directory or path.name not in hashes:
            raise ValueError(f"{profile}: loaded unexpected file {path}")
        loaded[str(path)] = digest(path.read_bytes())
    metric = wrapper.Pyohrli()
    if metric.sample_rate != 48000:
        raise ValueError(f"{profile}: expected 48 kHz")
    return metric, loaded, np


def odaq_pairs(np, directory, expected):
    raw = (directory / "manifest.json").read_bytes()
    if digest(raw) != expected:
        raise ValueError("ODAQ: manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    pairs = manifest["pairs"]
    if (
        manifest["version"] != "odaq-v1-bsu"
        or manifest["sample_rate"] != 48000
        or len(pairs) != 210
    ):
        raise ValueError("ODAQ: unexpected version, sample rate or pair count")
    seen = set()
    for pair in pairs:
        key, samples = pair["id"], pair["samples_per_channel"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("ODAQ: invalid or duplicate pair ID")
        seen.add(key)
        if pair["channels"] != 2 or type(samples) is not int or samples <= 0:
            raise ValueError("ODAQ: invalid stereo shape")
        signals = []
        for side in ("reference", "estimate"):
            sha = pair[side + "_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError(f"ODAQ: invalid {side} digest")
            path = directory / (sha + ".f32le")
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"ODAQ: missing or indirect {side} PCM")
            data = path.read_bytes()
            if len(data) != 8 * samples or digest(data) != sha:
                raise ValueError(f"ODAQ: {side} PCM shape or SHA-256 mismatch")
            wave = np.frombuffer(data, dtype="<f4").reshape(2, samples)
            if not np.isfinite(wave).all() or np.abs(wave).max() > 1:
                raise ValueError(f"ODAQ: {side} samples outside the normalized domain")
            signals.append(wave)
        yield key, *signals


def measure_odaq(directory, expected):
    cmd = [sys.executable, "-I", "-B", __file__, "--odaq-worker", str(directory), expected]
    child = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        check=False,
        timeout=ODAQ_TIMEOUT_SECS,
        preexec_fn=rlimit_as_preexec(WORKER_RLIMIT_AS_BYTES),
    )
    if child.returncode:
        raise RuntimeError(f"google_latest: ODAQ worker exited {child.returncode}")
    return json.loads(child.stdout)


def odaq_worker(directory, expected):
    apply_rlimit_as(WORKER_RLIMIT_AS_BYTES)
    metric, _, np = load_metric("google_latest", verified_build())
    return score_odaq(metric, np, directory, expected)


def score_odaq(metric, np, directory, expected):
    rows = []
    for key, ref, est in odaq_pairs(np, directory, expected):
        distances = []
        for a, b in zip(ref, est, strict=True):
            check_waveform_preconditions(a, "ODAQ reference", np)
            check_waveform_preconditions(b, "ODAQ estimate", np)
            distances.append(float(metric.distance(a, b)))
        if not np.isfinite(distances).all():
            raise ValueError("google_latest: nonfinite ODAQ distance")
        rows.append({"id": key, "distances": distances})
    return {
        "version": "odaq-v1-bsu",
        "manifest_sha256": expected,
        "profile": "google",
        "rows": rows,
    }


def worker(profile, fixtures):
    metric, loaded, np = load_metric(profile, verified_build())
    rows = []
    for key, ref, est in synthetic(np, fixtures) if fixtures else smoke(np):
        for channel, (a, b) in enumerate(zip(ref, est, strict=True)):
            check_waveform_preconditions(a, f"{profile}: reference", np)
            check_waveform_preconditions(b, f"{profile}: estimate", np)
            row = {
                "id": key,
                "channel": channel,
                "samples": len(a),
                "reference_sha256": digest(a.tobytes()),
                "estimate_sha256": digest(b.tobytes()),
            }
            # The challenge sdist copies a complete eight-frame NSIM window.
            if profile == "challenge_era" and min(len(a), len(b)) <= 7 * 564:
                row["unsupported"] = "cannot ensure eight frames"
            else:
                row["distance"] = float(metric.distance(a, b))
            rows.append(row)
    if not fixtures and (len(rows) != 6 or rows[-1]["distance"] == rows[-2]["distance"]):
        raise ValueError(f"{profile}: asymmetric stereo did not distinguish channels")
    result = {"loaded": loaded, "numpy": np.__version__, "rows": rows}
    if profile == "google_latest" and not fixtures:
        # Probe the public waveform boundary separately from scored fixtures.
        clips = {n: np.zeros(n, dtype="<f4") for n in (0, 1, 564, 565)}
        for n, x in clips.items():
            check_waveform_preconditions(x, f"{profile}: clip({n})", np, allow_empty=True)
        result["clip_boundaries"] = {
            "shapes": {str(n): list(metric.analyze(x).shape) for n, x in clips.items()},
            "distances": {
                f"{a},{b}": float(metric.distance(clips[a], clips[b]))
                for a in (0, 1) for b in (0, 1)
            },
        }
    return result


def measure(fixtures):
    built = verified_build()
    check(STAGE / "native", "native", built["native"])
    result = {
        "schema": "native-smoke-v1",
        "build": built,
        "os": platform.platform(),
        "cpu_model": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "adapter_sha256": digest(Path(__file__).read_bytes()),
        "python": sys.version,
        "abi": sysconfig.get_config_var("SOABI"),
        "dtype": "f32le",
        "sample_rate": 48000,
        "profiles": {},
        "v09_sha256": digest((STAGE / "v09.jsonl").read_bytes()),
        "filter_sha256": digest((STAGE / "v07-v08.json").read_bytes()),
        "dispatch_sha256": digest((STAGE / "dispatch.json").read_bytes()),
        "negative_controls": controls(built["files"]),
        "alignment": json.loads(
            subprocess.check_output(
                [STAGE / "native"],
                timeout=NATIVE_TIMEOUT_SECS,
                preexec_fn=rlimit_as_preexec(NATIVE_RLIMIT_AS_BYTES),
            )
        ),
    }
    inputs = None
    for profile in MODULES:
        cmd = [sys.executable, "-I", "-B", __file__, "--worker", profile, *fixtures]
        child = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            check=False,
            timeout=WORKER_TIMEOUT_SECS,
            preexec_fn=rlimit_as_preexec(WORKER_RLIMIT_AS_BYTES),
        )
        if child.returncode:
            raise RuntimeError(f"{profile}: worker exited {child.returncode}")
        evidence = json.loads(child.stdout)
        keys = ("id", "channel", "samples", "reference_sha256", "estimate_sha256")
        current = [tuple(row[k] for k in keys) for row in evidence["rows"]]
        if not current or (inputs is not None and current != inputs):
            raise ValueError(f"{profile}: input mismatch between workers")
        inputs = current
        evidence["exit_status"] = child.returncode
        result["profiles"][profile] = evidence
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--seal"]:
        seal()
    elif sys.argv[1:2] == ["--odaq"]:
        print(json.dumps(measure_odaq(Path("/odaq"), sys.argv[2]), allow_nan=False))
    elif sys.argv[1:2] == ["--odaq-worker"]:
        print(json.dumps(odaq_worker(Path(sys.argv[2]), sys.argv[3]), allow_nan=False))
    elif sys.argv[1:2] == ["--worker"]:
        apply_rlimit_as(WORKER_RLIMIT_AS_BYTES)
        print(
            json.dumps(
                worker(sys.argv[2], Path(sys.argv[3]) if sys.argv[3:] else None), allow_nan=False
            )
        )
    else:
        print(json.dumps(measure(sys.argv[1:]), allow_nan=False))
