"""Stage checked downloads, then build and run offline on Linux x86-64."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_text())
PYTHON = "/stage/python/bin/python3.13"


def check(path, pin, expected):
    if not path.is_file():
        raise ValueError(f"{pin}: missing {path.name}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{pin}: {path.name} SHA-256 {actual}, expected {expected}")


def stage(directory):
    directory.mkdir(mode=0o700)
    for name, pin in PINS["downloads"].items():
        archive = directory / pin["url"].split("/")[-1]
        fetched = subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--proto",
                "=https",
                "--output",
                archive,
                pin["url"],
            ],
            check=False,
            stderr=subprocess.PIPE,
        )
        if fetched.returncode:
            raise SystemExit(f"{name}: curl exited {fetched.returncode}")
        check(archive, name, pin["sha256"])
        if name in ("python", "google", "highway"):
            target = {
                "google": "source",
                "highway": "source/third_party/highway",
                "python": "python",
            }[name]
            (directory / target).mkdir(parents=True, exist_ok=True)
            unpacked = subprocess.run(
                [
                    "tar",
                    "-xzf",
                    archive,
                    "-C",
                    directory / target,
                    "--strip-components=1",
                    "--no-same-owner",
                ],
                check=False,
                stderr=subprocess.PIPE,
            )
            if unpacked.returncode:
                raise SystemExit(f"{name}: tar exited {unpacked.returncode}")


def diagnostic(log):
    """Only disclose known adapter locations, exception types and profile labels."""
    text = log.read_text(errors="replace")
    frames = re.findall(
        r'File "/(?:adapter|alignment)/(stage|observe|trace)\.py", line ([0-9]{1,4})\b', text
    )
    types = re.findall(
        r"^(IndexError|KeyError|TypeError|ValueError|FileNotFoundError|PermissionError|"
        r"ModuleNotFoundError|ImportError|RuntimeError|OSError|StopIteration|SyntaxError|"
        r"subprocess\.CalledProcessError|json\.decoder\.JSONDecodeError):",
        text,
        re.MULTILINE,
    )
    profiles = re.findall(
        r"^(?:ValueError|RuntimeError): (challenge_era|google_latest):", text, re.MULTILINE
    )
    labels = [f"{module}.py line {number}" for module, number in frames[-4:]]
    return ", ".join(labels + types[-2:] + profiles[-1:]) or "no adapter traceback"


def container(directory, build, fixtures=None):
    # Only the host has a checkout. In the container this module lives at /adapter.
    root = HERE.parents[1]
    # Expose only inputs to the job, never the checkout's .git or host credentials.
    command = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--cap-drop=ALL",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "OMP_NUM_THREADS=1",
        "-v",
        f"{HERE}:/adapter:ro",
        "-v",
        f"{directory}:/stage:{'rw' if build else 'ro'}",
        "-w",
        "/stage",
    ]
    if build:
        command += [
            "-v",
            f"{root / 'provenance/source.json'}:/source.json:ro",
            "-v",
            f"{root / 'fixtures/alignment'}:/alignment:ro",
            "-e",
            "CXXFLAGS=" + PINS["cxxflags"],
        ]
    else:
        command += ["--pull=never"]
    if fixtures:
        command += [
            "-v",
            f"{root / 'fixtures/synthetic/v1.json'}:/inventory.json:ro",
            "-v",
            f"{fixtures}:/fixtures:ro",
        ]
    command += [PINS["image"]]
    if build:
        command += ["bash", "/adapter/build.sh"]
    else:
        command += [PYTHON, "-I", "-B", "/adapter/observe.py"]
        if fixtures:
            command += ["/fixtures"]
    return command


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new stage, or an existing one with --replay")
    parser.add_argument("--replay", action="store_true", help="reuse the local image and stage")
    parser.add_argument(
        "--fixtures", type=Path, help="V06 JSON fixture directory for offline replay"
    )
    args = parser.parse_args()
    root = args.directory.resolve()
    if not args.replay:
        stage(root)
        with (root / "build.log").open("wb") as log:
            built = subprocess.run(container(root, build=True), stdout=log, stderr=log, check=False)
        if built.returncode:
            location = root / "build-failure-line"
            step = (
                f"build.sh line {int(location.read_text())}"
                if location.is_file()
                else "container startup"
            )
            detail = diagnostic(root / "build.log")
            raise SystemExit(f"Native build failed at {step} ({detail}), see private build.log")
        print("Native build and alignment controls passed")
    cases = args.fixtures.resolve(strict=True) if args.fixtures else None
    with (root / "observe.log").open("wb") as log:
        result = subprocess.run(
            container(root, build=False, fixtures=cases),
            stdout=subprocess.PIPE,
            stderr=log,
            check=False,
        )
    if result.returncode:
        detail = diagnostic(root / "observe.log")
        raise SystemExit(f"Offline scoring failed ({detail}), see private observe.log")
    output = root / ("fixtures.json" if cases else "smoke.json")
    report = json.loads(result.stdout)
    output.write_bytes(result.stdout)
    print("V09 trace SHA-256", report["v09_sha256"])
    print(output.name, "SHA-256", hashlib.sha256(result.stdout).hexdigest())
    for profile, evidence in report["profiles"].items():
        rows = evidence["rows"]
        scored = sum("distance" in row for row in rows)
        print(profile, scored, "channels measured,", len(rows) - scored, "unsupported")
