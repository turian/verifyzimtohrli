"""Stage checked downloads, then build and run offline on Linux x86-64."""

import hashlib
import json
import os
import re
import subprocess
import sys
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
                "--retry",
                "7",
                "--retry-max-time",
                "180",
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
    """Keep observed words and free-form exception messages in the private log."""
    text = log.read_text(errors="replace")
    frames = re.findall(
        r'File "/(?:adapter/(stage|observe|dispatch)|((?:alignment|filter)/trace))'
        r'\.py", line ([0-9]{1,4})\b',
        text,
    )
    types = re.findall(
        r"^(IndexError|KeyError|TypeError|ValueError|WalkMismatch|FileNotFoundError|PermissionError|"
        r"ModuleNotFoundError|ImportError|RuntimeError|OSError|StopIteration|SyntaxError|"
        r"subprocess\.CalledProcessError|json\.decoder\.JSONDecodeError):",
        text,
        re.MULTILINE,
    )
    profiles = re.findall(
        r"^(?:ValueError|RuntimeError): (challenge_era|google_latest):", text, re.MULTILINE
    )
    labels = [f"{module or trace}.py line {line}" for module, trace, line in frames[-4:]]
    # Accept only known field names and never copy an observation or array index.
    fields = re.findall(
        r"^ValueError: (?:(?:alignment|filter) trace: operand |(?:silence|leading|delayed|negative|final) )"
        r"(A|B|mean_A|mean_B|var_A|var_B|covariance|structure_ratio|structure_clamped|"
        r"frames|sample|first|last|reso_fir|linear_fir|x_before|y_before|x_after|y_after|drive|weight|"
        r"frequency_hz|bandwidth_hz|decay|gain|step_re|step_im|initial_re|initial_im|"
        r"before_re|before_im|after_re|after_im)(?:\[[0-9]+\])?:",
        text,
        re.MULTILINE,
    )
    if fields:
        labels.append(f"operand {fields[-1]}")
    return ", ".join(labels + types[-2:] + profiles[-1:]) or "no adapter traceback"


def container(directory, build, fixtures=None, *, odaq=None, manifest_sha256=None):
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
            "--mount",
            f"type=bind,src={root / 'target/debug/build_reference'},dst=/build_reference,readonly",
            "-v",
            f"{root / 'provenance/source.json'}:/source.json:ro",
            "-v",
            f"{root / 'fixtures/alignment'}:/alignment:ro",
            "-v",
            f"{root / 'fixtures/filter'}:/filter:ro",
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
    if odaq:
        command += ["-v", f"{odaq}:/odaq:ro"]
    command += [PINS["image"]]
    if build:
        command += ["/build_reference"]
    else:
        command += [PYTHON, "-I", "-B", "/adapter/observe.py"]
        if fixtures:
            command += ["/fixtures"]
        elif odaq:
            command += ["--odaq", manifest_sha256]
    return command


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new stage, or an existing one with --replay")
    parser.add_argument("--replay", action="store_true", help="reuse the local image and stage")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--fixtures", type=Path, help="portable JSON fixture directory for offline replay"
    )
    inputs.add_argument("--odaq", type=Path, help="staged ODAQ v1 BSU manifest and PCM directory")
    parser.add_argument("--manifest-sha256", help="independently pinned ODAQ manifest digest")
    args = parser.parse_args()
    if args.odaq:
        if not args.replay or not re.fullmatch(r"[0-9a-f]{64}", args.manifest_sha256 or ""):
            parser.error("--odaq requires --replay and a lowercase --manifest-sha256")
    elif args.manifest_sha256 is not None:
        parser.error("--manifest-sha256 requires --odaq")
    root = args.directory.resolve()
    if not args.replay:
        stage(root)
        with (root / "build.log").open("wb") as log:
            built = subprocess.run(container(root, build=True), stdout=log, stderr=log, check=False)
        if built.returncode:
            location = root / "build-failure-line"
            step = (
                f"build.rs line {int(location.read_text())}"
                if location.is_file()
                else "container startup"
            )
            detail = diagnostic(root / "build.log")
            raise SystemExit(f"Native build failed at {step} ({detail}), see private build.log")
        print("Native build and alignment controls passed")
    cases = args.fixtures.resolve(strict=True) if args.fixtures else None
    odaq = args.odaq.resolve(strict=True) if args.odaq else None
    command = container(
        root, build=False, fixtures=cases, odaq=odaq, manifest_sha256=args.manifest_sha256
    )
    with (root / "observe.log").open("wb") as log:
        if args.replay:
            verified = subprocess.run(
                [sys.executable, "-I", "-B", HERE / "dispatch.py", "--check", root],
                stdout=log,
                stderr=log,
                check=False,
            )
            if verified.returncode:
                detail = diagnostic(root / "observe.log")
                raise SystemExit(f"Retained build check failed ({detail}), see private observe.log")
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=log,
            check=False,
        )
    if result.returncode:
        detail = diagnostic(root / "observe.log")
        raise SystemExit(f"Offline scoring failed ({detail}), see private observe.log")
    report = json.loads(result.stdout)
    if odaq:
        output = root / "odaq.json"
    else:
        output = root / ("fixtures.json" if cases else "smoke.json")
        print("alignment trace SHA-256", report["v09_sha256"])
    output.write_bytes(result.stdout)
    print(output.name, "SHA-256", hashlib.sha256(result.stdout).hexdigest())
    if odaq:
        print("google", len(report["rows"]), "stereo pairs measured")
        raise SystemExit(0)
    for profile, evidence in report["profiles"].items():
        rows = evidence["rows"]
        scored = sum("distance" in row for row in rows)
        print(profile, scored, "channels measured,", len(rows) - scored, "unsupported")
