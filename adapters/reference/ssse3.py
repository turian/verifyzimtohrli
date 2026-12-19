"""One offline Google ODAQ replay with a fresh static SSSE3 extension."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dispatch
import observe
from stage import PINS, check

SOURCE = Path("/tmp/source")
LIB = Path("/tmp/google_latest")
MAP = Path("/tmp/extension.map")
BUILD_TIMEOUT_SECS = 300


def build():
    # Take pristine copies from the retained archives. No generated files or
    # objects from the SSE2 build can enter setuptools' incremental build.
    for name, directory in (("google", SOURCE), ("highway", SOURCE / "third_party/highway")):
        pin = PINS["downloads"][name]
        archive = observe.STAGE / pin["url"].split("/")[-1]
        check(archive, name, pin["sha256"])
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "tar", "-xzf", archive, "-C", directory,
                "--strip-components=1", "--no-same-owner", "--exclude=build",
            ],
            check=True,
            timeout=BUILD_TIMEOUT_SECS,
        )

    os.chdir(SOURCE)  # Link map LOAD paths can be relative to setup.py.
    subprocess.run(
        [sys.executable, "setup.py", "build", "--build-lib", LIB],
        env=dict(
            os.environ,
            CC="gcc",
            CXX="g++",
            CXXFLAGS=PINS["cxxflags"] + " -mssse3 -save-temps=obj",
            LDFLAGS=f"-Wl,-Map={MAP}",
            PYTHONPATH="/stage/build-tools",
        ),
        check=True,
        timeout=BUILD_TIMEOUT_SECS,
    )


def check_dispatch(source, link_map, extension):
    # Bind the object and its compiler input to the library we will import.
    (output,) = re.findall(r"^OUTPUT\((\S+)\s", link_map.read_text(), re.MULTILINE)
    if Path(output).resolve() != extension.resolve(strict=True):
        raise ValueError("link map names a different extension")
    (obj,) = (source / "build").rglob("zimtohrli.o")
    if dispatch.linked_object(link_map) != obj.resolve():
        raise ValueError("link map does not select the fresh scoring object")
    sites = re.findall(r"HWY_DYNAMIC_DISPATCH\((\w+)\)", (source / dispatch.SOURCE).read_text())
    if dispatch.target(obj.with_suffix(".ii").read_text(), sites) != "SSSE3":
        raise ValueError("expected static SSSE3")
    return obj


def score_worker(pin, pyohrli_sha, ext_sha):
    observe.apply_rlimit_as(observe.WORKER_RLIMIT_AS_BYTES)
    hashes = {
        "pyohrli.py": pyohrli_sha,
        observe.EXT: ext_sha,
    }
    metric, loaded, np = observe.load_from("google_latest", LIB, hashes)
    if loaded != {str(LIB / name): sha for name, sha in hashes.items()}:
        raise ValueError("imported files differ from the SSSE3 build")
    return observe.score_odaq(metric, np, Path("/odaq"), pin)


def main(pin):
    dispatch.check_sealed(observe.STAGE)
    built = observe.verified_build()
    build()
    obj = check_dispatch(SOURCE, MAP, LIB / observe.EXT)
    upstream = json.loads(dispatch.PROVENANCE.read_text())["google"]["files"]
    hashes = {
        "pyohrli.py": upstream["cpp/zimt/pyohrli.py"],
        observe.EXT: dispatch.digest(LIB / observe.EXT),
    }
    if hashes[observe.EXT] == built["files"]["google_latest"][observe.EXT]:
        raise ValueError("unchanged SSE2 extension")

    child = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            __file__,
            "--score-worker",
            pin,
            hashes["pyohrli.py"],
            hashes[observe.EXT],
        ],
        stdout=subprocess.PIPE,
        check=False,
        timeout=observe.ODAQ_TIMEOUT_SECS,
        preexec_fn=observe.rlimit_as_preexec(observe.WORKER_RLIMIT_AS_BYTES),
    )
    if child.returncode:
        raise RuntimeError(f"google_latest: SSSE3 worker exited {child.returncode}")
    report = json.loads(child.stdout)
    # Keep the provenance header separate from the ordinary private Score.
    evidence = [dispatch.digest(obj), hashes["pyohrli.py"], hashes[observe.EXT]]
    Path("/tmp/result").write_text(
        " ".join(evidence) + "\n" + json.dumps(report, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--score-worker"]:
        print(json.dumps(score_worker(sys.argv[2], sys.argv[3], sys.argv[4]), allow_nan=False))
    else:
        main(sys.argv[1])
