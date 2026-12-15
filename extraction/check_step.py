"""Check the original step, a single Rust mutation and a fresh restoration."""

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AUDIT = runpy.run_path(str(ROOT / "scripts/check_axioms.py"))
REFINEMENT = HERE / "StepRefinement.lean"
NAMESPACE = "VerifyZimtohrli.Extracted."
CLAIMS = {NAMESPACE + "step_interior", NAMESPACE + "step_boundary"}
MUTANT = {NAMESPACE + "step_mutant"}


def mutation(source):
    old = b"if rd {"
    if source.count(old) != 1:
        raise ValueError("expected exactly one reference/diagonal branch")
    return source.replace(old, b"if !rd {")


def reject_wrong_failure(source, messages):
    code = AUDIT["code_only"](source.read_text())
    start = code.index("theorem step_interior")
    body = code.index(":= by", start)
    stop = re.search(r"(?m)^\s*(?:#print|theorem|end)\b", code[body:])
    if not stop:
        raise ValueError("cannot locate end of interior proof")
    first = code.count("\n", 0, body) + 1
    last = code.count("\n", 0, body + stop.start()) + 1
    errors = [m for m in messages if m["severity"] == "error"]
    if not errors:
        raise ValueError("no Lean errors for the changed branch")
    for error in errors:
        if not (
            Path(error["fileName"]).resolve() == source
            and first <= error["pos"]["line"] < last
            and re.search(
                r"unsolved goals|omega (?:could not prove|did not find)|"
                r"scalar_tac failed to prove the goal|tactic .*failed",
                error["data"],
                re.IGNORECASE,
            )
        ):
            raise ValueError(f"unexpected Lean failure: {error}")


def lean(source, out, *, claims=None, reject=False):
    expectation = " (expecting the interior proof to fail)" if reject else ""
    print(f"Checking {source.name}{expectation}", flush=True)
    code = AUDIT["code_only"](source.read_text())
    if re.search(r"\b(?:axiom|admit|sorry|sorryAx|native_decide)\b", code):
        raise ValueError(f"placeholder or extra assumption in {source.name}")
    command = [
        "lean", "--json", "-DwarningAsError=true", "-Dpp.fullNames=true",
        f"--root={source.parent}",
    ]
    if claims is None:
        command += ["-o", str(out / source.with_suffix(".olean").name)]
    env = dict(os.environ, LEAN_PATH=f"{out}:{os.environ['LEAN_PATH']}")
    result = subprocess.run(
        [*command, str(source)], env=env, text=True, stdout=subprocess.PIPE, check=False
    )
    if result.returncode:
        print(result.stdout, file=sys.stderr, end="")
    if not reject:
        result.check_returncode()
    elif result.returncode != 1:
        raise ValueError(f"expected Lean elaboration failure, got {result.returncode}")
    messages = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    if reject:
        reject_wrong_failure(source, messages)
        print("The regenerated mutant failed inside step_interior.", flush=True)
    elif claims is not None:
        AUDIT["check"](source, messages, claims)
        for message in messages:
            print(message["data"], flush=True)


def main(work):
    crate, src = work / "extraction", work / "src"
    crate.mkdir()
    src.mkdir()
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(HERE / name, crate / name)
    probe = src / "replay_step.rs"
    shutil.copyfile(HERE / probe.name, probe)
    original = (ROOT / "src/alignment_step.rs").read_bytes()
    source = src / "alignment_step.rs"
    for label in ("original", "mutant", "restored"):
        print(f"Extracting the {label} Rust step", flush=True)
        changed = label == "mutant"
        source.write_bytes(mutation(original) if changed else original)
        out = work / label
        subprocess.run(["bash", HERE / "extract.sh", crate, out], check=True)
        generated = out / "WalkStep.lean"
        if label != "original":
            same = (
                generated.read_bytes() == (work / "original/WalkStep.lean").read_bytes()
            )
            if changed and same:
                raise ValueError("Rust mutation left the generated Lean unchanged")
            if not changed and not same:
                raise ValueError(
                    "restoring the Rust did not restore its Lean translation"
                )
        binary = out / "replay_step"
        subprocess.run(["rustc", "--edition=2024", probe, "-o", binary], check=True)
        subprocess.run([binary, "mutant" if changed else "pristine"], check=True)
        print(f"Native tie replay passed for {label}", flush=True)
        lean(ROOT / "VerifyZimtohrli.lean", out)
        lean(generated, out)
        if changed:
            lean(HERE / "StepMutant.lean", out, claims=MUTANT)
        lean(REFINEMENT, out, claims=CLAIMS, reject=changed)
    print("Regenerated identical Lean and verified the restored Rust step.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
