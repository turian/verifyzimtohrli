"""Check the complete Lean 4.25.2 axiom report for the alignment model."""

from pathlib import Path
import re
import subprocess
import tempfile


MODEL = Path("VerifyZimtohrli.lean")
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
# Keep this list independent of the #print commands. Deleting a theorem and its
# report together must still fail the audit.
REQUIRED = {
    f"VerifyZimtohrli.{name}"
    for name in (
        "diagonal_priority", "axial_priority", "choose_spec", "preferred_unique",
        "interior_step", "step_unique", "step_bounds", "walk_bounds", "walk_exists",
        "from_origin", "tie_mutation", "forced_tail_rejected",
    )
}
REPORT = re.compile(
    r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])"
)


def check(lines, required):
    seen = set()
    for line in lines:
        match = REPORT.fullmatch(line)
        if not match:
            raise ValueError(f"unrecognized Lean report: {line!r}")
        name, dependencies = match.groups()
        if name in seen or name not in required:
            raise ValueError(f"duplicate or unexpected theorem: {name}")
        seen.add(name)
        if dependencies:
            forbidden = set(dependencies.split(", ")) - ALLOWED
            if forbidden:
                raise ValueError(f"{name}: forbidden axioms {sorted(forbidden)}")
    if seen != required:
        raise ValueError(f"missing Lean reports: {sorted(required - seen)}")


def lean(source):
    result = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(source)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if result.returncode:
        print(result.stdout, end="")
        result.check_returncode()
    return [line for line in result.stdout.splitlines() if line.strip()]


def require_rejection(lines, required, reason):
    try:
        check(lines, required)
    except ValueError as error:
        if str(error) != reason:
            raise
    else:
        raise ValueError(f"negative control passed unexpectedly: {reason}")


def main():
    # A new named theorem in the model must also receive an audit entry.
    declared = re.findall(r"^theorem\s+(\w+)", MODEL.read_text(), re.MULTILINE)
    if {f"VerifyZimtohrli.{name}" for name in declared} != REQUIRED:
        raise ValueError("review changed alignment theorem inventory")

    lines = lean(MODEL)
    print(*lines, sep="\n")
    check(lines, REQUIRED)
    missing = "VerifyZimtohrli.from_origin"
    incomplete = [line for line in lines if not line.startswith(f"'{missing}' ")]
    require_rejection(incomplete, REQUIRED, f"missing Lean reports: {[missing]}")

    # Import the actual built proof and add one assumption in an isolated
    # module. A compiler failure or missing report does not count as rejection.
    with tempfile.TemporaryDirectory(dir=".", prefix="Audit") as scratch:
        control = Path(scratch) / "Control.lean"
        control.write_text("""import VerifyZimtohrli
open VerifyZimtohrli
namespace Audit
axiom extra : True
theorem probe : True ∧ (∀ d r e, Preferred d r e (choose d r e)) :=
  ⟨extra, choose_spec⟩
#print axioms probe
end Audit
""")
        require_rejection(
            lean(control), {"Audit.probe"}, "Audit.probe: forbidden axioms ['Audit.extra']"
        )
    check(lines, REQUIRED)
    print(f"Audited {len(lines)} Lean theorems. Rejected extra axiom and missing report.")


if __name__ == "__main__":
    main()
