"""Check the complete Lean axiom report for the alignment and channel models."""

import json
from pathlib import Path
import re
import subprocess
import tempfile


MODEL = Path("VerifyZimtohrli.lean")
CHANNELS = Path("PaperChannels.lean")
CHANNEL_CLAIMS = {
    "PaperChannels.rms_mean_gap",
    "PaperChannels.duplicated_channel",
    "PaperChannels.unequal_channels",
}
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
# Keep this list independent of the #print commands. Deleting a theorem and its
# report together must still fail the audit.
REQUIRED = {
    f"VerifyZimtohrli.{name}"
    for name in (
        "diagonal_priority", "axial_priority", "choose_spec", "preferred_unique",
        "interior_step", "step_unique", "step_bounds", "walk_bounds", "walk_exists",
        "from_origin", "route_unique", "route_walk", "runWalk_route", "runWalk_spec",
        "zero_fuel_rejected", "fuel_required", "tie_mutation", "forced_tail_rejected",
    )
}
REPORT = re.compile(
    r"'([\w.']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])"
)
NONCODE = re.compile(
    r'/-|--[^\n]*|«[^»]*»'
    r"""|(?<![\w'])'(?:\\.|[^'\\\n])'"""
    r'''|(?<![\w'])r(?P<hashes>#*)".*?"(?P=hashes)'''
    r'|"(?:\\.|[^"\\])*"',
    re.DOTALL,
)
BLOCK = re.compile(r"/-|-/")
PRINT = re.compile(r"\s*(#print)\s+axioms\s+([\w.']+)\s*")


def code_only(text):
    """Mask nested comments, strings and quoted identifiers without moving tokens."""
    chars = list(text)
    end = 0
    while token := NONCODE.search(text, end):
        end = token.end()
        if token[0] == "/-":
            depth = 1
            while depth:
                marker = BLOCK.search(text, end)
                if marker is None:
                    raise ValueError("unterminated Lean comment")
                depth += 1 if marker[0] == "/-" else -1
                end = marker.end()
        chars[token.start():end] = re.sub(r"[^\n]", " ", text[token.start():end])
    return "".join(chars)


def inventory(text, required):
    code = code_only(text)
    # Look for the keyword wherever the declaration modifiers place it.
    # Keep primes and multiplicity, including a repeated short name.
    declared = re.findall(r"(?<![\w'])theorem(?![\w'])\s*([\w.']*)", code)
    if sorted(declared) != sorted(name.rsplit(".", 1)[-1] for name in required):
        raise ValueError("review changed theorem inventory")
    return {
        (number, command.start(1)): command[2]
        for number, row in enumerate(code.split("\n"), 1)
        if (command := PRINT.fullmatch(row))
    }


def check(source, messages, required):
    commands = inventory(source.read_text(), required)
    seen = set()
    for message in messages:
        if (message["severity"] != "information"
                or Path(message["fileName"]).resolve() != source.resolve()):
            raise ValueError("unexpected Lean diagnostic source or severity")
        match = REPORT.fullmatch(message["data"].rstrip("\n"))
        if not match:
            raise ValueError(f"unrecognized Lean report: {message['data']!r}")
        name, dependencies = match.groups()
        if name in seen or name not in required:
            raise ValueError(f"duplicate or unexpected theorem: {name}")
        pos = message["pos"]
        target = commands.pop((pos["line"], pos["column"]), None)
        if target not in (name, name.rsplit(".", 1)[-1]):
            raise ValueError(f"{name}: report outside its #print axioms command")
        seen.add(name)
        if dependencies:
            forbidden = set(dependencies.split(", ")) - ALLOWED
            if forbidden:
                raise ValueError(f"{name}: forbidden axioms {sorted(forbidden)}")
    if seen != required:
        raise ValueError(f"missing Lean reports: {sorted(required - seen)}")
    if commands:
        raise ValueError(f"unmatched Lean commands: {sorted(commands)}")


def lean(source):
    result = subprocess.run(
        ["lake", "env", "lean", "--json", "-DwarningAsError=true",
         "-Dpp.fullNames=true", str(source)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if result.returncode:
        print(result.stdout, end="")
        result.check_returncode()
    return [json.loads(line) for line in result.stdout.split("\n") if line.strip()]


def require_rejection(source, messages, required, reason):
    try:
        check(source, messages, required)
    except ValueError as error:
        if str(error) != reason:
            raise
    else:
        raise ValueError(f"negative control passed unexpectedly: {reason}")


def check_inventory():
    # Exercise the source scanner separately from elaboration. None of the
    # theorem names in comments or strings should contribute to this list.
    inventory("""
  @[simp] theorem attributed' : True := trivial
private theorem hidden : True := trivial
  protected theorem visible : True := trivial
/- /- theorem nested -/ theorem outer -/
-- theorem commented
#eval "theorem quoted"
#eval '"'
#eval r##"a " theorem raw "# theorem stillRaw"##
""", {"Audit.attributed'", "Audit.hidden", "Audit.visible"})

    for model, required, name in (
        (MODEL, REQUIRED, "runWalk_spec"),
        (CHANNELS, CHANNEL_CLAIMS, "unequal_channels"),
    ):
        source = model.read_text()
        inventory(source, required)
        for altered in (
            source + "\n  private theorem unexpected' : True := trivial\n",
            source.replace(name, name + "'"),  # Rename the declaration and its report together.
        ):
            try:
                inventory(altered, required)
            except ValueError as error:
                if str(error) != "review changed theorem inventory":
                    raise
            else:
                raise ValueError(f"{model}: a changed theorem inventory passed unexpectedly")
        inventory(source, required)


def main():
    config = json.loads(Path("comparator.json").read_text())
    if sorted(config["permitted_axioms"]) != sorted(ALLOWED):
        raise ValueError("Comparator and printed audit must use the same three axioms")
    check_inventory()
    messages = lean(MODEL)
    check(MODEL, messages, REQUIRED)
    channel_messages = lean(CHANNELS)
    check(CHANNELS, channel_messages, CHANNEL_CLAIMS)
    for message in messages + channel_messages:
        print(message["data"])
    missing = "VerifyZimtohrli.from_origin"
    incomplete = [m for m in messages if not m["data"].startswith(f"'{missing}' ")]
    require_rejection(MODEL, incomplete, REQUIRED, f"missing Lean reports: {[missing]}")

    # Import the actual built proof and add one assumption in an isolated
    # module. A compiler failure or missing report does not count as rejection.
    with tempfile.TemporaryDirectory(dir=".", prefix="Audit") as scratch:
        control = Path(scratch) / "Control.lean"
        probe = """import VerifyZimtohrli
open VerifyZimtohrli
namespace Audit
axiom extra : True
theorem probe : True ∧ (∀ d r e, Preferred d r e (choose d r e)) :=
  ⟨extra, choose_spec⟩
end Audit
#print axioms Audit.probe
"""
        control.write_text(probe)
        require_rejection(
            control, lean(control), {"Audit.probe"}, "Audit.probe: forbidden axioms ['Audit.extra']"
        )
        # Inside the namespace, the local name collides with a standard
        # axiom. Require the real Lean diagnostic to retain its qualifier.
        control.write_text("""import Std
namespace Audit
axiom propext : True
theorem probe : True := Audit.propext
#print axioms probe
end Audit
""")
        require_rejection(
            control, lean(control), {"Audit.probe"}, "Audit.probe: forbidden axioms ['Audit.propext']"
        )
        # A line of plausible prose from #eval has the right name but wrong origin.
        fake = '''#eval IO.println "'Audit.probe' does not depend on any axioms"'''
        control.write_text(probe.replace("#print axioms Audit.probe", fake))
        require_rejection(
            control, lean(control), {"Audit.probe"},
            "Audit.probe: report outside its #print axioms command",
        )
    check(MODEL, messages, REQUIRED)
    check(CHANNELS, channel_messages, CHANNEL_CLAIMS)
    print(f"Audited {len(messages) + len(channel_messages)} Lean theorems. "
          "Rejected extra and shadowed axioms, missing and fake reports.")


if __name__ == "__main__":
    main()
