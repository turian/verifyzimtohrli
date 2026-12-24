//! Mutations and failure witnesses for the extracted walk.

use std::ops::Range;

fn replace_once(text: &str, old: &str, new: &str) -> Result<String, String> {
    if text.matches(old).count() != 1 {
        return Err(format!("expected exactly one occurrence of {old:?}"));
    }
    Ok(text.replacen(old, new, 1))
}

/// One planted mistake in the Rust source and the proof that must fail on it.
pub struct Mutant {
    pub name: &'static str,
    old: &'static str,
    new: &'static str,
    pub theorem: &'static str,
}

impl Mutant {
    pub fn apply(&self, source: &str) -> Result<String, String> {
        replace_once(source, self.old, self.new)
    }
}

pub const MUTANTS: [Mutant; 4] = [
    Mutant {
        name: "inverted-branch",
        old: "if rd {",
        new: "if !rd {",
        theorem: "step_choose",
    },
    Mutant {
        name: "wrong-neighbor",
        old: "let e = grid[row][col + 1];",
        new: "let e = grid[row][col];",
        theorem: "walk_loop_path",
    },
    Mutant {
        name: "early-stop",
        old: "while i < a &&",
        new: "while i + 1 < a &&",
        theorem: "walk_loop_path",
    },
    Mutant {
        name: "forced-tail",
        old: "    }\n    path\n}",
        new: "    }\n    path.push((a, b));\n    path\n}",
        theorem: "walk_path",
    },
];

/// Statements that we weaken to square grids.
pub const WEAKENED: [(&str, &str); 2] = [
    (
        "step_interior",
        "\ntheorem step_interior (c : Grid) (i j a b : U32)",
    ),
    (
        "walk_path",
        "\ntheorem walk_path (grid : Slice (alloc.vec.Vec U64)) (a b : U32)",
    ),
];

pub fn square(source: &str, header: &str) -> Result<String, String> {
    replace_once(
        source,
        &format!("{header}\n"),
        &format!("{header} (_square : a.val = b.val)\n"),
    )
}

pub fn fourth_axiom(source: &str) -> Result<String, String> {
    let namespace = "\nnamespace VerifyZimtohrli.Extracted\n";
    let changed = replace_once(
        source,
        namespace,
        &format!("{namespace}axiom fourth : False\n"),
    )?;
    let changed = replace_once(
        &changed,
        "\n  exact ⟨rfl, .stop hi hj edge⟩\n",
        "\n  exact False.elim fourth\n",
    )?;
    // Only Comparator may report the forbidden dependency.
    Ok(changed
        .split_inclusive('\n')
        .filter(|s| !s.starts_with("#print axioms "))
        .collect())
}

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

// The caller masks comments and literals without moving source positions.
pub fn has_placeholder(code: &str) -> bool {
    code.split(|c| !word(c)).any(|token| {
        // Lean ends a numeral without a space, as in `0sorry`.
        ["axiom", "admit", "sorry", "sorryAx", "native_decide"]
            .iter()
            .any(|keyword| {
                token.strip_suffix(keyword).is_some_and(|before| {
                    before.is_empty() || before.contains(|c: char| c.is_ascii_digit())
                })
            })
    })
}

pub fn proof_lines(code: &str, theorem: &str) -> Result<Range<u64>, &'static str> {
    let start = code
        .find(&format!("theorem {theorem} "))
        .ok_or("missing theorem")?;
    let body = start + code[start..].find(":= by").ok_or("missing proof")?;
    let first = code[..body].matches('\n').count() as u64 + 1;
    let mut stop = first + 1;
    for (i, line) in code[body..].lines().enumerate().skip(1) {
        // Only a declaration starts in the first column. A proof line is indented.
        if ["#print", "theorem", "def", "end"].iter().any(|&token| {
            line.strip_prefix(token)
                .is_some_and(|tail| !tail.starts_with(word))
        }) {
            return Ok(first..stop);
        }
        // Exclude blank lines and masked comments before the next declaration.
        if !line.trim().is_empty() {
            stop = first + i as u64 + 1;
        }
    }
    Err("cannot locate end of proof")
}

pub fn proof_failure(data: &str) -> bool {
    let data = data.to_ascii_lowercase();
    data.contains("unsolved goals")
        || data.contains("omega could not prove")
        || data.contains("omega did not find")
        || data.contains("scalar_tac failed to prove the goal")
        || data.starts_with("step failed: could not find")
        || data.split('\n').any(|line| {
            line.split_once("tactic ")
                .is_some_and(|(_, rest)| rest.contains("failed"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROOF: &str = include_str!("StepRefinement.lean");

    #[test]
    fn each_mistake_changes_one_place() {
        let original = include_str!("../src/alignment_step.rs");
        for mutant in &MUTANTS {
            let changed = mutant.apply(original).unwrap();
            assert_ne!(changed, original);
            assert_eq!(changed.replacen(mutant.new, mutant.old, 1), original);
            assert!(mutant.apply(&original.repeat(2)).is_err());
            assert!(proof_lines(PROOF, mutant.theorem).is_ok());
        }
    }

    #[test]
    fn change_both_statements_and_isolate_the_forbidden_axiom() {
        for (_, header) in WEAKENED {
            for input in [PROOF, include_str!("StepChallenge.lean")] {
                let weaker = square(input, header).unwrap();
                assert_eq!(weaker.replace(" (_square : a.val = b.val)", ""), input);
                assert!(square(&weaker, header).is_err());
            }
        }
        let changed = fourth_axiom(PROOF).unwrap();
        assert!(changed.contains("axiom fourth : False"));
        assert!(changed.contains("exact False.elim fourth"));
        assert!(!changed.contains("#print"));
        assert!(!changed.contains("#print") && !changed.contains("_square"));
        assert!(fourth_axiom(&changed).is_err());
    }

    #[test]
    fn only_errors_in_the_named_proof_count() {
        let code = "theorem step_one\n  : True := by\n  fail\n\n    \ntheorem step_two : True := by\n  fail\nend A";
        assert_eq!(
            proof_lines(code, "step_one").unwrap_err(),
            "missing theorem"
        );
        let code = code.replacen("step_one", "step_one ", 1);
        assert_eq!(proof_lines(&code, "step_one").unwrap(), 2..4);
        assert_eq!(proof_lines(&code, "step_two").unwrap(), 6..8);
        assert!(proof_lines(code.strip_suffix("end A").unwrap(), "step_two").is_err());
        assert!(proof_failure("Tactic 'omega' failed"));
        assert!(proof_failure("unsolved goals\ncase positive"));
        assert!(proof_failure(
            "Step failed: could not find a theorem to apply"
        ));
        assert!(!proof_failure("unknown identifier"));
        assert!(!proof_failure("tactic foo\nunrelated command failed"));
        assert!(!has_placeholder("#print axioms foo"));
        assert!(has_placeholder("by exact Lean.sorryAx"));
    }
}
