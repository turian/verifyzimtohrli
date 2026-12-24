//! Mutations and failure witnesses for the extracted step.

use std::ops::Range;

fn replace_once(text: &str, old: &str, new: &str) -> Result<String, String> {
    if text.matches(old).count() != 1 {
        return Err(format!("expected exactly one occurrence of {old:?}"));
    }
    Ok(text.replacen(old, new, 1))
}

pub fn mutant(source: &str) -> Result<String, String> {
    replace_once(source, "if rd {", "if !rd {")
}

pub fn square(source: &str) -> Result<String, String> {
    let header = "\ntheorem step_interior (c : Grid) (i j a b : U32)";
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
        matches!(
            token,
            "axiom" | "admit" | "sorry" | "sorryAx" | "native_decide"
        )
    })
}

pub fn interior_lines(code: &str) -> Result<Range<u64>, &'static str> {
    let start = code
        .find("theorem step_interior")
        .ok_or("missing step_interior")?;
    let body = start
        + code[start..]
            .find(":= by")
            .ok_or("missing interior proof")?;
    let first = code[..body].matches('\n').count() as u64 + 1;
    let mut stop = first + 1;
    for (i, line) in code[body..].lines().enumerate().skip(1) {
        let line = line.trim_start();
        if ["#print", "theorem", "end"].iter().any(|&token| {
            line.strip_prefix(token)
                .is_some_and(|tail| !tail.starts_with(word))
        }) {
            return Ok(first..stop);
        }
        // Exclude blank lines and masked comments before the next declaration.
        if !line.is_empty() {
            stop = first + i as u64 + 1;
        }
    }
    Err("cannot locate end of interior proof")
}

pub fn proof_failure(data: &str) -> bool {
    let data = data.to_ascii_lowercase();
    data.contains("unsolved goals")
        || data.contains("omega could not prove")
        || data.contains("omega did not find")
        || data.contains("scalar_tac failed to prove the goal")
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
    fn exactly_one_rust_branch_changes() {
        let original = include_str!("../src/alignment_step.rs");
        let changed = mutant(original).unwrap();
        assert_eq!(changed.replace("if !rd {", "if rd {"), original);
        assert!(mutant(&changed).is_err());
        assert!(mutant(&original.repeat(2)).is_err());
    }

    #[test]
    fn change_both_statements_and_isolate_the_forbidden_axiom() {
        for input in [PROOF, include_str!("StepChallenge.lean")] {
            let weaker = square(input).unwrap();
            assert_eq!(weaker.replace(" (_square : a.val = b.val)", ""), input);
            assert!(square(&weaker).is_err());
        }
        let changed = fourth_axiom(PROOF).unwrap();
        assert!(changed.contains("axiom fourth : False"));
        assert!(changed.contains("exact False.elim fourth"));
        assert!(!changed.contains("#print"));
        assert!(!changed.contains("#print") && !changed.contains("_square"));
        assert!(fourth_axiom(&changed).is_err());
    }

    #[test]
    fn only_interior_proof_errors_count() {
        let code = "theorem step_interior\n  : True := by\n  fail\n\n    \ntheorem step_boundary";
        assert_eq!(interior_lines(code).unwrap(), 2..4);
        assert!(interior_lines(&code[..code.find("theorem step_boundary").unwrap()]).is_err());
        assert!(proof_failure("Tactic 'omega' failed"));
        assert!(proof_failure("unsolved goals\ncase positive"));
        assert!(!proof_failure("unknown identifier"));
        assert!(!proof_failure("tactic foo\nunrelated command failed"));
        assert!(!has_placeholder("#print axioms foo"));
        assert!(has_placeholder("by exact Lean.sorryAx"));
    }
}
