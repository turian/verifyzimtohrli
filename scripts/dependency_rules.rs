//! What `scripts/dependencies.rs` allows in this repository only. That file is the same in
//! turian/verify2fmodel, which has its own rules here.
use serde_json::Value;

/// Actions that we follow at a commit, whether or not it has a release.
/// CI uses the link checker of the other verifier between its releases.
pub const FOLLOWED_BY_COMMIT: &[&str] = &["turian/verify2fmodel"];

/// No workflow here checks out a candidate that its caller names, so each needs a full commit.
pub fn candidate_ref(_step: &Value, _job: &Value, _on: &Value) -> bool {
    false
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_caller_cannot_name_the_commit() {
        let workflow = "on:\n  workflow_call:\n    inputs:\n      source_sha: {type: string, required: true}\njobs:\n  check:\n    steps:\n      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1\n        with: {repository: turian/torchzimtohrli, ref: '${{ inputs.source_sha }}'}\n";
        let error = crate::Inventory::default().workflow(workflow).unwrap_err();
        assert!(error.to_string().contains("full commit"), "{error}");
    }

    #[test]
    fn link_checker_uses_the_exact_commit_in_osv() {
        let sha = "3d3c42e5aac5ba805825da76410c181273ba90b1";
        let repo = "turian/verify2fmodel";
        let mut inventory = crate::Inventory::default();
        inventory.actions.insert(repo.into(), sha.into());
        let (rows, queries) = crate::audit_queries(inventory, super::FOLLOWED_BY_COMMIT, |_| {
            panic!("unexpected tag lookup")
        })
        .unwrap();
        assert_eq!(rows, vec![("Git commit", repo.into(), sha.into())]);
        assert_eq!(queries, vec![serde_json::json!({"commit": sha})]);
    }

    #[test]
    fn every_followed_action_is_in_use() {
        let mut inventory = crate::Inventory::default();
        inventory.workflow(include_str!("../.github/workflows/ci.yml")).unwrap();
        for action in super::FOLLOWED_BY_COMMIT {
            assert!(inventory.actions.contains_key(*action), "{action}");
        }
    }
}
