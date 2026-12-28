//! What differs between this verifier and turian/verify2fmodel in the files that both share.
//! `scripts/shared_files.rs` lists those files. Only the standard library may appear here,
//! because plain `rustc` builds some of them. Each program reads only some of these values.
#![allow(dead_code)]

pub const PACKAGE: &str = "verifyzimtohrli";
/// The repository that holds the same shared files.
pub const SIBLING: &str = "verify2fmodel";

/// For `scripts/rust_tests.rs`: each manifest has its own Cargo.lock.
pub const TEST_MANIFESTS: &[&str] = &["Cargo.toml"];

/// Rust checks that need more than `cargo test` and crates.io.
pub const TESTS_NOT_RUN: &[(&str, &str)] = &[
    ("scripts/context.rs", "hosted CI compiles it outside Cargo"),
    (
        "weekly",
        "the weekly workflow runs its fuzzing and property tests",
    ),
    (
        "fuzz",
        "make fuzz runs its libFuzzer targets; their logic is an ordinary test",
    ),
    ("extraction", "make extraction checks it with the Lean proof about it"),
    ("Lean checks", "they need Lean and Mathlib downloads"),
];

/// For `scripts/check_lake.rs`.
pub mod lake {
    /// The folder of the Lean libraries. `Challenge.lean` is at the root in both repositories.
    pub const SOURCE_DIR: Option<&str> = None;
    /// The first one holds `NAMESPACE`, or imports it.
    pub const DEFAULT_TARGETS: &[&str] = &["VerifyZimtohrli", "PaperChannels"];
    pub const OTHER_LIBS: &[&str] = &["Challenge", "Stress"];
    /// Libraries that the default target builds because it imports them.
    pub const IMPORTED_LIBS: &[&str] = &[];
    /// Files that the libraries read while they build.
    pub const DATA_FILES: &[&str] = &[];
    /// The control renames this theorem and requires a consumer to notice.
    pub const RENAMED_LIB: &str = "VerifyZimtohrli";
    pub const RENAMED_THEOREM: &str = "mutual_zero_substitution";
    pub const NAMESPACE: &str = "VerifyZimtohrli";
    /// How many `#check` lines follow, so that losing one is a deliberate change.
    pub const CONSUMER_CHECK_COUNT: usize = 2;
    /// What a consumer checks after it imports the first default target.
    pub const CONSUMER_CHECKS: &str = "\
#check (VerifyZimtohrli.choose : Nat → Nat → Nat → VerifyZimtohrli.Move)
#check @VerifyZimtohrli.mutual_zero_substitution

example : VerifyZimtohrli.choose 1 2 3 = .diagonal := by decide
";
}
