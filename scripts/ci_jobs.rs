//! The hosted jobs and steps that the suite and release readers both require.

pub type Jobs = &'static [(&'static str, &'static [&'static str])];

#[allow(dead_code)] // The release reader has no use for the name alone.
pub const REPLAY: &str = "Replay the model and reject a weaker theorem in a clean sandbox";

/// ci.yml splits its work over several runners. Its last job waits for the others.
pub const CI: Jobs = &[
    (
        "Rust tests and Lean build",
        &[
            "Run the checked-in fixtures without dependency downloads",
            "Check Lake package metadata and independent consumer import",
            "Check all tracked Markdown links",
        ],
    ),
    (
        "Rust tests in release and on i686",
        &["Run the Rust tests with release overflow checks and on i686"],
    ),
    ("Lean replay (restore)", &[REPLAY]),
    ("Lean replay (statements)", &[REPLAY]),
    (
        "Offline Rust tests and Lean model",
        &["Require the Rust tests and every replay shard"],
    ),
    (
        "Rust tests and Lean build on arm64",
        &["Run the Rust tests and Lean build on arm64"],
    ),
];

pub const NATIVE: Jobs = &[(
    "Native reference smoke",
    &[
        "Check the software citation and update policy",
        "Build pinned references and replay offline",
        "Replay the independent synthetic corpus",
        "Check exact repeatability in fresh native processes",
    ],
)];
