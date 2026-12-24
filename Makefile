.DEFAULT_GOAL := help
.PHONY: help test verify check deploy release-verify

OUT_DIR ?=

# Compile only the dependency-free receipt reader. Cargo runs on the worker.
help test verify deploy: target/suite
	@target/suite "$@"

RUSTC ?= rustc
target/suite: src/bin/suite.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$<" -o "$@"

target/context: scripts/context.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$(CURDIR)/$<" -o "$@"

check: verify

.PHONY: verify-extraction
verify-extraction:
	@bakery ci-wait -workflow "Rust alignment step extraction"

release-verify:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make release-verify runs on a Linux devbox or CI worker, not $$(uname -s); run it through devbox run or use make verify" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/release_bootstrap.rs -o target/release_bootstrap
	@OUT_DIR="$(OUT_DIR)" target/release_bootstrap

# The offline form of .github/workflows/extraction.yml. It needs DEVBOX_DATA_DIR and
# MATHLIB_CACHE_DIR; docs/extraction.md lists the inputs. BLOCKED exits 2.
.PHONY: extraction extraction-help
help: extraction-help
extraction-help:
	@echo "make extraction re-extracts the Rust alignment step offline and checks the Lean proof and its mutation."
extraction:
	@command -v $(RUSTC) >/dev/null || { echo "BLOCKED make extraction: missing tool $(RUSTC)" >&2; exit 2; }
	@mkdir -p target
	@RUSTUP_AUTO_INSTALL=0 $(RUSTC) --edition=2024 scripts/extraction_preflight.rs -o target/extraction_preflight || { echo "BLOCKED make extraction: rustc cannot build the preflight" >&2; exit 2; }
	@target/extraction_preflight

.PHONY: rust-tests
rust-tests:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make rust-tests runs on a Linux devbox, not $$(uname -s); run it through devbox run" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/rust_tests.rs -o target/rust_tests
	@target/rust_tests

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make rust-tests runs the ordinary Rust tests on a Linux devbox with the pinned toolchain, checked by SHA-256."
	@echo "make release-verify runs offline Rust tests, Lean model/checks, extraction and native smoke on a Linux devbox and writes a SHA-256-pinned receipt."
	@echo "make verify-extraction reads the separate hosted proof on changes to the alignment step."
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

.PHONY: cite update-citation check-deps audit
cite:
	@cargo run --quiet --locked --bin citation -- --bibtex

update-citation:
	@cargo run --quiet --locked --bin citation -- --write

check-deps:
	@cargo run --quiet --locked --bin dependencies

audit:
	@cargo run --quiet --locked --bin dependencies -- --audit

# Checks of the verdict rules. Both need tools already staged on the worker. They
# fetch the locked crates first and then build offline.
.PHONY: kani mutants verdict-help
kani:
	@command -v $(RUSTC) >/dev/null || { echo "BLOCKED make kani: rustc is not on PATH" >&2; exit 2; }
	@cargo fetch --locked || { echo "BLOCKED make kani: cargo fetch --locked failed" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/kani_gate.rs -o target/kani_gate
	@target/kani_gate

mutants:
	@command -v $(RUSTC) >/dev/null || { echo "BLOCKED make mutants: rustc is not on PATH" >&2; exit 2; }
	@cargo fetch --locked || { echo "BLOCKED make mutants: cargo fetch --locked failed" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/mutants_gate.rs -o target/mutants_gate
	@target/mutants_gate $(FILES)

help: verdict-help
verdict-help:
	@echo "make kani proves the verdict rules on non-finite, subnormal and zero inputs with Kani 0.68.0; planted mistakes must fail."
	@echo "make mutants FILES='src/compare.rs ...' audits those files with cargo-mutants 27.1.0; survivors, timeouts and zero caught mutants fail."

# Bounded fuzzing of the verdict readers on a devbox, offline, with a planted-mistake control.
TARGET ?=
RUNS ?=
.PHONY: fuzz fuzz-help
fuzz:
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/fuzz.rs -o target/fuzz_driver
	@target/fuzz_driver "$(TARGET)" "$(RUNS)"
help: fuzz-help
fuzz-help:
	@echo "make fuzz TARGET=comparison|receipt|reference_summary|test_tally [RUNS=100000] fuzzes one verdict reader on a Linux devbox."
