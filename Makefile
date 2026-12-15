.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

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

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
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
