.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

# Compile only the dependency-free receipt reader. Cargo runs on the worker.
help test verify deploy:
	@set -eu; dir=$$(mktemp -d); trap 'rm -f "$$dir/suite"; rmdir "$$dir"' EXIT; \
	rustc --edition=2024 src/bin/suite.rs -o "$$dir/suite"; \
	"$$dir/suite" "$@"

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

.PHONY: cite update-citation check-deps audit check-uv
cite update-citation check-deps audit: check-uv
check-uv:
	@test "$$(uv --version | cut -d' ' -f2)" = "0.13.10" || { echo "Expected uv 0.13.10" >&2; exit 2; }

cite:
	@uv run --no-build --script scripts/citation.py --bibtex

update-citation:
	@uv run --no-build --script scripts/citation.py --write

check-deps:
	@uv run --no-build --script scripts/dependencies.py

audit:
	@uv run --no-build --script scripts/dependencies.py --audit
