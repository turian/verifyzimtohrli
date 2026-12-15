.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

# Compile only the dependency-free receipt reader. Cargo runs on the worker.
help test verify deploy:
	@set -eu; dir=$$(mktemp -d); trap 'rm -f "$$dir/suite"; rmdir "$$dir"' EXIT; \
	rustc --edition=2024 src/bin/suite.rs -o "$$dir/suite"; \
	"$$dir/suite" "$@"

check: verify
