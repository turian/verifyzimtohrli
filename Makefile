.DEFAULT_GOAL := help
.PHONY: help test verify check deploy release-verify

OUT_DIR ?=

# Compile only the dependency-free receipt reader. Cargo runs on the worker.
help test verify deploy: target/suite
	@target/suite "$@"

RUSTC ?= rustc
target/suite: src/bin/suite.rs scripts/ci_jobs.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$<" -o "$@"

target/context: scripts/context.rs scripts/context_sources.rs scripts/product.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$(CURDIR)/$<" -o "$@"

check: verify

.PHONY: verify-extraction
verify-extraction:
	@bakery ci-wait -workflow "Rust alignment step extraction"

# Remove an earlier receipt before anything can stop the run. We find its directory as
# scripts/receipt_dir.rs does. make exports OUT_DIR, so the shell never parses its value.
release-verify:
	@for dir in "$$OUT_DIR" "$$DEVBOX_OUT_DIR" "$$DEVBOX_DATA_OUT" target/release-verify; do \
	    dir=$${dir#"$${dir%%[![:space:]]*}"}; dir=$${dir%"$${dir##*[![:space:]]}"}; \
	    test -z "$$dir" || break; \
	done; \
	rm -f -- "$$dir/release-verify.json" "$$dir/release-verify.sha256" || \
	    { echo "BLOCKED make release-verify: cannot remove the earlier receipt" >&2; exit 2; }
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make release-verify runs on a Linux devbox or CI worker, not $$(uname -s); run it through devbox run or use make verify" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/release_bootstrap.rs -o target/release_bootstrap || \
	    { echo "BLOCKED make release-verify: $(RUSTC) cannot build the bootstrap" >&2; exit 2; }
	@target/release_bootstrap

# Fetch the locked crates from crates.io. Everything after this runs offline.
define fetch_crates
@RUSTUP_AUTO_INSTALL=0 cargo fetch --quiet --locked --manifest-path $(1) || \
    { echo "BLOCKED make $@: cargo fetch --locked failed for $(1:.toml=.lock)" >&2; exit 2; }
endef

# The offline form of .github/workflows/extraction.yml. It needs DEVBOX_DATA_DIR and
# MATHLIB_CACHE_DIR; docs/extraction.md lists the inputs. BLOCKED exits 2.
.PHONY: extraction extraction-help
help: extraction-help
extraction-help:
	@echo "make extraction fetches the locked crates, then re-extracts the Rust alignment step offline and checks the Lean proof and its mutation."
extraction:
	@command -v $(RUSTC) >/dev/null || { echo "BLOCKED make extraction: missing tool $(RUSTC)" >&2; exit 2; }
	$(call fetch_crates,Cargo.toml)
	@mkdir -p target
	@RUSTUP_AUTO_INSTALL=0 $(RUSTC) --edition=2024 scripts/extraction_preflight.rs -o target/extraction_preflight || { echo "BLOCKED make extraction: rustc cannot build the preflight" >&2; exit 2; }
	@target/extraction_preflight

.PHONY: rust-tests
rust-tests:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make rust-tests runs on a Linux devbox, not $$(uname -s); run it through devbox run" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/rust_tests.rs -o target/rust_tests
	@target/rust_tests

# Checks that fetch the locked crates and then run offline. A failed fetch, or a missing or
# wrong-version tool or input, prints BLOCKED and exits 2.
# lean-proof builds the default Lean targets and Stress and audits their axioms.
# reference-differential needs REFERENCE_INPUTS, a directory of pre-staged pinned inputs.
# Set SEED and CASES to replay. PLANT=1 plants a mistake that must fail either target.
.PHONY: lean lean-proof reference-differential offline-help
help: offline-help
offline-help:
	@echo "make lean-proof (or lean) fetches the locked crates, then builds the Lean targets and Stress offline and audits their axioms."
	@echo "make reference-differential compares the pinned wheel with pinned Google on fresh inputs from REFERENCE_INPUTS."
	@echo "make surface-matrix scores common pairs through six upstream interfaces built from REFERENCE_INPUTS."

lean: lean-proof

# Both targets compile Rust before their own checks, so check the compiler and linker here.
RUST_PIN = $(shell sed -n 's/^channel = "\(.*\)"$$/\1/p' rust-toolchain.toml)
define need_build_tools
@command -v cc >/dev/null || { echo "BLOCKED make $@: missing tool cc" >&2; exit 2; }
@test "$$(RUSTUP_AUTO_INSTALL=0 $(RUSTC) --version 2>/dev/null | cut -d' ' -f2)" = "$(RUST_PIN)" || \
    { echo "BLOCKED make $@: need $(RUSTC) $(RUST_PIN)" >&2; exit 2; }
endef

lean-proof:
	$(need_build_tools)
	$(call fetch_crates,Cargo.toml)
	@mkdir -p target
	@RUSTUP_AUTO_INSTALL=0 $(RUSTC) --edition=2024 scripts/lean_proof.rs -o target/lean_proof
	@PLANT="$(PLANT)" target/lean_proof

reference-differential:
	$(need_build_tools)
	$(call fetch_crates,Cargo.toml)
	@RUSTUP_AUTO_INSTALL=0 cargo build --quiet --locked --offline --bin build_reference --bin reference_differential
	@REFERENCE_INPUTS="$(REFERENCE_INPUTS)" SEED="$(SEED)" CASES="$(CASES)" PLANT="$(PLANT)" \
	    target/debug/reference_differential

# surface-matrix needs REFERENCE_INPUTS too, with the downloads of pins.json and
# observe_google_scores.py. It writes target/surface-matrix.json before the verdict.
.PHONY: surface-matrix
surface-matrix:
	$(need_build_tools)
	$(call fetch_crates,Cargo.toml)
	@RUSTUP_AUTO_INSTALL=0 cargo build --quiet --locked --offline --bin build_reference --bin surface_matrix
	@REFERENCE_INPUTS="$(REFERENCE_INPUTS)" target/debug/surface_matrix

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make rust-tests runs the ordinary Rust tests on a Linux devbox with the pinned toolchain, checked by SHA-256."
	@echo "make release-verify runs offline Rust tests, Lean model/checks, extraction and native smoke on a Linux devbox and writes a SHA-256-pinned receipt."
	@echo "make cli-reuse reproduces the repeated rows and reused reference of Google's compare command on a Linux devbox."
	@echo "make verify-extraction reads the separate hosted proof on changes to the alignment walk."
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
	$(call fetch_crates,Cargo.toml)
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/kani_gate.rs -o target/kani_gate
	@target/kani_gate

mutants:
	@command -v $(RUSTC) >/dev/null || { echo "BLOCKED make mutants: rustc is not on PATH" >&2; exit 2; }
	$(call fetch_crates,Cargo.toml)
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/mutants_gate.rs -o target/mutants_gate
	@target/mutants_gate $(FILES)

help: verdict-help
verdict-help:
	@echo "make kani proves the verdict rules on non-finite, subnormal and zero inputs with Kani 0.68.0; planted mistakes must fail."
	@echo "make mutants FILES='src/compare.rs ...' audits those files with cargo-mutants 27.1.0; survivors, timeouts and zero caught mutants fail, and so does a run in which more than a tenth do not compile."

# Bounded fuzzing of the verdict readers on a devbox, with a planted-mistake control.
# We fetch both lockfiles first; the build and the run are offline.
TARGET ?=
RUNS ?=
.PHONY: fuzz fuzz-help
fuzz:
	$(call fetch_crates,Cargo.toml)
	$(call fetch_crates,fuzz/Cargo.toml)
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/fuzz.rs -o target/fuzz_driver
	@target/fuzz_driver "$(TARGET)" "$(RUNS)"
help: fuzz-help
fuzz-help:
	@echo "make fuzz TARGET=comparison|receipt|reference_summary|test_tally [RUNS=100000] fuzzes one verdict reader on a Linux devbox."

# Shrinking search against pinned Google on a rented GPU, before a release or after a change of
# the reference pin. We plant the mistakes, torchzimtohrli's launcher observes and we judge.
# TORCH is a torchzimtohrli checkout. OUT is a new private directory for the observations.
EXAMPLES ?= 200
.PHONY: differential-fuzz differential-fuzz-help
differential-fuzz:
	@test -n "$(TORCH)" -a -n "$(OUT)" || { echo "BLOCKED set TORCH to a torchzimtohrli checkout and OUT to a new directory" >&2; exit 2; }
	@test ! -e "$(OUT)" || { echo "BLOCKED $(OUT) exists" >&2; exit 2; }
	$(call fetch_crates,Cargo.toml)
	@cargo build --quiet --locked --offline --bin differential-fuzz
	@cargo run --quiet --locked --offline --bin differential-fuzz -- mutate "$(TORCH)/src/torchzimtohrli" "$(OUT)/mistakes"
	@cd "$(TORCH)" && uv run --script tools/pyohrli_fuzz/modal_fuzz.py --run --mode shrink --cpu 5 --memory 16384 --timeout 3600 \
	    --shrink-examples "$(EXAMPLES)" $(if $(SEED),--seed "$(SEED)") --mutants "$(abspath $(OUT))/mistakes" --output "$(abspath $(OUT))/observations"
	@cargo run --quiet --locked --offline --bin differential-fuzz -- check "$(TORCH)/src/torchzimtohrli" "$(OUT)/observations" cuda
help: differential-fuzz-help
differential-fuzz-help:
	@echo "make differential-fuzz TORCH=CHECKOUT OUT=NEW_DIR [EXAMPLES=200] [SEED=N] rents an L4 and searches for shrinkable differences from pinned Google."

.PHONY: cli-reuse
cli-reuse:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make cli-reuse runs on a Linux devbox; run it through devbox run" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/cli_reuse.rs -o target/cli_reuse
	@target/cli_reuse
