# Replay the slowest wheel claims of workflows/pinned-claims.yml in three lanes, from RUNNER_TEMP.
# Each lane computes on one thread. A lane edits its installed wheel, so each needs its own environment.
WHEEL := torchzimtohrli-0.9.5-py3-none-any.whl
BIN := $(GITHUB_WORKSPACE)/verifier/target/debug
PATH_TOOLS := $(GITHUB_WORKSPACE)/path-observer/tools/verification
# Output appears when a lane ends, so end a stuck lane before the job limit hides its log.
LIMIT := timeout 240

.DELETE_ON_ERROR:
.PHONY: all laws gradients paths
all: laws gradients paths

%/env/$(WHEEL):
	mkdir -p "$(@D)"
	cd "$(GITHUB_WORKSPACE)/observers" && UV_PROJECT_ENVIRONMENT="$(RUNNER_TEMP)/$*/env" uv sync --locked --extra metrics --no-default-groups --no-install-project --python 3.13.18
	cp "env/$(WHEEL)" "$@"
	uv pip install --python "$*/env/bin/python" --no-deps --no-index --reinstall "$@"

# Replay score laws, reject four installed faults and restore the 0.9.5 wheel.
laws: laws/env/$(WHEEL)
	VIRTUAL_ENV="$(RUNNER_TEMP)/laws/env" RUNNER_TEMP="$(RUNNER_TEMP)/laws" $(LIMIT) "$(BIN)/score-laws" "$(GITHUB_WORKSPACE)/law-observer/tools/verification"
	@echo "lane $@ passed"

# Check gradients from the published 0.9.5 wheel and reject three faulty gradient paths.
gradients: gradients/env/$(WHEEL)
	VIRTUAL_ENV="$(RUNNER_TEMP)/gradients/env" RUNNER_TEMP="$(RUNNER_TEMP)/gradients" $(LIMIT) "$(BIN)/installed-gradient" "$(GITHUB_WORKSPACE)/gradient-observer/tools"
	@echo "lane $@ passed"

# Compare installed paths with the proved walk on 0.9.5 and on main, and reject four wrong walks.
# Then compare the hand-written front-end gradient on main with our own, and reject five wrong ones.
# This lane replaces the published wheel, so it waits until the other lanes have copied it.
paths: laws/env/$(WHEEL) gradients/env/$(WHEEL)
	VIRTUAL_ENV="$(RUNNER_TEMP)/env" $(LIMIT) "$(BIN)/walk-paths" "$(PATH_TOOLS)" "$(WHEEL)"
	rm "env/$(WHEEL)"
	uv build --no-sources --wheel --out-dir env "$(GITHUB_WORKSPACE)/path-product"
	echo "a3f5c73f041c789de64dfbe634adcee7c5a64e222a36a26a588d680cdbd1da0f  env/$(WHEEL)" | sha256sum --strict --check
	uv pip install --python env/bin/python --no-deps --no-index --reinstall "env/$(WHEEL)"
	VIRTUAL_ENV="$(RUNNER_TEMP)/env" $(LIMIT) "$(BIN)/walk-paths" "$(PATH_TOOLS)" "$(WHEEL)"
	VIRTUAL_ENV="$(RUNNER_TEMP)/env" $(LIMIT) "$(BIN)/front-end-gradient" "$(GITHUB_WORKSPACE)/front-end-observer/tools/verification" "$(WHEEL)"
	rm -f "env/$(WHEEL)"
	@echo "lane $@ passed"
