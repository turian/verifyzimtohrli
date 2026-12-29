# Replay the slowest wheel claims of workflows/pinned-claims.yml in five lanes, four at a time, from RUNNER_TEMP.
# Each lane computes on one thread. A lane edits its installed wheel, so each needs its own environment.
# The workflow checks these three published wheels against their hashes before we start.
WHEEL := torchzimtohrli-0.9.10-py3-none-any.whl
# Older releases that must still show their known failures. OLDER shows two in its front-end gradient.
KNOWN := torchzimtohrli-0.9.5-py3-none-any.whl
OLDER := torchzimtohrli-0.9.7-py3-none-any.whl
BIN := $(GITHUB_WORKSPACE)/verifier/target/debug
PATH_TOOLS := $(GITHUB_WORKSPACE)/path-observer/tools/verification
# Output appears when a lane ends, so end a stuck lane before the job limit hides its log.
LIMIT := timeout 400
INSTALL := uv pip install --no-deps --no-index --reinstall --python

.DELETE_ON_ERROR:
.PHONY: all laws gradients paths older loops
all: laws gradients paths older loops

%/env/$(WHEEL):
	mkdir -p "$(@D)"
	cd "$(GITHUB_WORKSPACE)/observers" && UV_PROJECT_ENVIRONMENT="$(RUNNER_TEMP)/$*/env" uv sync --locked --extra metrics --no-default-groups --no-install-project --python 3.13.18
	cp "published/$(WHEEL)" "$@"
	$(INSTALL) "$*/env/bin/python" "$@"

# Replay score laws, reject four installed faults and restore the 0.9.10 wheel.
# Then require the known wrong scores of 0.9.5.
laws: laws/env/$(WHEEL)
	VIRTUAL_ENV="$(RUNNER_TEMP)/laws/env" RUNNER_TEMP="$(RUNNER_TEMP)/laws" $(LIMIT) "$(BIN)/score-laws" "$(GITHUB_WORKSPACE)/law-observer/tools/verification"
	cp "published/$(KNOWN)" laws/env/
	$(INSTALL) laws/env/bin/python "laws/env/$(KNOWN)"
	VIRTUAL_ENV="$(RUNNER_TEMP)/laws/env" RUNNER_TEMP="$(RUNNER_TEMP)/laws" $(LIMIT) "$(BIN)/score-laws" "$(GITHUB_WORKSPACE)/law-observer/tools/verification" known-failure
	@echo "lane $@ passed"

# Check gradients from the published 0.9.10 wheel and reject three faulty gradient paths.
gradients: gradients/env/$(WHEEL)
	VIRTUAL_ENV="$(RUNNER_TEMP)/gradients/env" RUNNER_TEMP="$(RUNNER_TEMP)/gradients" $(LIMIT) "$(BIN)/installed-gradient" "$(GITHUB_WORKSPACE)/gradient-observer/tools"
	@echo "lane $@ passed"

# Compare installed paths with the proved walk on 0.9.5 and on 0.9.10, and reject four wrong walks.
# Then compare the hand-written front-end gradient of 0.9.10 with our own, and reject wrong ones planted in it.
paths:
	cp "published/$(KNOWN)" "published/$(WHEEL)" env/
	$(INSTALL) env/bin/python "env/$(KNOWN)"
	VIRTUAL_ENV="$(RUNNER_TEMP)/env" $(LIMIT) "$(BIN)/walk-paths" "$(PATH_TOOLS)" "$(KNOWN)"
	$(INSTALL) env/bin/python "env/$(WHEEL)"
	VIRTUAL_ENV="$(RUNNER_TEMP)/env" $(LIMIT) "$(BIN)/walk-paths" "$(PATH_TOOLS)" "$(WHEEL)"
	VIRTUAL_ENV="$(RUNNER_TEMP)/env" $(LIMIT) "$(BIN)/front-end-gradient" "$(GITHUB_WORKSPACE)/front-end-observer/tools/verification" "$(WHEEL)"
	rm "env/$(KNOWN)" "env/$(WHEEL)"
	@echo "lane $@ passed"

# Do the same with the front-end gradient of 0.9.7, and require its two known failures.
older: older/env/$(WHEEL)
	cp "published/$(OLDER)" older/env/
	$(INSTALL) older/env/bin/python "older/env/$(OLDER)"
	VIRTUAL_ENV="$(RUNNER_TEMP)/older/env" RUNNER_TEMP="$(RUNNER_TEMP)/older" $(LIMIT) "$(BIN)/front-end-gradient" "$(GITHUB_WORKSPACE)/front-end-observer/tools/verification" "$(OLDER)" known-failure
	@echo "lane $@ passed"

# Compare the C loops of 0.9.10 with its PyTorch loops, bit by bit, and reject three planted mistakes.
loops: loops/env/$(WHEEL)
	VIRTUAL_ENV="$(RUNNER_TEMP)/loops/env" RUNNER_TEMP="$(RUNNER_TEMP)/loops" $(LIMIT) "$(BIN)/cpu-loops" "$(GITHUB_WORKSPACE)/loops-observer/tools/verification" "$(WHEEL)"
	@echo "lane $@ passed"
