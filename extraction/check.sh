#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${AENEAS_BACKEND:?expected the built Lean backend}"
work=$(mktemp -d "${RUNNER_TEMP:?}/walk-step.XXXXXX")
lake env python3 -I -B "$here/check_step.py" "$work"
bash "$here/compare_step.sh" "$work"
