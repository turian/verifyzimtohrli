#!/bin/bash
# Invoked in the digest-pinned GCC image with no network.
set -euo pipefail
trap 'echo "$LINENO" > /stage/build-failure-line' ERR
python=/stage/python/bin/python3.13
# Check the mounted adapter layout before compiling the native code.
"$python" -I -B -c 'import sys; sys.path.insert(0, "/adapter"); import observe'
install=("$python" -I -m pip install --isolated --no-index --no-deps --no-compile --no-cache-dir)
"${install[@]}" numpy-*.whl scipy-*.whl
"${install[@]}" --target /stage/challenge_era zimtohrli-*.whl
"${install[@]}" --target /stage/build-tools setuptools-*.whl

cd /stage/source
# Use the pristine setup.py build tree so the independent C++ probe can
# link exactly the same object files without linking the Python wrapper.
export CC=gcc CXX=g++
# Preserve the preprocessor output consumed by the extension compiler and
# the object list from each link. The upstream translation unit stays pristine.
CXXFLAGS="$CXXFLAGS -save-temps=obj" LDFLAGS="-Wl,-Map=/stage/extension.map" \
    PYTHONPATH=/stage/build-tools "$python" setup.py build --build-lib /stage/google_latest
mapfile -t objects < <(find build -name '*.o' ! -name pyohrli.o | sort)
read -ra flags <<< "$CXXFLAGS"
compile=(g++ -std=c++17 "${flags[@]}" -Icpp -Ithird_party/highway)
"${compile[@]}" -x c++ -fsyntax-only - <<'EOF'
#include "hwy/detect_targets.h"
static_assert(HWY_TARGETS == HWY_SSE2);
EOF
"${compile[@]}" /alignment/native.cc "${objects[@]}" -Wl,-Map=/stage/native.map -o /stage/native
"$python" -I -B /adapter/dispatch.py "${compile[@]}"

# The observer may log additional state. Its scoring output must be identical.
"$python" -I -B /alignment/trace.py cpp/zimt/zimtohrli.cc /tmp/trace.cc
mapfile -t common < <(find build -name '*.o' ! -name pyohrli.o ! -name zimtohrli.o | sort)
"${compile[@]}" /alignment/native.cc /tmp/trace.cc "${common[@]}" -o /tmp/observed
/stage/native > /tmp/pristine.json
/tmp/observed > /tmp/observed.json 2> /tmp/v09.jsonl
cmp /tmp/pristine.json /tmp/observed.json
"$python" -I -B /alignment/trace.py --check /tmp/v09.jsonl
cp /tmp/v09.jsonl /stage/v09.jsonl

# Compare one-shot and split frames against each unmodified call.
"$python" -I -B /filter/trace.py cpp/zimt/zimtohrli.cc /tmp/filter.cc
"${compile[@]}" /filter/native.cc "${objects[@]}" -o /tmp/filter-pristine
"${compile[@]}" /filter/native.cc /tmp/filter.cc "${common[@]}" -o /tmp/filter-observed
"$python" -I -B /filter/trace.py --check /stage/v07-v08.json
cd /stage
"$python" -I -B /adapter/observe.py --seal
"$python" -I -B /adapter/dispatch.py --check /stage
