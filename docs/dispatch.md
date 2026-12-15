# Which target executed the scoring code?

For [V03](https://github.com/turian/verifyzimtohrli/issues/2) we check the
[Google extension and direct probe](../adapters/reference/build.sh) on the
hosted worker. The probe's own compiler flags alone cannot establish which
target setuptools selected for the extension.

We retain the extension compiler's preprocessed `zimtohrli.ii` beside its
object. [Highway's single-target expansion](https://github.com/google/highway/blob/7fff3c667fb62475cdfb2b6c441452c8223c1a67/hwy/highway.h#L495-L510)
must select `N_SSE2` at all eight calls. We check their names in source order,
including both NSIM calls, and require both linker maps to load that same
scoring object. We separately preprocess the upstream translation unit with
the direct probe's flags. Adding `-mssse3` must change the selection to
`N_SSSE3` and fail comparison. We repeat the original comparison afterward.

The [check](../adapters/reference/dispatch.py) writes `dispatch.json` in the
private stage. After sealing the build, we require the extension and probe
digests to agree across `dispatch.json`, `built.json` and the two binaries.
We also match the selected target to the build manifest. We change one digit
of each binary digest in the dispatch receipt in turn, require rejection for
that file and repeat the original comparison. We leave both receipts and
binaries untouched.

At seal time we also recompute the hashes of `source/cpp/zimt/zimtohrli.cc`,
the single `zimtohrli.o` in the setuptools build tree and its adjacent
`zimtohrli.ii`. Only the dispatch receipt records these three hashes.
The direct probe's separate preprocessing streams to the checker, so we
retain its command and target but cannot rehash that stream.

We run `python3 -I -B adapters/reference/test_dispatch.py` without downloads
or a compiler. We independently substitute the five files, their recorded
digests, the build's binary digests and the selected target, then restore
each input. These small controls exercise the checker. We measure the actual
compiler inputs and link maps in the hosted build.

We can repeat the digest and target comparisons on a retained stage with
`python3 -I adapters/reference/dispatch.py --check "$STAGE"`.
We establish no dispatch result for the opaque challenge wheel or the deployed application.
