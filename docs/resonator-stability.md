# How far can the two resonator states grow?

We budget ten minutes for this [resonator bounds study](https://github.com/turian/verifyzimtohrli/issues/22).
We restrict the question to one zero-initialized resonator, its filtered input
and the arithmetic of one update. We find an exact contraction in a weighted
norm for the real recurrence. A two-sample example already distinguishes
rounding each operation from rounding the exact result once.

## What enters the state?

We read [the pinned update](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81)
with $x_0=y_0=0$. We index the first input by $n=0$ and write

$$
x_{n+1}=a x_n+b y_n+u_n,\qquad y_{n+1}=y_n+x_{n+1}.
$$

We use the stored binary32 words as exact real coefficients. With
$D=2^{29}$ we have $a=520865184/D$ (`3f785e2d`) and
$b=-11861154/D$ (`bcb4fca2`). The assignments are linear in the old
state and input in real arithmetic. The comment about nonlinearity does
not identify a nonlinear operation in these assignments.

For the [32-tap window](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L333-L352)
we take $u_n=\sum_{j=0}^{31} h_j w_{n+j}$ with $|w_k|\le 1$ and
zero extension. The real dot product satisfies
$|u_n|\le U=\sum_j |h_j|=8857943235/2^{36}$.
In [Rust](../src/bin/resonator.rs) we transcribe the 32 binary32 words
as hexadecimal integers. We scale their
magnitudes by $2^{36}$, check integrality and sum the integers. We use the
first word of that same array for the leading impulse. The [regression
test](../tests/resonator.rs) checks the first word, the exact fraction
regardless of denominator and the SHA-256 digest of the ordered little-endian
taps. In the [tap-swap control](../src/bin/resonator.rs#L184-L195) we swap the last two
taps, require the same first word and bound but a different digest, then
restore the original order and repeat the check.

This bound allows arbitrary windows individually. Overlapping windows
constrain which sequences we can realize. We account for rounding in
the [reduction tree](#including-the-resonator-fir) separately.
[The caller](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L479-L496)
adds the direct FIR result to the returned $x_{n+1}$ outside the feedback
loop. We exclude the rotators, energy, loudness and pair scaling.

## A real-arithmetic envelope

Let $s=(x,y)^T$, $d=(1,1)^T$ and
$M=\left(\begin{smallmatrix}a&b\\a&1+b\end{smallmatrix}\right)$.
Then $s_{n+1}=Ms_n+d u_n$. We use

$$
Q(x,y)=a x^2+(1+b-a)xy-b y^2,\qquad \|s\|_Q=\sqrt{Q(x,y)}.
$$

The symmetric matrix of $Q$ has positive leading entry and determinant
$\Delta=-ab-(1+b-a)^2/4$. Here $4D^2\Delta=24695071149007868>0$,
so the square root defines a norm. Substitution gives $Q(Ms)=a Q(s)$
and $Q(d)=1$. The [Rust check](../src/bin/resonator.rs) clears denominators
and tests the first identity on $(1,0),(0,1),(1,1)$ in integer arithmetic.
These evaluations determine the two square coefficients and the cross
coefficient of the difference of the quadratic forms.

Put $r=\sqrt a<1$. The triangle inequality gives
$\|s_{n+1}\|_Q\le r\|s_n\|_Q+|u_n|$. Iteration from zero yields

$$
\|s_n\|_Q\le \sum_{j=0}^{n-1} r^{n-1-j}|u_j|
\le U\frac{1-r^n}{1-r}.
$$

Completing the square bounds $|x|$ and $|y|$ by the norm times
$\sqrt{-b/\Delta}$ and $\sqrt{a/\Delta}$ respectively. During $k$
zero-input steps the norm decays by exactly $r^k$. Individual coordinates
can grow during decay. Replacing only $a$ by $17/16$ keeps the corresponding
form positive definite and makes $r>1$. After a nonzero impulse this
control grows without bound in the real model.

## A rounding witness and a remaining obligation

We eliminate $x_n=y_n-y_{n-1}$ and independently carry $y_{-1}=y_0=0$ in
binary64, evaluating $y_{n+1}=(1+a+b)y_n-a y_{n-1}+u_n$.
For the [leading unit impulse](filter.md), $u_0=h_0$ (`bbf9d8ad`) and
all later inputs vanish. The first update sets both states to $h_0$.
Using the old $x$ in the second assignment would leave $y_1=0$.

At sample 1, the exact value $y_2=(1+a+b)h_0=-8562543113343443/2^{59}$
fits in binary64. Its nearest binary32 word is `bc735cb3`. Rounding
each binary32 product and sum separately gives `bc735cb4`. We keep
both predictions in the [test](../tests/resonator.rs). At later samples
the binary64 recurrence itself can round. Its discrepancy from binary32
is a diagnostic and supplies no acceptance tolerance.

For a rounded trajectory with the same input, let $e_n$ be its state
minus the real state. Let $\eta_n$ be the computed new $x$ minus the exact
first assignment on the rounded old state, and $\zeta_n$ the computed
new $y$ minus the exact sum of old $y$ and **computed** new $x$.
Then $e_{n+1}=M e_n+d\eta_n+(0,\zeta_n)^T$, hence

$$
\|e_{n+1}\|_Q\le r\|e_n\|_Q+|\eta_n|+\sqrt{-b}\,|\zeta_n|.
$$

### A bound for separate binary32 operations

We start both trajectories at zero and supply the same binary32 inputs
with $|u_n|\le U$. We assume round-to-nearest, ties to even, gradual
underflow and separate products and sums. For the stored stable coefficients
the [rational check](../scripts/resonator.py) verifies
$\sqrt a\le c=197/200$ and $\sqrt{-b}\le g=3/20$. Inside
$\|s\|_Q\le 9$, the coordinate bounds above give $|x|\le10$ and $|y|\le61$.

For an exact operand result of magnitude at most $t<2^{127}$, half the
binary32 spacing gives the conservative rounding bound
$E(t)=2^{-24}t+2^{-150}$. The second term covers subnormals.
We check the range before applying this bound. With $P=10a-61b$,
we accumulate the two product errors, then the errors in their sum and
the addition of the input. The last addition uses the rounded first state.

$$
\begin{aligned}
p &= E(10a)+E(-61b), & q &= p+E(P+p),\\
H &= q+E(P+q+U), & Z &= E(61+P+U+H).
\end{aligned}
$$

Thus $|\eta_n|\le H$ and $|\zeta_n|\le Z$. With $L=H+gZ$ we check
$9c+U+L\le9$, closing the induction on the rounded state. Summing the
geometric error bound gives $\|e_n\|_Q\le L/(1-c)<1/5000$ for every
step. This is a bound in the stated norm, with no distance tolerance.
In the [control](../tests/resonator.rs) we replace $U$ by $9(1-c)$.
The real enclosure still fits exactly, but the positive rounding term
invalidates this certificate. Restoring $U$ restores the bound.

### Including the resonator FIR

We compare the rounded state to the real recurrence driven by the exact
dot product on the **same binary32 waveform**. We assume 32 separately
rounded products and a binary reduction tree with 31 additions, using
each term once. An initial addition of a rounded product to zero is exact.
This covers the arithmetic model of the [non-fused dot product](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L91-L101)
without depending on the lane order.

Put $C=1+2^{-24}$. Each term passes through at most 32 roundings.
Each of the 63 operations can add an absolute error of $2^{-150}$,
amplified by at most 31 subsequent factors of $C$. Expanding the tree
and using the sum of absolute products, we bound the input error by

$$
F=(C^{32}-1)U+63\cdot 2^{-150} C^{31}.
$$

The same estimate bounds every subtree, and we check $U+F<1$ to exclude
overflow. We substitute $U+F$ for $U$ when bounding the rounded state
and its local error $L$. The difference between the two inputs contributes
another $F$ per step since $\|d\|_Q=1$. We check with exact fractions that
$(L+F)/(1-c)<1/5000$. The [test](../tests/resonator.rs) expands the
geometric sum independently and constructs an input bound for which
the same-input enclosure holds but the FIR term exhausts the remaining
margin. We then restore the pinned input bound.

Fused operations and flushing subnormals to zero remain outside this
calculation. We have not verified compiler lowering from this tree model.
We have no Lean proof or axiom audit for this study. The missing formal
step is to derive the norm inequality for the forced transition from
positive definiteness and the quadratic identity, then iterate it over
arbitrary finite input sequences. The integer checks cover the two fixed
coefficient choices only.

## How we reproduce the predictions

We use the header from the [staged Google source](../adapters/reference/README.md#reproduce-on-a-linux-x86-64-build-worker).
The [independent calculation](../scripts/resonator.py) checks its digest
against the [source manifest](../provenance/source.json), reads the two
coefficients and the complete resonator FIR. We read each `f`-suffixed
decimal tap as an exact fraction, round to 24 significant binary digits
with ties to even and sum the magnitudes exactly. For these 32 normal
taps we obtain the same words through binary64. The [rounding control](../tests/resonator.rs)
checks a decimal just above a midpoint where the two methods differ.
We can generate all six predictions with the Python
standard library alone. On a build worker with locked crates staged we can
also compare them with the Rust report. We use Bash with `pipefail` so
either a failed Rust producer or a failed Python comparison stops the run.

```bash
set -eo pipefail
header="$RUNNER_TEMP/zimt/source/cpp/zimt/zimtohrli.h"
python3 -I -B scripts/resonator.py "$header"
cargo test --locked --offline --bin resonator --test resonator
cargo run --locked --offline --bin resonator |
  python3 -I -B scripts/resonator.py "$header" --check --stage "$RUNNER_TEMP/zimt"
```

We use 565 samples for `leading` and 1024 for each direct-input control.
We hold $u=1/8$ throughout `sustained`, alternate its sign starting
positive in `alternating`, and turn it off after 128 samples in `decay`.
We apply it once followed by silence for `impulse` and `unstable`.
The level is a dyadic value close to the single-window ceiling. We make
no waveform realizability claim for these direct inputs.

We hash little-endian binary32 inputs and interleaved post-update $(x,y)$
words separately. In Python we round each product and addition with
`struct.pack("<f", value)` and unpack before the next operation. We report
the first numerical difference after rounding the scalar prediction to
binary32. For each coordinate we also find the first zero-based index
attaining its maximum absolute difference from the binary64 predictor.

We finish the predictions before reading any [native operands](filter.md).
With `--stage` we challenge the [taps command](filter.md#does-an-intermediate-binary64-conversion-change-a-tap)
with a copy of the header containing one extra space. We require a header
digest failure with no result, restore the exact bytes and compare both
reported FIR digests with our independent conversion. We check the trace
against the smoke receipt, source and unit impulse hashes. For the impulse
at sample 31 we reconstruct both ordered tap digests from the first 32
native rows, checking them against the recorded and predicted digests.
We compare both post-update state words at each
of the 565 samples in the shared leading impulse. We flip the low bit of
the captured second state at sample 564 in memory, require that exact
coordinate to fail, then restore the word and check again. The other
five direct-input trajectories remain predictions.
