# Independent implementer walkthrough

We read [Alakuijala et al., arXiv:2509.26133v1](https://arxiv.org/pdf/2509.26133v1)
(30 September 2025, [submission record](https://arxiv.org/abs/2509.26133v1))
for [V02](https://github.com/turian/verifyzimtohrli/issues/3). We had the task
criteria and project instructions. We wrote this reading before seeing the
other reader’s draft, implementation, source audit, traces, suggested outputs
or differential results. We used the paper alone for algorithmic claims.
We did not follow its implementation links or import defaults from earlier
metrics. The examples below are our own conditional predictions.

We use **explicit** for a statement in the paper, **derived** for its
mathematical consequences, **interpreted** for a possible completion and
**unspecified** for a decision we would still have to make. We count samples,
frames and bins from zero in our examples.

## Can we construct a pair of spectrograms?

1. **Explicit** (§3, p. 2 and §3.3, p. 3). We take one reference channel
   and one degraded channel and process audio at 48 kHz. **Derived**. After
   resampling we can represent the pair as two real sequences of potentially
   different lengths, with sample spacing 1/48,000 s. **Unspecified**. We
   need the amplitude convention, rate converter, delay compensation, first
   sample time, endpoint extension and length rule. Even a single nonzero
   sample at the start of a 24 kHz clip can distinguish sample repetition
   from interpolation by the value at the next 48 kHz tick.

2. **Explicit** (§3.1, p. 2). We fan out each waveform into a third-order
   complex gammatone bank with 128 centers equally spaced on an ERB scale
   and a parallel 32-bin linear filter feeding a nonlinear resonator.
   Neighboring filters influence bandwidth. We read the raised parenthesis
   in the PDF as $C \approx 0.9996^{0.7323 B}$ for bandwidth $B$ in Hz.
   **Derived**. Evaluating the printed approximation at 100 and 200 Hz
   gives about 0.97113 and 0.94309. These are checks on the transcription,
   independent of which bandwidths a bank uses.
   **Unspecified**. We still need the grid endpoints, neighbor and edge
   rules, gain, state updates, initial conditions, decay after the last
   sample and the resonator’s output shape and point of combination.
   Section 3.2 names gammatone energy at the next step. We cannot infer
   how to combine the branches from the counts 128 and 32.

3. **Interpreted** (§§3.1–3.2, p. 2). We could store a complex vector
   $z[n]$ of length 128 per sample and form $|z_k[n]|^2$. An analytic
   sinusoid with magnitude 2 would give 4 under this convention and 2
   under a half-power convention for the corresponding real sinusoid.
   **Unspecified**. Neither the energy calibration nor an absolute
   acoustic reference follows from the word “energy”. This choice matters
   when a fixed noise floor is added later.

4. **Explicit** (§3.2, pp. 2–3). We reduce the energy stream to a target
   85 frames/s, spread across neighboring frequencies with a sigmoid,
   add a small floor, take a logarithm and scale by frequency. Each frame
   is a column. **Derived**. The nominal spacing is $9600/17$ samples.
   **Interpreted**. For contiguous frames beginning at sample zero, set
   boundary $m$ to either $\lfloor 9600m/17\rfloor$ or the nearest integer
   to $9600m/17$. Both cover 9,600 samples in 17 frames. Under half-open
   frame sums, a unit energy at index 564 alone lands in column 1 with
   flooring and column 0 with rounding. We inject this probe directly
   into the energy stream to avoid filter transients. A 9,601st sample
   also separates dropping a partial frame from emitting it.
   **Unspecified**. The paper supplies neither of these schedules, the
   reduction kernel, nor a rule for short or empty clips.

5. **Interpreted** (§3.2, pp. 2–3). If spreading preserves the 128 bins,
   we obtain a $128\times T$ array per channel. With spread energy $u$,
   positive bias $b$ and weight $w_k$, one reading gives
   $w_k\log((u+b)/q)$ for reference energy $q>0$. Raising $u$ from zero
   to $b$ then changes that entry by $w_k\log 2$. **Unspecified**. We
   need the sigmoid arguments and weights, treatment of edge bins, bias,
   log base, reference, multipliers and final bin count. In particular,
   silence does not establish a numerical zero for a column.

## Can we turn the columns into a score?

**Explicit** (§3.3, p. 3). We bring the two spectrogram maxima 82% closer,
align with a modified DTW and compute a modified NSIM similarity after
alignment. **Interpreted**. If the gap is linear in spectrogram units,
maxima 12 and 2 should finish 1.8 apart. Holding the first fixed gives
(12, 10.2), while preserving their midpoint gives (7.9, 6.1).
**Unspecified**. We need the adjustment domain, which signal moves and
how the change affects entries below each maximum. Matching the residual
gap alone would miss the difference.

**Explicit** (§3.3, p. 3). The search raises deltas to a power below one.
**Unspecified**. We need to know what a delta measures, its sign, the
exponent, allowed moves, bounds, start and finish, penalties, normalization,
tie rule and how repeated indices enter the patches. The intended preference
for less warping does not determine these choices.

**Interpreted control**. We can test one possible meaning without any
audio. We minimize a sum of nonnegative local costs from the top left to
the bottom right, counting both endpoints. Each move advances one row,
one column or both by one. We use this matrix of local costs.

$$
\begin{pmatrix}
0 & 1 & 100 & 100 \\
100 & 25 & 49 & 100 \\
100 & 100 & 25 & 1 \\
100 & 100 & 100 & 0
\end{pmatrix}
$$

**Derived under this control**. We enumerated all 63 paths by extending
each prefix by every in-bounds move until it reached (3, 3). With raw
costs the unique minimum is the diagonal at 50. With square roots applied
to individual costs, the unique minimum follows
$(0,0),(0,1),(1,2),(2,3),(3,3)$ at $1+7+1=9$, beating the diagonal at
10. Applying the square root to the total instead would preserve the raw
winner. Even when the exponent is positive and below one, the local
operation alone can favor *more* warping. We make no claim that a pair
of waveforms realizes this matrix.

**Unspecified** (§§2 and 3.3, pp. 2–3). We cannot compute even a constant
patch’s score without the patch geometry, boundary handling, statistics,
stabilizers, nonlinearities and pooling rule. Section 2 describes ViSQOL’s
mapping to a listening score. We find no such prescription for Zimtohrli.
**Explicit** (§3.3). The model yields similarity, while the command-line
tools can aggregate channel distances by an L2 norm. **Derived**. Given
distances 3 and 4, the norm is 5. **Unspecified**. We still need the
similarity-to-distance map, range, identity value, channel pairing and
behavior on mismatched counts.

## What can the reported results settle?

**Explicit** (§4, Table 1, pp. 3–4). We read four sets of correlations
with listener scores. For example, Zimtohrli’s reported Spearman value
on SQAM-POP-MUSIC is 0.94 for 30 pairs. On NISQA TEST P501 it is 0.70,
below the ViSQOL speech-mode value of 0.79. Comparisons depend on dataset,
mode and statistic. **Derived**. Even all three reported correlations
together cannot determine the score scale. Replacing every nonconstant
score vector $s$ by $2s+3$ preserves Pearson correlation, ranks and pairwise
order. We cannot recover per-pair outputs, paths or parameters from those
summaries. Section 5 places a fully differentiable variant in future work.
We have tested arithmetic consequences of our readings, without measuring
listener agreement, executable behavior or training performance.
