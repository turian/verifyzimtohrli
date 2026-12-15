# What can we reconstruct from the preprint?

We can recover a sequence of operations and several numbers. We cannot compute
a unique score even for two short mono waveforms. In particular, we lack the
resonator equations, the link between the two paths, the alignment objective
and the final similarity formula. We keep those gaps visible in the clauses
below. [Predictions](predictions.md) gives pairs of choices that would make a
difference at specific stages.

## Authority and independence

We read Alakuijala et al., [*Zimtohrli: An Efficient Psychoacoustic Audio
Similarity Metric*, arXiv:2509.26133v1](https://arxiv.org/pdf/2509.26133v1),
30 September 2025. The [supplied URL](https://arxiv.org/pdf/2509.26133)
and versioned PDF returned identical bytes on 15 December 2026. We checked the
first-page stamp, five PDF pages and 243879 bytes. We obtained SHA-256
`6c77ff65c63dd5206f4e887531d63b37829e366530332370fef3443802ebe7e5`.
We exclude any later edition, conference revision and linked software.
Page numbers below count PDF pages from one. We read the typeset exponent
on p. 2, which can be lost in text extraction.

For [V02](https://github.com/turian/verifyzimtohrli/issues/3) the independent
reader received the assignment, repository instructions and issue text,
including pointers to other work. Those mention alignment, resonator analysis
and path observability. We used no repository implementation, source audit,
suggested outputs, traces or differential results. We know of no contaminated
clauses. We use reference [10] only as identified by the preprint on pp. 2 and
5. We could not retrieve its text via the DOI and import no constants from it.

We mark claims **E** (explicit in v1), **D** (derived, with premises stated),
**I** (our interpretation or notation) and **U** (unspecified in v1). Section
and paragraph locators apply to all claims in each clause. We use subscripts
for mathematical indices without prescribing a storage order.

## Inputs and processing order

**P1 · Signals (§3 opening, p. 2 and §3.3 last paragraph, p. 3).** **E** We
compare a reference channel with a degraded channel, resampling inputs to
48 kHz for processing. **I** We denote one input by $x[0:N)$ at $f_s$ Hz and
the resampled waveform by $u[0:M)$. At sample zero we set our time coordinate
to zero. **D** Consecutive output samples are $1/48000$ s apart. **U** The
clock origin relative to the recording, input and internal amplitude units,
full-scale or sound-pressure calibration, clipping, DC treatment, supported
rates, interpolation, delay correction, padding and the length rule for $M$
are open. We have no duration-matching or synchronization rule.

**P2 · Domain (§§3–3.3, pp. 2–3).** **E** Auditory processing precedes
perceptual representation, which precedes comparison. **I** We apply a common
front end independently to both inputs. **U** State ownership between calls,
precision and rounding, empty or nonfinite inputs, silence, invalid metadata
and error handling are open. A nominal full-band description supplies no
passband endpoints.

## Auditory processing

**A1 · Frequency analysis (§3.1 ¶¶1–2, p. 2).** **E** One of two parallel
paths uses 128 complex gammatone filters of order three. The centers advance
in equal steps on an ERB scale attributed to Glasberg and Moore (1990).
**I** With $G$ the ERB-rate coordinate and $f_k$ in Hz, we write
$G(f_k)=a+k h$ for $0\le k<128$ in increasing frequency order. **U** We lack
the numerical scale conversion in v1, endpoints, inclusion convention and
grid offset. The attribution alone cannot determine $a,h$.

**A2 · Bandwidth (§3.1 ¶2, p. 2).** **E** Neighboring filters influence the
adaptive bandwidth $B_k$ in Hz. The printed empirical relation is
$C_k\approx 0.9996^{(0.7323 B_k)}$ with the numerical value of $B_k$ in Hz.
**D** For the displayed expression taken literally, positive bandwidth gives
a dimensionless number in $(0,1)$ that decreases with bandwidth. **U** The
neighbor rule, edge treatment, dependence on time or level, coefficient
precision and permitted approximation error are open. The relation gives no
state update or stability result for the system.

**A3 · Output and state (§3.1 ¶2 and §3.2 ¶1, p. 2).** **I** At waveform
rate we can represent the complex responses as $z_{k,n}$ of shape
$128\times M$ before any tail, then form a nonnegative energy array $E$.
**U** Continuous versus discrete design, pole mapping, gain, phase, state
initialization, delay, tail length, and the reduction from complex values to
energy are open. We cannot infer a recurrence from the order alone.

**A4 · Second path (§3.1 ¶3 and §3.2 opening, p. 2).** **E** A linear
time-domain filter with 32 bins feeds a nonlinear resonator associated with
redistribution of spectral energy. The authors hypothesize a transient and
damping effect. **I** We write $v=L_{32}(u)$ and $r=R(v)$ without assuming
that $r$ has 32 components. **U** Bin meaning, filter taps, states, equations,
coefficients, integration, boundary conditions, and where or how $r$ affects
$E$ or later features remain open. Section 3.2 names gammatone energies but
gives no rule for joining the two paths.

## Perceptual representation

**R1 · Frames (§3.2 ¶1, p. 2).** **E** We subsample gammatone energies
toward 85 frames/s before frequency spreading. **D** An exact uniform target
has period $1/85$ s or $9600/17$ samples. No integer hop meets that rate
exactly. **I** We write $F_{k,t}=Q_t(E_{k,\cdot})$ for $0\le t<T$.
**U** A target rate fixes neither $T$ nor the first timestamp. Sampling
phase, rounding, interpolation, integration window, anti-aliasing, incomplete
frames and flushing are open.

**R2 · Spreading (§3.2 ¶1, p. 2).** **E** A sigmoid operation spreads energy
among adjacent frequency bins. **I** We denote the result for one column by
$H_{\cdot,t}=S(F_{\cdot,t})$. **U** The sigmoid family, argument, slope,
offset, width, direction, normalization, update order and treatment of edge
bins are open.

**R3 · Loudness (§3.2 ¶2, pp. 2–3).** **E** LoudnessDb produces a column
per frame. We add a small noise bias before taking a logarithm and scale
the transform with frequency-dependent multipliers. **I** One direct reading
is $X_{k,t}=w_k\log_b((H_{k,t}+\epsilon_k)/q)$, with a positive floor and a
reference $q$ in energy units. If we preserve all bins we obtain a real
$128\times T$ matrix. **D** Under this formula a zero energy gives
$w_k\log_b(\epsilon_k/q)$, finite for finite weights, positive finite
$\epsilon_k,q$ and valid base $b$. Bias addition need not erase a subfloor
difference. **U** We lack the floor values and their dependence on frequency,
the log convention, reference, scale, offsets, weight table, exact output
dimension, units and any additional clipping. The function name cannot fix
the calibration.

## Comparison and output

**C1 · Levels (§3.3 ¶¶1–2, p. 3).** **E** We measure both spectrogram maxima
and partially normalize levels to bring the peaks 82% closer before alignment.
**I** For nonempty matrices $X,Y$ with maxima $a,b$, a linear gap reading in
the measured coordinates gives $|a'-b'|=0.18|a-b|$. **U** The coordinates for
closeness, direction and division of the adjustment, amplitude versus
spectrogram operation, recomputation and treatment of zero, negative or
equal peaks are open.

**C2 · Time alignment (§3.3 ¶3, p. 3).** **E** A modified dynamic time
warping search raises cost deltas to an exponent $p<1$. The authors intend to
favor little warping. **I** We can represent an alignment by a sequence of
frame pairs $P=((i_l,j_l))_{l=1}^K$ for lengths $T_X,T_Y$. With nonnegative
local costs and $0<p<1$, one possible objective is
$\min_P\sum_{(i,j)\in P} \delta_{ij}^{p}$. **U** Neither this objective nor
the positive lower bound is stated. The paper leaves open the operands of
the power, local discrepancy, exponent, penalties, accumulation, allowed
moves, band, endpoint and initialization rules, path normalization, ties,
unreachable cells and treatment of repeated frames. **D** Equal deltas incur
equal powered costs regardless of position. This operation alone gives no
guarantee of a diagonal path or a unique optimum.

**C3 · Similarity (§3.3 ¶4, p. 3).** **E** Following alignment, nonlinear
modifications inside NSIM compare spectrogram patches for a final similarity.
**I** We denote one scalar by $s=\mathcal N(X',Y',P)$ and read larger
similarity as closer agreement, consistent with the positive rank objective.
**U** Patch extraction, windows, boundaries, moments, constants, nonlinear
maps, pooling, degenerate variances, score range, symmetry, identity value,
and a distance or MOS conversion are open. Section 2 (p. 2) describes
ViSQOL. It supplies no required patch search or learned mapping for §3.3.

**C4 · Channels (§3.3 last paragraph, p. 3).** **E** Command-line tools can
combine per-channel distances by L2. **D** For real distances $d_c$ this is
$D=\sqrt{\sum_c d_c^2}$, giving $|d_1|$ for one channel. **I** We read
smaller distance as closer. **U** We lack the mapping from $s$ to $d_c$,
channel matching, unequal channel policy, default mode and any subsequent
reporting transform. This capability gives no multichannel auditory model.

## What the experiments establish

**E1 · Parameter selection (§3.3 ¶5, p. 3).** **E** The authors describe
alternating stochastic perturbations using a beta distribution with parameters
$(1/5,1)$ and downhill simplex, optimizing Spearman agreement with subjective
scores represented distributionally. They report ten corpora and roughly
200000 CPU hours. **D** The paragraph names six datasets and mentions two
internal ones, leaving the enumeration incomplete if counted individually.
**U** We lack a complete corpus manifest, score distributions, tuning
procedure, seeds and fitted parameters sufficient to reproduce selection.

**E2 · Evaluation (§4, pp. 3–4, Tables 1–2 and §5).** **E** The authors
report Pearson, Spearman and Kendall correlations against listener scores for
NISQA TEST FOR and P501 (240 pairs each), EARS-EMO-OpenACE (216), and
SQAM-POP-MUSIC (30). For music they describe a MUSHRA test with 15 listeners
and ten-second excerpts. Table 2 times Python bindings on an Intel i9-9900k
for ten seconds of audio. Section 5 places full differentiability in future
work. **D** Table 1 gives Spearman 0.94 for the music subset, but 0.70 on P501
against 0.79 for ViSQOL speech. A universal ranking does not follow. Even
perfect rank agreement could survive a strictly increasing remapping of all
scores. **U** Per-pair outputs, complete evaluation and timing configurations,
tie conventions and an executable oracle are absent. We have neither
replicated the listener study nor measured runtime, gradients or training
utility.

## Reader attestation

Signed by the independent Codex publication reader (`/root/paper`), 2026-12-15
UTC, for this specification and its [paired predictions](predictions.md).
We freeze both files by [SHA-256](SHA256SUMS). From their directory we can run
`shasum -a 256 -c SHA256SUMS`. The signature is a role attestation. The digest
checks file identity. We leave the independent walkthrough, any later
amendments and all source reconciliation in separate records referring to this
freeze.
