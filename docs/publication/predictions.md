# Which observations would discriminate the readings?

We freeze these predictions alongside the [clause index](specification.md).
We use only the [v1 preprint](https://arxiv.org/pdf/2509.26133v1) and
arithmetic. Every alternative below is **I** (interpreted), every consequence
**D** (derived conditional on that alternative). Each pair addresses a **U**
(unspecified) choice in the indicated clause. We choose illustrative constants
to separate readings. We have no measurements or preferred implementation.

We number samples, bins and frames from zero. Unless stated otherwise we
hold all other stages fixed, use exact real arithmetic and list values in
time or increasing frequency order. We inject small arrays directly at the
named boundary. Such probes need not correspond to reachable waveforms.
For a future comparison we would retain the first different operand, index,
units, configuration and input, or mark that operand unobserved. Agreement
on a final scalar cannot settle an unobserved intermediate choice.

## Inputs and state

| Clause and probe | Reading A and prediction | Reading B and prediction |
| --- | --- | --- |
| P1.1 · One signed 16-bit PCM sample 16384 | Dividing by 32768 gives 0.5 at the front end. | Dividing by 32767 gives $16384/32767$. A pressure calibration would require a further reference. |
| P1.2 · One sample at 32 kHz, output at 48 kHz | We floor the scaled duration and get one sample. | We take the ceiling and get two. |
| P1.3 · Input $[0,1]$ at 24 kHz with aligned origins | A hold gives 0 at output index 1. | Linear interpolation gives 0.5 there. |
| P1.4 · Impulse at index 0, causal resampler with one output sample of delay | We retain the delay and see the impulse peak at index 1. | We compensate and see it at 0. With an unknown kernel we cannot predict the peak magnitude. |
| P1.5 · Lengths 1 and 2 at 48 kHz, second waveform $[0,1]$ | Cropping both to the shorter duration loses the impulse. | Independent processing retains it on the longer side. |
| P2.1 · Empty channel paired with one zero | A domain check returns an error before filtering. | Padding to one sample feeds two zeros to the respective front ends. |
| P2.2 · A single NaN | Rejection yields no waveform. | Sanitizing invalid samples yields one zero. Neither behavior is specified. |
| P2.3 · A unit sample followed by $2^{-25}$ added in the same accumulator | Rounding their sum to nearest binary32 gives 1. | Binary64 gives $1+2^{-25}$. We need the arithmetic policy even when the real formula agrees. |

## Auditory processing

| Clause and probe | Reading A and prediction | Reading B and prediction |
| --- | --- | --- |
| A1.1 · Scale interval $[a,a+128h]$, $h>0$, 128 centers | Including both ends gives first center $a$ and step $128h/127$ in scale units. | Centering 128 cells gives first center $a+h/2$ and step $h$. Neither yields Hz without the inverse scale and interval. |
| A2.1 · Local centers 100, 200, 400 Hz | For the middle filter we average adjacent gaps and get 150 Hz. | We take the lower gap and get 100 Hz. The printed expression gives about 0.957005 and 0.971127 respectively. |
| A2.2 · First two centers 100, 200 Hz | Extrapolating one missing gap equal to the first gives mean width 100 Hz. | Ending the first band at its center on the low side and at the midpoint on the high side gives 50 Hz. |
| A2.3 · Fixed grid, two frames of different levels | A neighbor-only design computes one set of widths at setup. | A level-dependent design also updates widths during processing. We would compare the widths, since no adaptation law gives a numeric change. |
| A3.1 · Unit impulse into one resting channel | Sampling a third-order envelope proportional to $t^2 e^{-bt}$ at $t=0$ gives zero initial response. | Cascading three first-order complex sections with nonzero direct gain $g$ each gives $g^3$ initially. Later phase and gain require the discretization. |
| A3.2 · A complex response $3+4i$ | Squared modulus gives energy 25. | Squaring the real output gives 9. A quadrature convention matters. |
| A3.3 · Split $[1,0]$ immediately after 1 for a filter with impulse response $h[1]\ne0$ | Resetting to rest before the second block yields 0 on its first sample. | Carrying state yields $h[1]$. |
| A3.4 · End after one impulse | A length-preserving front end emits one response sample. | Appending a zero to observe decay emits a second sample. No decay cutoff follows from the paper. |
| A4.1 · One impulse at the linear filter input | A 32-tap scalar FIR emits one scalar per step with up to 32 samples of response. | A bank of 32 temporal filters emits a vector of length 32 per step. |
| A4.2 · One resonator at displacement 1 and velocity 0, no drive | Adding a cubic stiffness term with coefficient $k>0$ contributes restoring force $-k$. | A nonlinear damping term $-k v^3$ contributes 0. Neither a force law nor a numerical integrator is given. |
| A4.3 · One bin, real filter response 1 and projected resonator response $-1$ | Combining before energy gives $(1-1)^2=0$. | Adding the two path energies gives $1+1=2$. We need a projection and phase convention to use either on audio. |

As a check on A2.1 we use the exponent printed on p. 2. For $B=0$ its
expression equals 1 and for $B=100$ it lies strictly below 1. Reading the
raised text as a multiplier would fail both checks. We do not count that
transcription error as an alternative interpretation.

## Perceptual representation

| Clause and probe | Reading A and prediction | Reading B and prediction |
| --- | --- | --- |
| R1.1 · A frame clock starting at zero, third frame | Rounding twice the ideal period to the nearest sample gives index 1129. | Repeating a rounded 565-sample hop gives 1130. An impulse only at 1129 distinguishes point reads. |
| R1.2 · One nonzero energy at index 0 in 565 samples | A point read at the left edge sees it. | A center read near index 282 misses it. |
| R1.3 · First block of 565 samples with unit energy only at index 1 | A left-edge point read gives 0. | The block mean gives $1/565$. |
| R1.4 · One sample at the end of an otherwise empty recording | Requiring a full first block gives no frames. | Padding the first block gives one frame. The downstream empty-matrix policy is open. |
| R2.1 · Source energy 1 beside a zero, logistic $\sigma(x)=1/(1+e^{-x})$ | A transfer fraction $\sigma(E-1)$ moves $1/2$. | A fraction $\sigma(E)$ moves $1/(1+e^{-1})$. Both use a sigmoid. |
| R2.2 · Energy 1 in the lowest bin, weights $1/4,1/2,1/4$ for lower, self, higher at this level | Discarding the missing neighbor leaves total $3/4$. | Renormalizing the surviving weights preserves 1. |
| R2.3 · Three bins $[1,0,0]$, transfer half to the next higher bin at each active step | Simultaneous updates yield $[1/2,1/2,0]$. | Updating in increasing order in place gives $[1/2,1/4,1/4]$. |
| R3.1 · Silent bin, unit reference, $10\log_{10}$ scale | A floor of $10^{-6}$ gives $-60$. | A floor of $10^{-8}$ gives $-80$. Neither value is an absolute sound level without calibration. |
| R3.2 · Biased energy 10, unit reference and equal multipliers of 1 | The natural logarithm gives $\ln 10$. | The base-ten logarithm gives 1. Compensating the weights can hide this difference. |
| R3.3 · Two equal biased energies with log value 1 | Weights $(1,2)$ give column $(1,2)$. | Weights $(2,1)$ give $(2,1)$. The paper provides neither table. |
| R3.4 · Energies 0 and $\epsilon/2$ at a common floor $\epsilon>0$ | Pure addition then log gives a log difference of $\log(3/2)$ before weighting. | An additional gate zeroing energies below the floor gives zero difference. Such a gate would require an extra rule. |

## Level adjustment, alignment and similarity

| Clause and probe | Reading A and prediction | Reading B and prediction |
| --- | --- | --- |
| C1.1 · Maxima 10 and 0 in measured units | Holding the reference fixed and closing 82% of the gap gives $(10,8.2)$. | Moving both equally gives $(5.9,4.1)$. Both leave a gap of 1.8. |
| C1.2 · Reference peak 10, degraded column $(5,1)$ | Raising the degraded column by 4.1 gives $(9.1,5.1)$. | Multiplying by $9.1/5$ gives $(9.1,1.82)$. The adjusted maxima agree. |
| C1.3 · Positive linear peaks 100 and 1, higher fixed | Closing a linear gap leaves the lower peak at 82.18. | Closing a log gap leaves it at $100^{0.82}$. |
| C1.4 · Two silent signals whose spectrogram maxima both equal zero | A zero-gap guard leaves them unchanged. | An unguarded ratio requires $0/0$. A numeric output then needs another rule. |
| C2.1 · Two-bin difference $(1,1)$ and $p=1/2$ | Summing square roots of absolute bin deltas gives 2. | Taking the square root of their sum gives $\sqrt{2}$. |
| C2.2 · Scalar cost 16 | Exponent $1/2$ gives 4. | Exponent $1/4$ gives 2. Both satisfy the stated upper bound. For zero cost, a negative exponent would need a domain rule. |
| C2.3 · One reference frame against two degraded frames with costs $[1,0]$ | With closed endpoints and unit steps the path visits both, costing 1 for positive $p$. | With a free start in the degraded signal the second frame alone costs 0. |
| C2.4 · Lengths 1 and 2, closed endpoints | A zero-width diagonal band leaves no path. | A band allowing one off-diagonal step admits both cells. A fallback for no path is unspecified. |
| C2.5 · A $2\times2$ zero cost matrix, closed endpoints and unit horizontal, vertical or diagonal moves | Preferring a diagonal predecessor at the end gives two pairs. | Preferring the predecessor above gives three. Both sums are zero. |
| C2.6 · Alignment pairs $(0,0),(0,1)$ with degraded values 0 and 2 | Expanding the reference duplicates its one frame against $[0,2]$. | Collapsing duplicates by a mean compares once against 1. |
| C3.1 · Two aligned scalar frames $[0,2]$ | A length-two patch has mean 1. | Two length-one patches have means 0 and 2. At boundaries, padding or dropping will change the count. |
| C3.2 · Patch $[0,2]$ | Dividing squared deviations by sample count gives variance 1. | Dividing by count minus one gives 2. A singleton then needs special handling. |
| C3.3 · Two constant patches with a zero-over-zero structure term | Adding the same positive stabilizer to numerator and denominator yields 1. | Omitting degenerate patches leaves no terms to pool if all patches are constant. |
| C3.4 · A normalized internal NSIM term $1/4$ | Squaring the term gives $1/16$. | Taking its square root gives $1/2$. The preprint gives no nonlinear function. |
| C3.5 · Patch scores 0 and 1 | Arithmetic pooling gives $1/2$. | Weighting the lower score three times as much gives $1/4$. |
| C4.1 · Hypothetical similarity $s=3/4$ on a unit scale | Distance $1-s$ gives $1/4$. | Distance $\sqrt{1-s}$ gives $1/2$. Both decrease as similarity rises. |
| C4.2 · Mono reference and two degraded channels | Requiring matching channel counts yields an error. | Duplicating the reference yields two channel comparisons. We cannot infer their scores. |

We use three further checks to separate quantities that can look alike.

* **C2.7 · Path choice.** We allow unit horizontal, vertical and diagonal
  moves from the first to the last cell. For the cost matrix
  $\begin{pmatrix}0&4&100\\100&4&0\end{pmatrix}$ and $p=1/2$, both
  three-cell routes with one diagonal cost 2 under a sum of powered cells.
  Adding a positive penalty per off-diagonal **cell** favors the route
  through $(1,1)$ over the one through $(0,1)$. The count of horizontal
  moves alone cannot distinguish these two paths. We would record both the
  winning pairs and accumulated costs.
* **C4.3 · L2 control.** For channel distances 3 and 4 the stated norm gives
  5. Root mean square gives $5/\sqrt{2}$ and fails this control. Single-channel
  input 3 gives 3 under both rules.
* **E1–E2 · Evaluation.** Paired scores $[1,2,3]$ and $[1,4,9]$ have identical
  ranks and unequal gaps. Spearman and Kendall give 1, while Pearson is below
  1. With ties, for $[1,1,2]$ against $[1,2,3]$, inserting average ranks into
  Eq. 2 gives $7/8$, while Pearson on the same ranks gives $\sqrt{3}/2$.
  The listener correlations cannot choose a scoring equation, resolve tie
  handling or reconstruct a training run.

Signed by the independent Codex publication reader (`/root/paper`), 2026-12-15
UTC. The [freeze manifest](SHA256SUMS) binds these predictions and the
[specification](specification.md). We reserve subsequent observations for
separate records.
