# Independent review of the publication reading

We agree on the order of operations and on the central limitation of
[V02](https://github.com/turian/verifyzimtohrli/issues/3). The preprint
constrains the computation but leaves several decisions that can change even
the dimensions of intermediate arrays. We record three qualifications below.
We preserve both original readings so that a later comparison can cite the
precise claim it tests.

## Evidence and independence

We completed the [walkthrough](walkthrough.md) from the
[v1 preprint](https://arxiv.org/pdf/2509.26133v1) and its submission record
before reading the frozen [specification](specification.md) or
[predictions](predictions.md). Our prior context comprised the assignment,
project instructions and V02 criteria. We have seen no implementation,
source audit, suggested outputs from an implementation, traces or
differential results. We know of no contaminated part of the walkthrough.

We checked the following identities with SHA-256. The versioned PDF was
243,879 bytes. We verified the manifest against the supplied digest before
running `shasum -a 256 -c SHA256SUMS` in this directory. Both entries passed.
We also rechecked the walkthrough against the digest recorded before review.

| Object | SHA-256 |
| --- | --- |
| arXiv:2509.26133v1 PDF | `6c77ff65c63dd5206f4e887531d63b37829e366530332370fef3443802ebe7e5` |
| [SHA256SUMS](SHA256SUMS) | `fb9951423bf6d182b57bc03ccc8e833f139de5ade5a3780651fc8e509866ea9d` |
| [specification.md](specification.md) | `b91d9055c689fd51eefe50d4b778586c11d53a866a5d0ff443da8e689e244663` |
| [predictions.md](predictions.md) | `47888b2beeb2de53eb6ee2903bba67783a92dae313e107cdf6f5b365b45875d1` |
| [walkthrough.md](walkthrough.md) | `098c460661e3d505f630b935ef38ef92fbbc8c1f5fd80485e738e39e2f9d3dd9` |

## Where the independent readings meet

| Clauses | Check and consequence |
| --- | --- |
| P1–P2, A1–A4 | We both recover 48 kHz, the two paths and the printed coefficient. We verified the raised exponent on p. 2 and obtained 0.957005 and 0.971127 at 150 and 100 Hz for A2.1. Neither reading supplies a resonator update or a rule for joining the paths. |
| R1–R3 | We independently obtain $9600/17$ samples per nominal frame. Our index-564 probe distinguishes two clocks that both attain the exact mean rate. R1.1 distinguishes accumulated rounding from a constant hop. Both tests are useful before interpreting a difference in loudness. |
| C1–C2 | Both peak examples leave a gap of 1.8 under distinct shifts. C2.5 demonstrates a tie. Our enumeration of 63 paths in the walkthrough gives a stronger control for the stated preference in §3.3. The unique raw optimum is diagonal at 50, while the unique optimum after pointwise square roots is warped at 9. This conclusion depends on the stated moves and objective. |
| C3–C4 | The paper’s descriptions of ViSQOL and Zimtohrli serve different purposes in §§2 and 3.3. We cannot infer a final formula or a conversion to distance. Both readings yield 5 for the stipulated channel distances 3 and 4. |
| E1–E2 | We checked the P501 and music correlations against Table 1. Recomputing the tied example in the predictions gives 0.875 from Eq. 2 and about 0.866025 from Pearson correlation of average ranks. Even knowing the convention would leave the score scale unidentified. |

## Qualifications for subsequent comparisons

1. **E1, §3.3, p. 3.** We would narrow the explicit claim. The authors
   describe representing scores as distributions during optimization. They
   do not identify unambiguously whether these are listener scores, model
   scores or both. Assigning the distribution to subjective scores alone is
   an interpretation. We would leave that operand unspecified.
2. **P1.4, §3 opening, p. 2.** To predict peak indices 1 and 0 we must
   define the stated one-sample delay as the shift of a unique impulse
   peak relative to index zero and retain enough output to observe it.
   A latency measured to the first nonzero sample would be insufficient.
   For example, a response $[0,1,2]$ first becomes nonzero at 1 and peaks
   at 2. The example tests a delay convention under these added assumptions.
3. **C3.1, §3.3, p. 3.** The patch means are correct. Padding and dropping
   change the count only if a proposed window crosses the boundary. For
   $[0,2]$ with length two, a sole start at 0 gives one patch either way.
   With starts at 0 and 1, dropping the last incomplete patch gives one
   and padding it gives two. The start rule remains unspecified.

We signed this independent reading and comparison as the second Codex
publication reader (`/root/reader`) on 2026-12-15 UTC. This is a role
attestation over the objects identified above. The digests establish byte
identity. Our checks cover the paper and conditional arithmetic only. We
have not tested executable behavior or reproduced the listener study.
