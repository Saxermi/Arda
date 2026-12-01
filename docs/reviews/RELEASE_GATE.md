# Arda 1.0 release gate

**Cycle 002 recommendation · NO-GO at `2dedb67`.** Four findings block the merge. Release qualification needs evidence from the exact archive and revision proposed, including closure of the corrective cases and comparison against the approved stable inventory. Record owner-approved scope changes and their impact in the decision register and acceptance records. [Cycle 002 summary](cycles/002/SUMMARY.md) · [Roadmap](../../ROADMAP.md#arda-10--stable-scientific-computing-language) · [Draft stable API inventory](STABLE_API_0.29.md) · [Owner decisions](DECISION_REGISTER.md)

The fixes for the four reported blockers have been implemented on the
Cycle 002 fix branch. Their local checks await independent re-review.
The owner approved the inverse FFT and source literal policies under
DEC-010 and DEC-011. The LSQR follow-up met the board workload's
performance target locally and awaits independent verification. Native
ARM64 qualification is deferred and nonblocking under DEC-012. Clean
Ubuntu 24.04 LTS x86-64 container installation passed locally and awaits
independent verification. Final inventory approval and external evidence
remain open.
[Cycle 002 implementation handoff](cycles/002/IMPLEMENTATION_HANDOFF.md)

| Gate | Measurable acceptance and evidence | Current status and limits |
| --- | --- | --- |
| Stable language and expressiveness | Publish grammar, aliases, compatibility, scopes, comparison, evaluation and exception rules. Execute focused conformance cases on CLI and C/Python. Baseline and candidate pass agreed tests on supported locales and retain valid Int64/Float64 values. | Locale, grammar and round-trip Float64 text passed targeted checks. Nearest-even literal decoding and locked-package editor provenance await independent re-review. LANG-0001–4, DX-0002 |
| Numerical correctness and stability | Independent analytic/binary references for stable dense/sparse/structured algorithms, conditioning, residual and backward error, convergence, exceptional values, statistics, IFFT range and AD. Pass every blocking corrective fixture with published tolerance and credible refusal outside supported conditions. | Original cancellation, eigen scale, dispersion and range-extension probes passed. The startup and verification fixes, the owner-approved inverse FFT overflow policy and the bounded packed least-squares checks await independent re-review. NUM-0001–5, QA-0001/2, HPC-0006 |
| Runtime reliability and ownership | Pass regression and sanitizer/GC matrix, normal and stress pressure, recoverable native failures with statuses and ownership checks, module recovery policy, sustained repeated workloads and correct cleanup. | Managed cap, LU cleanup, approved module recovery and scoped C allocation checks passed. The corrected allocation order passed the local independent-allocator probe at the cap and awaits board re-review. Sustained runs remain open. SAFE-0001–5, EXT-09 |
| Stable scientific completeness and integration | Publish a release API inventory with supported representation and algorithm combinations. Show budget-bounded typed and sparse/operator workflows, AD checkpoint/replay and required file types. Execute all intended end-to-end tasks using public APIs. | Selected typed and mapped operator paths and packed distributed ingress passed. Final API declarations, cross-feature contracts and candidate approval remain open. COH-0001/2, HPC-0003 |
| Trustworthy MathDoc and verified reports | Document static query levels, native/user operation support, assumptions, costs/plans and bounded trace behavior. Revalidate no execution during static inspection, correct metric-valued local and distributed receipts, zero RHS and bad spectral refusal. | Ordinary native receipts and zero-RHS handling passed. The candidate adds bounded cancellation checks to local and distributed receipts. The original false cases now fail locally and await independent re-review. QA-0001/2, COH-0002, NUM-0003, DX-0002 |
| Resource contract and Beyond-RAM | Document separate VM, tensor, mapped and process limits. Pass exact workload results with applicable peak resources, deliberate pressure recovery, true 20 GB/80 GB/100 GB fixtures and applicable reproducible thresholds. | Managed/live cap and bounded file CSR controls passed. Tensor-cap allocation ordering awaits board re-review. Physical full-size resource qualification remains open. SAFE-0001/4/5, HPC-0002, EXT-01–03 |
| Performance and evidence across backends | Match accuracy and workload selection across portable and qualified optimized CPU modes. Capture real actual-or-unknown worker count, frequency, resource use, topology and variance. Investigate any unexplained stable median regression above the roadmap 10% target. Apply documented AMDE overhead targets with A/A noise control. | Opaque CBLAS and interruptible IR policy passed. The bounded packed LSQR follow-up met the 10% target at matched tolerance for the board workload on one cloud host. Independent re-review and physical measurements remain open. HPC-0001/4/6/7, EXT-01/07 |
| Optional MPI and distributed SPD | Qualify only named single-host configurations. Check supported ingress and the reported metric and threshold for zero and nonzero RHS. | The original candidate failed an asymmetric halo and a verification witness. The follow-up passes the 27-case single-host suite and both reproducers locally, pending re-review. Physical multi-node qualification is deferred and nonblocking under DEC-009. HPC-0003/5, COH-0002, QA-0002, EXT-04 |
| Installation, ABI and portability | Build and test candidate from verified clean archive in each advertised platform configuration. Rebuild with controlled inputs. Relocate full installed prefix, use CLI without repo and compile/link/run a published C consumer. Publish ABI, file-format and SemVer policy. | The relocated Debian x86-64 prefix passed independent checks. The fresh Ubuntu 24.04 LTS x86-64 container passed CLI, C, Python and notebook checks and reproduced all three portable artifacts. Ubuntu evidence, the quickstart and the build recipe await re-review. Final ABI qualification remains open. Native ARM64 is deferred under DEC-012. DX-0001/5, SAFE-0003, EXT-05 [Ubuntu evidence](evidence/results/dx-followup-002.md) |
| Scientific reproducibility and usability | Archive two replay runs with input provenance, exact artifact/build IDs, backend and numerical thresholds. Compare equivalent outputs across qualifying platforms. Independent scientists finish scoped tutorials and pilots from public artifact, including CPU ML. | Project working directory and replay identity passed local controls. Bounded replay passed across separate Debian and Ubuntu builds on one host and rejected the reproduced wrong result. The owner scheduled independent cross-machine replay for physical laptop acceptance after merge. Replay and pilot evidence remain open for 1.0. DX-0003/4, QA-0002, EXT-05/06 [Replay evidence](evidence/results/dx-followup-002.md#dx-0004-results) · [Physical replay procedure](EXTERNAL_VALIDATION.md#cross-machine-replay-in-the-physical-acceptance-campaign) |
| Experimental and research tiers | Label optional device, LLVM, beyond agreed model scope and research methods in the inventory. Publish configurations, limitations and any explicitly qualified reference case. | Retain the approved roadmap tiers. Final API inventory and platform claims await owner review. EXT-08 |
| Independent release decision | Close or record approved and justified dispositions for every gate blocker. Fresh independent reviewer assesses corrective evidence, compatibility, omissions and external results. Record advisory release call with owner decision. | The board held the reviewed branch at `2dedb67`. The four corrective changes on the fix branch now await independent verification. The physical acceptance campaign follows clearance and merge. EXT-10 |

## Single-host MPI evidence

On implementation revision `69c3dce`, Debian 13 x86-64 with Open MPI 5.0.7 passed
all 23 tests in `make MPI=1 test-mpi`, with jobs using 1, 2, and 4 ranks on
one host. Coverage includes collectives, messages and request lifetime, CSR and halo
exchange, distributed PCG against SciPy, zero RHS and breakdown, collective budgets,
checkpoint/restart, and weighted CPU training. The manufactured 24 × 24 SPD case
passed three runs each at 1 and 2 ranks in one shared-memory group, including
checkpoint/restart. The maximum relative PCG residuals were `9.588412e-12` and
`9.588417e-12` at `rtol=1e-11`. Maximum relative solution errors were both
`4.939471e-11` to the shown precision. This is implementation evidence at the
named revision. The candidate must repeat applicable qualification checks.

On `6651b96` the single-host suite passed all 25 MPI checks, including new
two-rank numerical receipt cases and four-rank typed CSR ingress. The
manufactured 24 × 24 SPD case repeated three times each at 1 and 2 ranks.
The largest relative residuals were `9.588412e-12` and `9.588417e-12` at
`rtol=1e-11`, with maximum relative solution error below `4.94e-11`
at either rank count. These measurements used one shared-memory group.
[Implementation matrix](IMPLEMENTATION_STATUS.md#current-implementation-matrix)

The Cycle 002 candidate passed the 25-case suite independently. The targeted asymmetric halo fixture times out on both the baseline and candidate. The targeted distributed cancellation fixture can publish a false native verification receipt. These are single-host failures within the configuration under review. [Cycle 002 MPI suite](evidence/cycle-002/mpi.log) · [Halo reproduction](cycles/002/HPC.md) · [Distributed receipt reproduction](cycles/002/COHERENCE.md)

Physical multi-node qualification remains deferred and nonblocking under DEC-009. [External procedures](EXTERNAL_VALIDATION.md) · [Decision register](DECISION_REGISTER.md)
