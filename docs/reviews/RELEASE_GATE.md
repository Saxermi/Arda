# Arda 1.0 release gate

## Current disposition for a scoped 1.0 release

The maintainer approved the stable API and compatibility scope and the
public name **Arda 1.0.0** under DEC-014. The release inventory limits
compatibility to its documented entry points and supported combinations.
[Stable API inventory](STABLE_API_0.29.md) ·
[Decision DEC-014](DECISION_REGISTER.md#arda-10-api-and-release-name)

The maintainer elected to defer full-size storage qualification and the
remaining independent review and usability campaign until after 1.0.
This is a release-specific exception to the independent review requirement
in the charter. The historical review verdicts remain in the record.
The release may describe the tested configurations and measured workload
sizes. Claims about deferred configurations and sizes require further
evidence. [Decision DEC-013](DECISION_REGISTER.md#scoped-10-release)
and [validation results](evidence/results/release-validation.md).

The 20 GiB synthetic statistics and reduction cases passed under a 128 MiB
address-space limit with swap disabled. The 2 GiB ACE case passed its
independent numerical reference. The schema-2 replay passed between two
machines on relocated portable installations. The local MPI suite passed
all 28 cases, including the SciPy comparison. Portable and sanitized
10-minute runtime tests passed for the checkpoint workflow. The required
independent review remains deferred under the maintainer exception.

The candidate declares version 1.0.0. Before publication, pin the exact
release commit, build the intended public artifacts from a clean archive,
and record archive and artifact checksums. Exercise the advertised installation and ABI from the
release artifact, and repeat the relevant checks for changes since the
tested revision. Record the final maintainer decision. These release
artifact checks remain open.

### Historical implementation status

**Current main and review branch (2 December 2026).** PR #18 merged at
`61e88079edff6e796d3c3778e2fe257e544ca224`. It includes the ARCH-0001,
ARCH-0002 and ARCH-0004 corrections and the ARCH-0006 retained-backward fix
at `a290ba1`. Earlier independent results cover the direct CSR VJP, solver
and sparse cleanup cases. The retained-backward correction has implementation
evidence. Independent qualification of that correction remains open.

The maintainer chose 1B, 2A, 3B and 4A. On the local review branch the
explicit-matrix bound replay regression passed across portable and OpenMP
builds and from reference CBLAS/LAPACK to portable on one Debian x86-64 host.
The planner composition fixture matched its reviewed transcript. Named GEMM
and worker probes passed in those three configurations. All 36 ELF entries
matched the reviewed inventory. Relocated CLI, static/shared C and Python
consumers passed, including a shared consumer compiled with the Cycle 002
header (`bb42a11`). A static internal C probe injected an unknown operator
kind and received `unavailable` before operand access. The portable unittest
suite ran 447 tests with four skips (two affinity checks, optional OpenCL and
LLVM). The focused OpenMP and reference CBLAS/LAPACK suites each ran 25
tests with two affinity skips. The focused ASan/UBSan suite passed all 19
tests with leak detection disabled because the sandbox prevents leak tracing.
Generated-source checks passed. These branch checks await independent review.

**Release qualification remains open.** The physical laptop campaign,
cross-machine bound replay, full-size Beyond-RAM cases, sustained
matched-accuracy timings, independent usability pilots and final release
archive and independent qualification are outstanding.

### Historical gate decisions

**Cycle 003 independent re-review · HOLD for merge and NO-GO for 1.0 at `8ea98abaf06c1b7cbad92488668bb328ddce45b6`.** ARCH-0001 and ARCH-0004 passed. The direct ARCH-0002 CSR VJP passed. Correct and independently verify the new retained-backward recovery regression, ARCH-0006, before merge. Repeat the scoped timing comparison in the physical laptop campaign. [Independent verdicts](cycles/003/INDEPENDENT_REREVIEW.md) · [Corrective handoff](cycles/003/RETURN_TO_IMPLEMENTATION.md) · [Physical timing follow-up](EXTERNAL_VALIDATION.md#cycle-003-matched-accuracy-timing-on-the-laptop)

**Cycle 003 post-merge review · NO-GO at `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`.** Independently verify corrections for solver convergence (ARCH-0001), fixed-CSR autodiff (ARCH-0002) and sparse-budget recovery (ARCH-0004) before the physical campaign. Replay and planner scope and final API/ABI approval remain owner decisions. [Review and evidence](cycles/003/SUMMARY.md) · [Implementation handoff](cycles/003/IMPLEMENTATION_HANDOFF.md)

**Cycle 002 independent re-review · merge-ready at `bb42a11`.** All four previous merge blockers passed. **1.0 release qualification remains open.** Record the exact release archive and revision, final API and ABI approval, and post-merge physical evidence before release. [Independent re-review](cycles/002/INDEPENDENT_REREVIEW.md) · [Roadmap](../../ROADMAP.md#arda-10--stable-scientific-computing-language) · [Draft stable API inventory](STABLE_API_0.29.md) · [Owner decisions](DECISION_REGISTER.md)

| Gate | Measurable acceptance and evidence | Current status and limits |
| --- | --- | --- |
| Stable language and expressiveness | Publish grammar, aliases, compatibility, scopes, comparison, evaluation and exception rules. Execute focused conformance cases on CLI and C/Python. Baseline and candidate pass agreed tests on supported locales and retain valid Int64/Float64 values. | Locale, grammar, Float64 text, nearest-even literal decoding with restored host state, and locked-package editor provenance passed scoped independent checks. The maintainer approved the inventory under DEC-014. LANG-0001–4, DX-0002 |
| Numerical correctness and stability | Independent analytic/binary references for stable dense/sparse/structured algorithms, conditioning, residual and backward error, convergence, exceptional values, statistics, IFFT range and AD. Pass every blocking corrective fixture with published tolerance and credible refusal outside supported conditions. | Independent scalar startup, 72 permutation checks, six inconclusive controls, spectral and native receipt probes, and approved inverse FFT overflow controls passed. Physical workload qualification remains open. NUM-0001–5, QA-0001/2 |
| Runtime reliability and ownership | Pass regression and sanitizer/GC matrix, normal and stress pressure, recoverable native failures with statuses and ownership checks, module recovery policy, sustained repeated workloads and correct cleanup. | The independent allocator observed both original paths within cap with matching reported peaks under normal and stress GC. Portable static/shared and sanitized static fault injection passed. The sanitized shared fault harness aborts on startup on both revisions. Sustained runs remain open. SAFE-0001–5, EXT-09 |
| Stable scientific completeness and integration | Publish a release API inventory with supported representation and algorithm combinations. Show budget-bounded typed and sparse/operator workflows, AD checkpoint/replay and required file types. Execute all intended end-to-end tasks using public APIs. | Selected typed and mapped operator paths and packed distributed ingress passed. DEC-014 approves the documented API combinations. COH-0001/2, HPC-0003 |
| Trustworthy MathDoc and verified reports | Document static query levels, native/user operation support, assumptions, costs/plans and bounded trace behavior. Revalidate no execution during static inspection, correct metric-valued local and distributed receipts, zero RHS and bad spectral refusal. | Independent local and single-host MPI bad receipts were rejected and valid controls published with provenance. Replay rejected the wrong cancellation candidate. Exact release qualification remains open. QA-0001/2, COH-0002, DX-0002/4 |
| Resource contract and Beyond-RAM | Document separate VM, tensor, mapped and process limits. Pass exact workload results with applicable peak resources, deliberate pressure recovery, true 20 GB/80 GB/100 GB fixtures and applicable reproducible thresholds. | Independent tensor cap, managed/live cap and bounded file CSR checks passed. Physical resource and full-size qualification remain open. SAFE-0001/4/5, HPC-0002, EXT-01–03 |
| Performance and evidence across backends | Match accuracy and workload selection across portable and qualified optimized CPU modes. Capture real actual-or-unknown worker count, frequency, resource use, topology and variance. Investigate any unexplained stable median regression above the roadmap 10% target. Apply documented AMDE overhead targets with A/A noise control. | The scoped LSQR fixture meets the 10% target at matched tolerance. Historical baseline 11.73 ms and candidate 10.91 ms for eight solves. Native and opaque worker reporting checks passed. Sustained physical and dedicated-hardware qualification remain open. HPC-0001/4/6/7, EXT-01/07 |
| Optional MPI and distributed SPD | Qualify only named single-host configurations. Check supported ingress and the reported metric and threshold for zero and nonzero RHS. | All 27 Open MPI 5.0.7 single-host tests passed. The original two-rank halo and distributed cancellation receipt acceptance cases passed independently. Physical multi-node qualification is owner-deferred and nonblocking. HPC-0003/5, COH-0002, QA-0002, EXT-04 |
| Installation, ABI and portability | Build and test candidate from verified clean archive in each advertised platform configuration. Rebuild with controlled inputs. Relocate full installed prefix, use CLI without repo and compile/link/run a published C consumer. Publish ABI, file-format and SemVer policy. | Clean Debian 13 and Ubuntu 24.04.5 x86-64 archive builds and relocated CLI, C and Python consumers passed independently. Two source paths per platform produced byte-identical artifacts. Debian notebook passed. The Ubuntu notebook was skipped for absent optional dependencies. Final ABI and exact release-artifact sign-off remain open. Native ARM64 is deferred under DEC-012. DX-0001/5, EXT-05 |
| Scientific reproducibility and usability | Archive two replay runs with input provenance, exact artifact/build IDs, backend and numerical thresholds. Compare equivalent outputs across qualifying platforms. Independent scientists finish scoped tutorials and pilots from public artifact, including CPU ML. | Independent Debian–Ubuntu transferred replay passed both directions on one host. Cross-machine replay and independent pilots remain open for 1.0. The laptop campaign follows owner merge. DX-0004, EXT-05/06 [Physical replay](EXTERNAL_VALIDATION.md#cross-machine-replay-in-the-physical-acceptance-campaign) |
| Experimental and research tiers | Label optional device, LLVM, beyond agreed model scope and research methods in the inventory. Publish configurations, limitations and any explicitly qualified reference case. | Retain the approved roadmap tiers. DEC-014 approves the inventory. Platform scope follows the tested release artifacts. EXT-08 |
| Independent release decision | Close or record approved and justified dispositions for every gate blocker. Fresh independent reviewer assesses corrective evidence, compatibility, omissions and external results. Record advisory release call with owner decision. | Independent review cleared `bb42a11` for owner merge. Run the physical acceptance campaign afterward and independently verify the final release record. EXT-10 |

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

The initial Cycle 002 candidate `2dedb67` passed the 25-case suite and still failed the asymmetric halo and cancellation checks. The follow-up candidate `bb42a11` passed those checks and all 27 single-host tests independently. [Historical review](cycles/002/SUMMARY.md) · [Independent re-review](cycles/002/INDEPENDENT_REREVIEW.md)

Physical multi-node qualification remains deferred and nonblocking under DEC-009. [External procedures](EXTERNAL_VALIDATION.md) · [Decision register](DECISION_REGISTER.md)
