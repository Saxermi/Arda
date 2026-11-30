# Arda 1.0 release gate

**Cycle 001 recommendation · NO-GO.** The current gate includes the owner-approved scope recorded after Cycle 001. Candidate evidence must come from the exact archive and revision being proposed. An independent reviewer closes verified corrective findings and compares the release record to the approved stable inventory. Owner-approved scope changes belong in the decision register and published acceptance, with the reason and impact recorded. [Roadmap](../../ROADMAP.md#arda-10--stable-scientific-computing-language) · [Draft stable API inventory](STABLE_API_0.29.md)

| Gate | Measurable acceptance and evidence | Current status and limits |
| --- | --- | --- |
| Stable language and expressiveness | Publish grammar, aliases, compatibility, scopes, comparison, evaluation and exception rules. Execute focused conformance cases on CLI and C/Python. Baseline and candidate pass agreed tests on supported locales and retain valid Int64/Float64 values. | Failed locale determinism and precedence decision pending. LANG-0001–3, DX-0002 |
| Numerical correctness and stability | Independent analytic/binary references for stable dense/sparse/structured algorithms, conditioning, residual and backward error, convergence, exceptional values, statistics, IFFT range and AD. Pass every blocking corrective fixture with published tolerance and credible refusal outside supported conditions. | Failed independent least-squares, eigen and dispersion probes. IFFT range and spectral diagnostic decisions open. NUM-0001–4, QA-0001 |
| Runtime reliability and ownership | Pass regression and sanitizer/GC matrix, normal and stress pressure, recoverable native failures with statuses and ownership checks, module recovery policy, sustained repeated workloads and correct cleanup. | Broad suite passes. Focused budget and embedding failures open. SAFE-0001–4, EXT-09 |
| Stable scientific completeness and integration | Publish a release API inventory with supported representation and algorithm combinations. Show budget-bounded typed and sparse/operator workflows, AD checkpoint/replay and required file types. Execute all intended end-to-end tasks using public APIs. | Representation gaps and private-workspace pressure are reproduced. COH-0001, SAFE-0004, HPC-0003 |
| Trustworthy MathDoc and verified reports | Document static query levels, native/user operation support, assumptions, costs/plans and bounded trace behavior. Revalidate no execution during static inspection, correct metric-valued local and distributed receipts, zero RHS and bad spectral refusal. | Existing static controls pass. Incorrect eigen certificate and native/distributed report gap remain. QA-0001, COH-0002, NUM-0003, DX-0002 |
| Resource contract and Beyond-RAM | Document separate VM, tensor, mapped and process limits. Pass exact workload results with applicable peak resources, deliberate pressure recovery, true 20 GB/80 GB/100 GB fixtures and applicable reproducible thresholds. | 160 MiB bounded validation passes. Large hardware runs and managed/live limits are open. SAFE-0001/4, HPC-0002, EXT-01–03 |
| Performance and evidence across backends | Match accuracy and workload selection across portable and qualified optimized CPU modes. Capture real actual-or-unknown worker count, frequency, resource use, topology and variance. Investigate any unexplained stable median regression above the roadmap 10% target. Apply documented AMDE overhead targets with A/A noise control. | One local optimized and portable comparison with reference controls. Dedicated performance and physical measurements pending. HPC-0001/4, EXT-01/07 |
| Optional MPI and distributed SPD | Qualify only named single-host configurations. Check supported ingress and the reported metric and threshold for zero and nonzero RHS. | Local Open MPI checks are recorded below. Physical multi-node qualification is deferred and nonblocking for 1.0 under DEC-009. Ingress and report contract remain open. HPC-0003, COH-0002, EXT-04 |
| Installation, ABI and portability | Build and test candidate from verified clean archive in each advertised platform configuration. Rebuild with controlled inputs. Relocate full installed prefix, use CLI without repo and compile/link/run a published C consumer. Publish ABI, file-format and SemVer policy. | Local C static/shared controls pass. Full installed CLI failure, host status and platform acceptance remain. DX-0001, SAFE-0003, EXT-05 |
| Scientific reproducibility and usability | Archive two replay runs with input provenance, exact artifact/build IDs, backend and numerical thresholds. Compare equivalent outputs across qualifying platforms. Independent scientists finish scoped tutorials and pilots from public artifact, including CPU ML. | Local deterministic bundle, C/Python and notebook workflow evidence. Input-only receipts, project path and independent replay/pilots open. DX-0003/4, EXT-05/06 |
| Experimental and research tiers | Label optional device, LLVM, beyond agreed model scope and research methods in the inventory. Publish configurations, limitations and any explicitly qualified reference case. | Current roadmap identifies advanced families, but final API inventory and platform claims await owner review. EXT-08 |
| Independent release decision | Close or record approved and justified dispositions for every gate blocker. Fresh independent reviewer assesses corrective evidence, compatibility, omissions and external results. Record advisory release call with owner decision. | Open blockers. First cycle completed. Fresh review after corrective verification. EXT-10 |

## Single-host MPI evidence

On implementation revision `edc2762`, Debian 13 x86-64 with Open MPI 5.0.7 passed
all 23 tests in `make MPI=1 test-mpi`, with jobs using 1, 2, and 4 ranks on
one host. Coverage includes collectives, messages and request lifetime, CSR and halo
exchange, distributed PCG against SciPy, zero RHS and breakdown, collective budgets,
checkpoint/restart, and weighted CPU training. The manufactured 24 × 24 SPD case
passed three runs each at 1 and 2 ranks in one shared-memory group, including
checkpoint/restart. The maximum relative PCG residuals were `9.588412e-12` and
`9.588417e-12` at `rtol=1e-11`. Maximum relative solution errors were both
`4.939471e-11` to the shown precision. This is implementation evidence at the
named revision. The candidate must repeat applicable qualification checks.

Contradictory independent results stay open until the targeted acceptance cases pass.
Physical multi-node results remain outstanding under DEC-009. [Validation matrix](VALIDATION_MATRIX.md) · [External procedures](EXTERNAL_VALIDATION.md) · [Decision register](DECISION_REGISTER.md)
