# Cycle 002 implementation handoff

The fix branch incorporates the published review commit `b3864fe`
and the Cycle 001 implementation at `2dedb67`. The executable changes
below are pinned at `62ce33c`. All four blocker fixes are ready for
independent re-review. The board's historical verdicts and release gates
remain authoritative until it reviews the new candidate.
[Published review](SUMMARY.md) · [Original verdicts](VERDICTS.md) · [Release gate](../../RELEASE_GATE.md)

| Finding | Implementation | Local evidence and remaining gap |
| --- | --- | --- |
| QA-0002 | `b1a9c8a`, `2f076de` | The exact local linear witness reports 2 through NumC, typed Float64 and CSR, including a reversed typed view. The eigenvalue witness reports 1/5 and the SVD witness reports 1 across the three representations. The MPI witness reports 1 against `atol=0.5`. All failed verification and MathDoc publication. The local replay control preserved the certified reference, rejected the wrong candidate, and passed the valid candidate. Qualified or inconclusive outcomes remain dependent on arithmetic, workspace and rounding mode. |
| NUM-0005 | `30b99e0` | Both solvers returned exact scalar solution 1 in one iteration with zero primal and normal residuals at `1e-200`, 1 and `1e200` for NumC, typed Float64 and CSR. Scaled rectangular controls passed. The raw public transpose can still exceed Float64 range. Startup normalizes the expanded result before narrowing. |
| SAFE-0005 | `eb43f31` | The saved allocator observer measured 524,288 bytes at the allocation on both NumC and C copy, matching the high-water counter. The cache was evicted before allocating the new payload. Static and shared controlled allocation failure and callback checks passed on the scoped ABI operations. |
| HPC-0005 | `b6c4014` | The saved two-rank asymmetric fixture returned `[8,-8]` within a 15-second deadline. Local regressions pass direct and planned SpMV and verified receipts with two and four ranks, empty ranks and packed, boxed and mixed ingress. The entire 27-case single-host MPI suite passed. Physical multi-node qualification remains deferred and nonblocking under DEC-009. |
| NUM-0002 | `30b99e0`, `61f1da2` | All 72 original `1/3` cases reproduced the exact transpose and met the independent primal and normal residual checks. All six three-scale controls remained nonconverged. The matched-tolerance performance gate is still open under HPC-0006. |
| QA-0001 | `b1a9c8a`, `2f076de` | The prior three-format eigen witness rejected wrong results and preserved the valid report byte-for-byte. The Cycle 002 spectral script kept true null, complex, subnormal and structured-inconclusive controls. |
| COH-0002 | `b1a9c8a` | Valid local and two-rank nonzero and explicit zero-RHS receipts export with a residual upper bound. The cancellation receipt fails. Legacy caller-supplied provenance remains distinguishable. The implementation awaits independent verification. |
| NUM-0004 | `36f9aa2`, `62ce33c` | Both binary64 inverse FFT APIs retain the least subnormal DC bin in both saved mixed-scale orders. Existing finite extreme controls and SciPy comparisons passed. The signed IEEE infinity policy under DEC-010 passed both signs and both APIs. Other bins remain subject to cancellation. |
| DX-0001 | `d081aae` | The quickstart documents the complete relocatable prefix and Python 3.11 minimum for tools. Clean archive installation and relocated CLI, static/shared C and Python consumers passed on Debian x86-64. Primary Ubuntu and native ARM64 release qualification remain open. |
| DX-0002 | `351597f` | Checkout LSP regression covers a pristine lock, unsaved package edits, saved drift and relocking. Imported definition and hover use verified package bytes. Normal local and embedded lookup controls passed. The board's full installed editor probe withheld the unsaved formula. |
| DX-0004 | `b1a9c8a` | Fresh bounded reference and live receipts are required for numerical replay. Legacy records remain readable and their input and identity checks remain available. Local known-solution and cancellation falsification controls passed. Independent replay on a second qualified system remains open. |
| HPC-0006 | `61f1da2` | The bounded packed NumC recurrence reuses workspace. Initial and final certificates remain compensated. The 160×64 board workload improved by roughly 2× versus the prior implementation at the requested tolerance. It still exceeds the baseline performance target. |
| DX-0005 | `d081aae` | The portable reproducible build recipe produced matching CLI, static archive and shared-library bytes from two clean source paths using GCC 14.2.0 and GNU binutils 2.44 on Debian x86-64. Each additional toolchain and platform needs its own evidence. |
| HPC-0007 | `d081aae` | The guide now matches observed nonempty packed GEMM telemetry. Empty products preserve the previous observation. Native and CBLAS controls cover empty-first and empty-after sequences. |
| LANG-0004 | `0f56bb7`, `62ce33c` | DEC-011 selects nearest-even decoding for source Float64 literals with host state restoration. Static and shared C host tests cover halfway and adjacent literals, the subnormal boundary, existing flags, a frontend error and three directed rounding modes. The machine text controls continue to pass. |
| Stable API and public ABI | Inventory update in this handoff | The draft records the tested surface and approved numeric policies and the remaining qualification work. The public C header and the versioned dynamic export set match the published review production tree. Final inventory sign-off, wider platform qualification and external replay remain open. |

## Benchmark and reproducibility

The board's [LSQR benchmark](../../evidence/cycle-002/benchmark_lsqr.py)
checked twelve alternating samples on CPU 0 of an Intel Xeon Platinum
8573C. Each sample ran eight solves of the same seeded 160×64 problem at
`tol=1e-11` with a known solution. The optimized build used 39 iterations,
an 8,960-byte workspace, maximum solution error `1.11e-10` and maximum
independent normal residual `9.36e-12`. The prior corrective build used
40 iterations, the same workspace and a `7.26e-12` normal residual.
Their paired medians were 21.4 ms and 45.6 ms. In a separate alternating
comparison the board baseline used 40 iterations and 5,888 workspace
bytes. The optimized and review baselines measured 22.6 ms and 8.1 ms
respectively. These local results support a scoped optimization.
The 10% regression investigation remains open.

## Local validation of `62ce33c`

All checks ran on Debian 13 x86-64 with GCC 14.2.0. Numerical
references used NumPy 2.3.5 and SciPy 1.17.0. Counts include the listed
configuration-specific skips. No hosted runner was used.

| Configuration | Evidence |
| --- | --- |
| Portable | 438 regression cases with 2 skips and 127 reference cases with 21 skips. Eight Python embedding tests, static and shared C host tests, and controlled allocation-fault tests passed. The original allocation observer and literal-rounding probes passed. |
| ASan/UBSan with leak detection | 438 regression cases with 3 skips and 127 reference cases with 21 skips. Both ordinary C host linkages and the static fault-injection harness passed. |
| CBLAS/LAPACK | 438 regression cases with 3 skips and 127 reference cases with 9 skips. The saved spectral witnesses produced the same decisions in portable, sanitizer and CBLAS/LAPACK configurations. OpenBLAS separately retained unknown team size for its eager and planned products. |
| OpenMP | 22 focused CPU, planner and IR cases with one LLVM-only skip. The empty-first and empty-after packed product observations matched the documentation. |
| Open MPI 5.0.7 | 27 tests passed across one host with 1, 2 or 4 ranks. Saved halo and distributed verification witnesses completed within their deadlines. |
| Reproducible archive | Two clean builds produced byte-identical CLI, static archive and shared-library artifacts, including a source path with spaces. The relocated prefix passed the CLI, C, Python, board editor and replay probes and the actual Jupyter protocol test. |
| Source maintenance | Formatting, generated source and MathML table checks passed. The ABI header, linker map and versioned dynamic export names agree with the Cycle 001 candidate. |

With `REPRODUCIBLE=1`, the portable CLI hashed to
`ab6a481bb7e7f5cecea856b6b166477e01903155a7ddd0a2f72fcc1951e01b4c`
in both source paths. The relocated run record reported the same hash.

## Reproduction commands

Run within the checkout using the named build artifacts. Use an empty
working directory for the saved fixtures that publish files.

- `python3 docs/reviews/evidence/reference-calculations/numerical_cycle_002.py build/blas0-lapack0-sanitize0/arda` checks both residuals, scaled solver startup, FFT and statistics.
- `python3 docs/reviews/evidence/validation-scripts/qa_cycle002_spectral.py build/blas0-lapack0-sanitize0/arda` checks exact spectral references, controls and preservation of the prior report.
- `make MPI=1 test-mpi MPIEXEC_FLAGS=--oversubscribe` repeats the local functional suite when the configured Open MPI development headers and libraries are available. Run the saved `hpc-cycle002-mpi-send-only-halo.arda` with two ranks and a 15-second deadline.
- Compile `runtime-cycle002-tensor-cache-order.c` against the portable static library with `-Wl,--wrap=malloc,--wrap=calloc,--wrap=free` to check the observed and reported tensor allocation peak.
- Compare fresh archives using `REPRODUCIBLE=1` in two paths and relocate a complete install. [Portable build recipe](../../../IMLADRIS_TOOLS.md#reproducible-portable-build-on-linux)

After independent clearance, the owner can merge both cycles in one PR.
The pinned physical laptop campaign follows merge and owner-supplied
hardware and SSD limits.
