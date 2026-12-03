# Arda 1.0 stable API inventory

This inventory records the maintainer-approved compatibility scope for
Arda 1.0. It covers the listed entry points, documented representations,
numerical criteria, error contracts and ownership rules. Optional providers
and platforms have separate qualification limits. Final archive and
artifact checks remain open under the release gate. DEC-013 records the
qualification deferred from 1.0.
[Scope approval](DECISION_REGISTER.md#arda-10-api-and-release-name) ·
[Current release gate](RELEASE_GATE.md)

## Language, CLI and embedding

| Surface | Supported inputs and outputs | Ownership, errors and compatibility |
| --- | --- | --- |
| Core language and frontend | NUL-free UTF-8 source, spaces for indentation, English and Elvish-inspired keyword spellings, signed Int64 and Float64 scalars. Decimal literals use a locale-invariant decimal point and nearest-even decoding. Literal conversion restores the caller's floating-point environment. | Integer arithmetic is checked. Float64 follows binary64 arithmetic on the qualified platform. Word `not` binds below comparisons and above `and`, and `!` is tight. Use parentheses or explicit `and` for comparison chains. The frontend reports source locations. C frontend token spans are byte offsets and borrowed for the callback. |
| Imports and evaluation | Bare standard names precede local files. Quoted paths containing a directory or `.arda` extension select files; locked `pkg:` names use the verified project snapshot. | The VM owns module namespaces. Aborted initializers stay failed in that VM. Use a new VM to retry. Prior side effects may persist. Already completed dependencies remain usable. |
| CLI and project execution | Direct script, `run`, `repl`, `check`, `fmt`, `test`, `doc`, `build` and local lock/cache operations. `run --workdir DIR` sets the file base explicitly. | Direct file paths use the caller directory. Quoted imports resolve from their source. Project archives contain source, manifests and the lock if present. Data are staged separately. Developer tools use a matching installed prefix and Python 3.11 or newer. A failed run returns nonzero. |
| C embedding, ABI 1 | `arda_vm_new/free`, `arda_eval/get/set/call`, scalar constructors/readers, frontend visitors, tensor and CSR copy/borrow/clone/pin. The public header defines status, dtype, ABI and descriptor numbers. | One serialized host thread at a time per VM, independent VMs may run on separate threads. Retain/release handles and unpin before VM close. Pinned views hold backing storage and are read-only to the host. File I/O is opt-in. Runtime/compile diagnostics, busy, argument, limit and allocation statuses must be distinguished. Cycle 002 independently verified allocation-failure recovery for tensor copy, clone, borrow and CSR copy. The subsequent tensor-cap fix awaits re-review. General creation and evaluation recovery is deferred. |
| Python adapter | Scalar and VM APIs over ABI 1, optional native-endian NumPy interchange and canonical SciPy CSR. | Copy writable, nonnative or nonpacked inputs when borrowing cannot meet the contract. Borrow aligned, immutable, packed storage with an external owner. Views retain a pin. Use explicit copies for independent writable results. |

[Language and resource limits](../PALANTIR_RUNTIME.md) · [Developer tools](../IMLADRIS_TOOLS.md) · [Embedding and interoperability](../EARENDIL_INTEROP.md)

## Scientific arrays and algorithms

| Surface | Representations currently supported | Ownership, copies and resource charges | Failure and numerical contract |
| --- | --- | --- | --- |
| `numc` | Float64 arrays of rank 1–8. Scalar reductions over all supported dimensions. Matrix-only operations have separate shape checks. | Reshape/permute may share backing data. Var/std read supported views directly. Other kernels can pack views. Results normally own new storage. | Heap cap 16 million elements. Empty reductions and incompatible shapes are explicit errors. Var/std return NaN for nonfinite samples. Mathematically out-of-range variance can return infinity. |
| `tensor` | Typed heap arrays and views, including negative strides, and read-only mapped or buffered `ARDATEN1` files. Each operation has its own dtype/layout support. | Views share buffers; ownership follows the backing object. Mapped input remains read-only. Use explicit copies for pack/materialization. Block/file work is budgeted independently from the mapping. | Checked dtype, shape, offset and mutation rules. Heap cap 16 million elements. Allocation failure and unsupported representations have separate diagnostics where available. A valid view does not imply eligibility for every kernel. |
| `sparse` | Native COO and canonical CSR with UInt32 dimensions/column indices, host-sized row offsets and finite Float64 values. Explicit dense and Matrix Market conversions. Rank-one `sparse.matvec` accepts NumC, typed Float64 including legal views and mappings, and the documented AD cases. | Immutable output. COO→CSR may require both formats and sorting workspace. Components returned to callers are copies. Matvec returns NumC for NumC input and packed Float64 for typed input. CSR conversion and checked algebra avoid densification unless explicitly requested. | CSR rows are strictly sorted with no duplicates or explicit zeros. Observe the sparse budget, including transient conversion. |
| `linop` | Rank-two NumC and typed Float64 including supported signed strides, COO/CSR and documented structured operators. Public apply/transpose accept rank-one or rank-two NumC and typed Float64 right operands, including legal signed and zero strides and stable read-only mappings. | New NumC output with no RHS packing. Operator-owned dense factors are copies; COO can require conversion. Explicit CSR transpose uses per-column compensated scratch, charged to the tensor budget. | Matching input axes, finite products and numbers. Structured operators retain their documented matvec semantics. |
| `solver.solve` | CG, MINRES, GMRES, BiCGSTAB, LSQR and LSMR. Float64 right-hand sides are one-dimensional NumC or typed data, subject to per-method operator requirements. | Packed RHS can be read directly; other supported inputs can be packed. New NumC solution. Budgets cover Krylov scratch, verification scratch, preconditioners and output, with separate sparse conversion accounting. | The map reports stop reason and measured residuals. Explicit dense and CSR least squares recompute both stopping metrics with rounding bounds; an inconclusive value yields nonconvergence. Structured LSQR/LSMR primal checks and the normal-residual limitations require explicit qualification. |
| `solver.verify`, `verify_eigen`, `verify_svd` | The corresponding documented linear and spectral operators. Real or real/imaginary Float64 eigenvectors; optional conditioning is restricted to documented forms. | Work is private and budgeted. The result map is separate from the supplied vectors. | The default keeps the product-relative spectral formula. The opt-in normwise criterion uses a documented operator scale. The verifier returns a read-only receipt for the selected criterion, including a conservative residual upper bound. If the bound cannot establish the tolerance, verification fails. Zero RHS requires an explicit absolute tolerance for a receipt. |
| `linalg` | NumC LU, Cholesky, QR and their solves, with documented tridiagonal/banded helpers. Optional LAPACK supplies SVD/eigen and operator randomized SVD where supported. | Factors own packed copies. Results and factor inspection outputs are separate. On failure unpublished buffers are reclaimed before returning to Arda code. | Runtime errors include singularity, invalid shape, nonfinite input/solution and exceeded memory budgets. Optional methods diagnose unavailable backends. |
| `stats`, `calc`, `tensor.ifft` | Finite NumC vectors for `stats`; Float64 batch and streaming dispersion. Radix-2 FFT/IFFT accept the documented NumC real/pair and typed vector forms. | Online moments use constant state. IFFT has new output and budgeted extended-exponent scratch when the finite Float64 input approaches the range limit. | Explicit population/sample normalization. `stats` rejects nonfinite inputs and out-of-range results. A binary64 inverse FFT returns signed IEEE infinity for final exponent overflow under DEC-010. FFT accuracy depends on twiddle rounding and cancellation. |
| File computation | `compute.stream_stats`, block reductions, `file_matmul`, `file_spmv`, bounded file QR and supported optional spectral file operations. | Buffered reads, separate tensor/scratch and optional disk budgets. Output publication is atomic. The file CSR row, column, value and vector inputs stay on disk. | Explicit dtypes, dimensions and file errors. File CSR workspace stays bounded, with locality-dependent I/O. The large full-size physical workloads remain open. |
| Differentiation and simulation | Scalar reverse-mode AD; supported Float64 tape operations, JVP/VJP, checkpoint and activation offload; documented RK45 and structured simulation workflows. | Tape, checkpoints and scratch are operation-specific. Checkpoint replay requires compatible operation semantics and input lifetimes. | Verify numerical error against scoped references. Arbitrary native, sparse, distributed or all-dtype AD requires explicit qualification. |
| Optional MPI | Qualified single-host configurations. Explicit initialization, communicators, request lifecycle, row-sharded vectors, CSR and SPD PCG. Generic `dist.csr` accepts boxed lists or packed rank-one host tensors with Int64 indices and Float64 values. Both forms are copied to owned native CSR storage. | Pending requests root their buffers, with private copies for asynchronous sends. Rank-local budgets and bounded halo workspace apply separately from process RSS and boxed ingress. | Collective agreement and rank-local failure rules apply. Physical multi-node qualification is deferred under DEC-009. The packed typed path uses the same collective checks as lists. Distributed verification requires explicit absolute tolerance at zero RHS. |

[Typed arrays and files](../../research/implemented/typed-tensors.md) · [Solver and operator contracts](../../research/implemented/aule-solvers.md) · [Beyond-RAM operations](../../research/implemented/beyond-ram.md) · [MPI and distributed contracts](../ANCALAGON_HPC.md)

## Resources, formats and compatibility

- **Accounting.** Managed bytes cover the VM's published object accounting and are enforced at instruction boundaries. Tensor buffers, active workspaces, cached workspace, mappings, sparse payload, external-provider allocations, process RSS and disk usage have distinct meanings. The tensor cap includes live owned payload, reservations and retained cache. A payload allocation evicts any idle workspace that would otherwise exceed the cap. Applicable operation limits and tensor/sparse budgets include declared temporary buffers and outputs where documented. No one counter is a process resident-memory cap.
- **File compatibility.** `ARDATEN1` files have fixed little-endian headers, dtype and dimensions plus validated payload ranges. Matrix Market support is the documented real coordinate subset with canonicalization on read. Manifest, lock, experiment, checkpoint and MathDoc records each have their own schema and supported reader. An input receipt checks the stated inputs and version. An additive versioned replay record captures executable identity when available, build features, backend, declared options, worker evidence and a live numerical receipt. Comparison rechecks caller-approved inputs and reports identity separately from numerical criteria. Schema 1 covers a bounded measurement. Opt-in schema 2 also binds supported explicit linear problems to the checked solution. Reproduction and replay require the exact recorded Arda version. Generate fresh manifests and replay references when upgrading to 1.0.
- **Scientific reports.** AMDE static queries run without calling the inspected function. Native and compiler support varies by detail level. `mathdoc.export(require_verified:true)` checks the supplied residual, tolerance and verification flag when present. Native verifiers issue a common receipt with recomputed measurement provenance, and legacy maps continue to report caller-supplied provenance. Distributed verification requires collective agreement on the operator and thresholds.
- **Text.** `text.format_float64` and `text.parse_float64` round-trip binary64 including signed zero and subnormals. Compact display keeps about 15 significant digits. The machine spellings for nonfinite results are `inf`, `-inf` and `nan`. NaN payloads are outside this guarantee. [Machine text contract](../PALANTIR_RUNTIME.md#float64-machine-text)
- **Packaging.** Keep the release-matched runtime, developer tools, C header and ABI libraries together in one relocatable prefix. Match the shared library ABI and retain required backend dependencies. The opt-in reproducible build recipe is qualified locally for the recorded portable Linux toolchain. Each advertised platform needs a clean archive build and external consumer tests.
- **Compatibility policy.** Stability applies to the listed entry points and documented input combinations. Arda follows semantic versioning from 1.0. Patch releases may correct numerical errors within the documented criterion. Additive entries require a compatible minor release; incompatible language, status, ABI, schema or ownership changes need migration and a major version. Existing pre-freeze programs may need the documented `not` and comparison migration.

### ABI freeze and evidence

The public declarations are in `include/arda.h`. The ABI version, status
and dtype values, and published structure layouts are stable within ABI 1.
On Linux, the shared library uses `ARDA_1` and the explicit allowlist of
35 public functions. Ownership and callback rules for borrowed and pinned memory belong
to the ABI contract. A compatible declaration alone is insufficient when
the consumer embeds a different C ABI or optional dynamic dependency.

Recorded coverage includes relocated static and shared C consumers,
Python embedding and installed tooling. The 1.0 release gate tracks the
checks for the exact publication artifacts. Native ARM64 qualification
remains deferred under DEC-012. DEC-013 records the remaining independent
qualification deferrals.
[Public header](../../include/arda.h) · [ABI linker map](../../include/libarda.map) · [Original installation review](cycles/002/DEVELOPER_EXPERIENCE.md) · [Ubuntu follow-up](evidence/results/dx-followup-002.md)

## Approved decision scopes

The table preserves the status recorded during the earlier review cycles. See the release gate for current qualification.

| Decision | Status at review |
| --- | --- |
| DEC-002 · LANG-0003 | Cycle 002 verified explicit Float64 machine text, including floating-point environment restoration. |
| DEC-003 · NUM-0003 and COH-0002 | Cycle 002 verified the opt-in normwise criteria. The bounded native receipt and distributed correction await re-review under QA-0002. |
| DEC-004 · COH-0001 and HPC-0003 | Cycle 002 verified the agreed Float64 typed and mapped operator inputs and packed MPI CSR ingress. |
| DEC-005 · SAFE-0003 | Cycle 002 verified allocation recovery for tensor copy, clone, borrow and CSR copy, plus the fresh-VM import policy. |
| DEC-007 · DX-0004, HPC-0001 and HPC-0004 | Cycle 002 verified worker policy reporting and partially verified replay. Bounded replay awaits re-review and independent cross-machine execution remains open. |
| DEC-009 · MPI | Qualification claims are scoped to tested single-host configurations. Physical multi-node qualification is deferred and nonblocking for 1.0. |
| DEC-010 · NUM-0004 | Binary64 inverse FFT returns signed IEEE infinity at final output overflow. |
| DEC-011 · LANG-0004 | Decimal source literals use nearest-even. The host rounding mode and exception state are restored. |
| DEC-012 · DX-0001 and EXT-05 | Native Linux ARM64 is outside the qualified 1.0 scope. Ubuntu x86-64 and independent replay still require evidence. |

[Owner approvals](DECISION_REGISTER.md#owner-approvals-for-the-remaining-contracts) · [Cycle 002 verdicts](cycles/002/VERDICTS.md)

Keep accelerator and LLVM JIT/AOT coverage, broad model inference and training,
unqualified MPI deployments, and research solvers under their scoped
development tiers. The default build remains a portable CPU build.

## Frozen operator and CPU backend scope

| Representation | Direct apply / transpose | Planned apply | Linear residual verification |
| --- | --- | --- | --- |
| Rank-two NumC or Float64 typed matrix | Yes | Unavailable | Yes, including bound replay |
| COO | Yes, with conversion | Unavailable | Yes, with conversion |
| Canonical CSR | Yes | Packed rank-one Float64 RHS, including mapped storage | Yes, including bound replay |
| Diagonal, banded, Toeplitz, low-rank, Kronecker, Poisson and Cartesian | Yes | Packed rank-one Float64 RHS | Measurement-only, subject to the selected criterion |

Direct apply supports matching rank-one and rank-two NumC or typed operands,
including legal negative and zero strides. Verification consumes vectors.
Planned apply checks the saved buffer version and current workspace and output
budget. Negative- or zero-stride nonpacked vectors are outside its contract.
Unknown structured verifier kinds fail closed. Spectral normwise criteria
additionally require a supported operator-scale estimate.

Packed eager GEMM uses the selected available native kernel or CBLAS in a
provider build. Small native calls run serially. OpenMP reports the actual
team, which a runtime limit can reduce below the request. CBLAS reports
unknown requested and observed teams. Empty and generic strided eager calls
preserve the last packed observation. Planned strided GEMM supports tiled
execution. An explicit packed backend requires packed operands. In CBLAS builds
the automatic planner retains the tiled path and an explicit CBLAS plan
uses provider-controlled threading. Compare products at the workload’s
accuracy target, including when explicit FMA changes rounding.
