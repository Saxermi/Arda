# Arda decision log

Record the question, evidence, decision or recommendation, and when to revisit it. Use **Proposed** while a decision is open and **Accepted** once it is agreed. Link to the benchmark or roadmap that supports each entry.

## 2026-11-29 — Mandos performance and MPI evidence

**Status** — Implemented for the cloud audit and open to owner revision

- **Benchmark timing.** Verify full-precision outputs and measure sustained kernels separately from total process time. Interleave AMDE modes with an identical disabled run to expose timing noise. This gives separate workload, startup and RSS evidence. A single end-to-end timer would be simpler and would combine startup, compilation and numerical work.
- **Distributed verification.** Add optional PCG with a separately generated right-hand side and collect MPI topology, rank-level memory and residuals. This exercises the stated tolerance and preserves the lighter SpMV and checkpoint workflow. A gathered solution checked by a serial reference would be simpler to inspect and would need central memory that grows with the entire problem.
- **Pilot qualification.** Keep repeatable local pilot runs and external participant observations as distinct evidence. Local runs establish fixture correctness. Independent pilot users bring realistic data and workflow constraints, and their results require access to those users and data.

[Validation report](docs/MANDOS_VALIDATION.md) · [Cloud acceptance](docs/MANDOS_ACCEPTANCE.md)

## 2026-11-29 — Mandos validation input and output contracts

**Status** — Implemented for the first audit pass and open to owner revision

- **Seeded input checks.** Check local reproducible source, sparse, file and shape cases using the public CLI, so the same cases can be compared across compiler and sanitizer builds. A guided fuzzer could explore deeper paths and would need instrumentation, a maintained corpus and a separate runner.
- **Numerical data.** Read Arda's Float64 tensor export directly for independent comparisons. This preserves every value and exercises file interchange. Explicit 17-digit text output could make the values easier to inspect and would need a round-trip precision contract across the runtime formatters.

[Mandos validation and results](docs/MANDOS_VALIDATION.md)

## 2026-11-29 — Imladris measurements, documentation and reproduction

**Status** — Implemented in 0.27.3–0.27.4 and open to owner revision

- **Measurement scope.** Collect operating-system counters in the child process and use fresh processes for benchmark samples. This captures native kernels, including external BLAS, and separates program and driver elapsed time. The measurements give process and rank totals. Optional sampled stacks or fine-grained tracing could identify hot functions and collective wait times, and would require platform-specific support or instrumentation and trace limits.
- **Static scientific views.** Compile source and reuse MathIR and the bounded cost analyzer. A `# units:` comment declares units for documentation. Static views work with unexecuted code and preserve the scientific distinction between assumptions and measured observations. Runtime inspection could resolve dynamic dispatch and supplied bindings, and would need an initialized VM and explicit execution boundaries.
- **Reproduction and verification.** Compare the declared Arda version and SHA-256 content with caller-selected files and byte limits. A separate report check compares the supplied residual with its tolerance. This makes verification predictable and permits relocation of inputs. Automatic replay could rerun an experiment and compare outputs, and would require an approved runner, resource limits, and an execution policy.

[Profiler, report contracts and validation](docs/IMLADRIS_TOOLS.md#0274--scientific-documentation-and-reproduction)

## 2026-11-29 — In-process frontend, package cache and debug symbols

**Status** — Implemented on the Imladris branch and open to owner revision

- **Native frontend.** Standalone `arda run` enters the native VM directly. The shared C frontend provides source checks and token visitors to long-lived developer processes, while TOML, LSP framing and Jupyter messaging keep their Python adapters. This removes repeated executable launches and keeps existing protocol behavior. A full native protocol port could remove the remaining Python dependencies and would require separate TOML, JSON-RPC and Jupyter implementations and compatibility tests.
- **Package cache.** Key local snapshots by the verified lockfile. Check the bytes on cache hits, publish under an exclusive lock and lease the snapshot throughout the run. This avoids package copies on warm runs and leaves disk cleanup explicit. An unchecked persistent store would read fewer bytes and would require a trust mechanism for the cache. Per-run snapshots are simpler to discard and repeat the copy.
- **Debug symbols.** Record instruction ranges and slot indices during debug compilation. This keeps the runtime's ordinary slot and capture decisions and adds metadata to debug builds. Named environments simplify inspection and increase heap use. Moving inspection to full VM instrumentation could track more dynamic events and would introduce additional runtime cost.

[Developer tools and validation](docs/IMLADRIS_TOOLS.md)

## 2026-11-29 — Imladris developer tool interfaces

**Status** — Implemented in 0.27.0–0.27.2 and open to owner revision

- **Frontend and protocol adapters.** Reuse the native lexer and parser for diagnostics and formatter equivalence checks. Implement TOML, the language server protocol and Jupyter orchestration in Python. This preserves the existing native interpreter and avoids duplicating lexical rules. Developer commands need a Python tool installation and may launch the frontend in a subprocess. A native service could reduce process overhead and would need its own protocol and TOML support.
- **Package reproducibility.** Use exact local versions, one resolved package per name and SHA-256 snapshots of the source bytes. This lets the run consume the verified sources and keeps package resolution independent of remote registries. Snapshot copying costs temporary disk and memory. A content-addressed store could reduce repeated copies and would require cache verification and cleanup rules.
- **Debugger and notebook.** Compile debug-mode local bindings into named environments and retain one host VM for a notebook session. The terminal can inspect bindings directly and a notebook preserves scientific data between cells. Debug-mode frames use more environment storage. Debug-symbol tables could preserve stack allocation and would require accurate lexical lifetime metadata. A subprocess per notebook cell would isolate state and would need an explicit persistence protocol to recover the shared workspace.

[Developer tool contracts and validation](docs/IMLADRIS_TOOLS.md)

## 2026-11-29 — Replicated MPI training and explicit ML measurements

**Status** — Implemented in 0.26.5 and open to owner revision

- **Optimizer state.** Synchronize the initial model and checkpoint from rank zero, reduce the gradient as a sample-weighted mean, and update a complete AdamW replica on every rank. This reuses the validated optimizer and keeps each rank ready for the next batch. Each rank retains all parameters and moments. A root-only optimizer would avoid duplicate optimizer work and need a parameter broadcast per update. Sharding could reduce moment storage and would require a separate distributed ownership and restart protocol.
- **Communication.** Reduce one Float64 vector per parameter tensor. This preserves tensor boundaries and keeps packing logic small. Gradient buckets could reduce collective startup costs for many small layers at the cost of explicit packing, additional transient storage and bucket ownership tests.
- **Reporting.** Register static ML formulas and collect bounded observed metrics through explicit calls. This keeps measurement code outside the regular training and inference paths. Automatic per-operation tracing could expose finer timings and would add event storage, instrumentation overhead and a trace retention policy.

[API, references and local measurements](docs/AINULINDALE_DISTRIBUTED.md)

## 2026-11-29 — Fourier Neural Operator for periodic heat

**Status** — Implemented alongside the fixed Dirichlet reference in 0.26.4 and open to owner revision

- **Fourier path.** Multiply the retained spectrum by a learned complex channel matrix at each mode. Apply cosine and sine projections in real Float64 tensor operations so the existing AD engine differentiates the layer at arbitrary grid lengths. The direct projections cost work proportional to grid length times retained modes and store both bases. A batched real FFT plus an adjoint could scale better as grids and mode counts grow. It would require transform and dtype API work and tests for normalization, Hermitian symmetry and Nyquist handling.
- **Conditioning.** Supply temperature, scaled diffusivity and two pointwise interaction features to a small FNO block. These features help represent the smooth dependence of mode damping on the diffusivity. A deeper model with only raw temperature and diffusivity could learn its own features and would need a separate training and validation budget. The periodic reference tests interpolation in a spatially constant diffusivity and transfers the same weights from 24 to 48 points. The classical solver accepts the diffusivity directly and remains the faster route for this known PDE fixture.

[Architecture and measurements](docs/AINULINDALE_SCIML.md#periodic-heat-fourier-neural-operator)

## 2026-11-29 — Low-rank adaptation and scientific ML baselines

**Status** — Implemented in 0.26.3–0.26.4 and open to owner revision

- **Adapters.** Train two Float64 factors and treat the base and bias as constants. The input derivative still includes the base matrix. This reduces trainable storage and optimizer moments while constraining the update to the chosen rank. Full fine-tuning can fit unrestricted updates and increases gradient and optimizer state. The packed path reuses the symmetric Q4/Q8 decoder in both sweeps. NF4 with quantized scales would need a new layout, kernels and model-level validation.
- **Optimizer.** Keep one row and one column moment per matrix and expose the step and learning rate explicitly. This reduces persistent state and uses an approximation to element-wise second moments. Adam keeps the element-wise first and second moments and offers a different convergence and storage trade-off. The adapter benchmark uses Adam for both arms to isolate the change in trainable parameters.
- **Simulation gradients.** Differentiate the executed RK4 or heat steps and replay under the existing checkpoint budget. This preserves the derivative of the discrete objective and incurs replay cost. A continuous adjoint could use fewer retained states with a separate backward integrator. It would need tests for disagreement with discrete gradients and for backward integration error.
- **PINN.** Encode zero endpoint values in the trial field and evaluate analytic spatial derivatives within the trainable graph. This gives exact boundary values and a short gradient path for this ansatz. General nested spatial AD would support a wider choice of networks and equations, with added differentiation and validation work. The classical solver computes the solution on its grid without training. Grid refinement can reduce its discretization error.
- **Heat operator.** Learn an 8-by-8 map on a fixed Dirichlet sine basis. This keeps inference and parameter count small and restricts the supported domain to the trained grid, physics and initial-field family. The separate periodic Fourier Neural Operator evaluates parameter conditioning and grid transfer. A DeepONet could handle other input and query grids with its own architecture, training labels and generalization tests. For known fixed physics, the direct discrete sine solution reaches rounding-level accuracy with zero training cost.

[Contracts, provenance and measurements](docs/AINULINDALE_SCIML.md)

## 2026-11-29 — Llama GGUF and bounded CPU inference

**Status** — Implemented in 0.26.1–0.26.2 and open to owner revision

- **Numerical baseline.** Target the bias-free Llama GGUF decoder with SentencePiece and Float32 KV entries. Keep Float64 activation products using decoded weight blocks. This gives agreement with an independent dequantized reference. Packed activation products as used by llama.cpp can improve throughput and would require an explicit accuracy target for the changed rounding and generated token differences.
- **Weight access.** Offer resident, mapped and streamed execution for the same tensors. Streaming bounds the charged I/O buffers and reduces process RSS for the 1.1B fixture. It rereads uncached weights during decode. A larger cache or more aggressive asynchronous reads could reduce repeat read costs while increasing memory and runtime complexity.

[Inference and out-of-core measurements](docs/AINULINDALE_INFERENCE.md)

## 2026-11-29 — Bounded convolution and optimizer updates

**Status** — Implemented as explicit options in 0.26.0 and open to owner revision

- **Convolution.** Pack a tile of output positions for each GEMM call. The AD node reads input and filter values for each window during backward. This avoids the full patch allocation, at the cost of repeated packing and GEMM dispatch. An implicit or direct forward kernel could reduce packing and calls. It would add its own cache, layout and derivative validation work.
- **Optimizer publication.** Compute each update once per tile and write the parameters and moments at their final file offsets. Record a SHA-256 digest of the staged snapshot and publish by atomic rename. This bounds tensor scratch and preserves earlier state when an update fails. The approach uses temporary disk space and a sequential checksum pass. In-place updates on owned buffers could remove much of the I/O and would need alias and failure recovery rules.

[Resource contracts and measurements](docs/AINULINDALE_NN.md#tiled-convolution-and-streamed-optimizer-updates)

## 2026-11-29 — Float64 training baseline and explicit optimizer state

**Status** — Implemented in 0.26.0 and open to owner revision

- **Layers and AD.** Compose Float64 tensor operations with the existing AD engine. Convolution lowers to a packed patch matrix and GEMM. This reuses the tested matrix product and supports gradients through the same graph, at the cost of patch workspace and generic backward scheduling. Direct or tiled convolution could limit temporary memory and would add separate backward kernels and validation.
- **Optimizer state and persistence.** Updates return new parameters and moments in an explicit order. A checksummed checkpoint stores their values and shapes, so the same step can resume with unchanged hyperparameters. This simplifies comparisons and avoids mutation through aliases. New buffers and checkpoint packing raise transient memory. An owned in-place state or streaming tensor container could reduce peak memory and would require lifetime, partial-write and atomicity rules.

[Training contracts and benchmark](docs/AINULINDALE_NN.md)

## 2026-11-28 — Distributed checkpoint publication and explicit HPC plans

**Status** — Implemented in 0.25.6–0.25.8 and open to owner revision

- **Checkpoints.** Publish a small manifest by atomic rename after independent, checksummed rank writes. The shared filesystem and the existing Arda file support suffice. Immutable generations let in-flight readers finish and leave the previous manifest intact when a write fails. Each checkpoint creates a file per rank, and old generations consume space until the caller retires them. Collective MPI-IO or parallel HDF5 could reduce file counts and improve striping, with new layout, publication and cluster validation work.
- **ACE-HPC.** Plan SpMV for the existing communicator. Report the exact planned payload separately from measured wait time. Check incremental workspace against rank and shared-memory group limits and use the local path when the matrix has no halo exchanges. Explicit calls keep topology discovery and profiling out of the existing solver. An allocation-aware automatic tuner could choose layouts for future launches and would require a scheduler contract, model calibration and evidence from real nodes.

[Checkpoint and ACE-HPC contracts](docs/ANCALAGON_HPC.md#0256-checkpoint-and-restart)

## 2026-11-28 — Explicit devices and row-distributed numerical kernels

**Status** — Implemented in 0.25.0–0.25.5 and open to owner revision

- **Device provider and ownership.** Use the portable CPU backend as reference and an opt-in OpenCL provider for device buffers and kernels. OpenCL covers GPUs from several vendors and supports a CPU test provider. An explicit upload snapshot costs host RAM and a copy while ensuring the submitted data remain stable. CUDA could unlock tuned NVIDIA libraries and would narrow the first provider's hardware range. A pinned-host-buffer API could avoid snapshot copies and would need an explicit promise forbidding writes until completion.
- **Hybrid scheduling.** Partition an AXPY range explicitly and bound the OpenCL side to two reusable slots. This overlaps host arithmetic with submitted device work and exposes transfer and wait costs. The caller chooses placement and tile size. An ACE-selected fraction would save manual tuning and would need measured transfer rates, launch overhead and workload-specific calibration.
- **Distribution and communication.** Use balanced row ranges, Int64 global indices and per-rank compact CSR. Precompute each unique ghost and use a nonblocking all-to-all-v exchange for values. This can overlap local-only rows and avoids gathering full vectors. Per-peer metadata grows with communicator size. A graph communicator and neighborhood collectives could reduce that metadata at the cost of another communicator lifecycle and scaling study.
- **Solver and preconditioner.** Provide CG and bounded local block-Jacobi PCG, and verify success with the recomputed global residual. Local factors trade setup and memory for convergence behavior that depends on the matrix and partition. Algebraic multigrid or PETSc can add stronger global coupling for difficult systems and additional backend and verification costs.

[Device and distributed contracts, validation and measurements](docs/ANCALAGON_HPC.md)

## 2026-11-28 — Optional native codegen, symbolic domains and parallel regions

**Status** — Implemented in 0.24.2–0.24.3 and open to owner revision

- **Native backend.** Opt in to LLVM for verified packed Float64 graphs. Lower one normalized graph for JIT and native object export. ORC handles executable memory and eviction. The LLVM dependency, code cache and cold compilation have real costs. libgccjit could provide a shorter integration on GCC-based platforms and would need its own floating-point, cache and target validation.
- **Symbolic domain.** Use a separate bounded expression with the source MathIR as a domain check. This preserves restrictions after operations such as cancelling a quotient and limits simplification to stated assumptions and local identities. A richer symbolic system could derive predicates and offer piecewise derivatives with more complex equivalence checks and reporting.
- **Parallel scheduling.** Use explicit OpenMP teams over independent blocks and disjoint output ranges. Execution joins before returning. Aggregate scratch is part of the planner bound. This keeps trace and synchronization easy to inspect. A persistent worker pool could reduce dispatch overhead and permit pipelining with explicit events, with added lifetime, cancellation and thread accounting requirements.

[API, validation and measured costs](docs/FEANOR_IR.md)

## 2026-11-28 — Numerical IR, strict scheduling and native MathML

**Status** — Implemented in 0.24.0–0.24.1 and open to owner revision

- **Typed regions.** Reuse the compiler's symbolic extraction and lower verified Float64 regions to the native ACE kernels. This makes the implementation small and explicit. It limits accepted functions to a closed arithmetic subset. A separate compiler IR could accept richer types, control flow and effects, with additional analysis and integration work.
- **Floating-point scheduling.** Keep source operation order and the existing accumulation sequence. Apply common-subexpression elimination, fusion and tiling without FMA and select tiles against an explicit scratch bound. This helps repeatability and retains separate rounding at the cost of some possible throughput. A future explicitly selected fast-math mode could reassociate operations or use FMA with a stated error contract and new comparison tests.
- **TeX conversion.** Generate presentation MathML during development with a pinned converter and ship the small static table. This expands coverage with no runtime package and adds a regeneration step when native TeX changes. Handwritten MathML gives full curation with duplicated maintenance. Runtime conversion could cover dynamic TeX and would add a runtime dependency and a new validation surface.

[Contracts, validation and benchmarks](docs/FEANOR_IR.md)

## 2026-11-27 — Bounded file kernels and exports

**Status** — Implemented in the 0.21 development branch and open to owner revision

Process stable tensor files through explicit block APIs and reuse atomic file publication. Keeping one output tile makes GEMM memory predictable, at the cost of rereading input panels. A panel cache or packed tile layout could reduce that traffic when measured workloads justify the added storage or memory. CSR uses separate typed files so existing tensor readers can validate the arrays. A dedicated sparse container could keep them together and add a row index for larger workloads.

Use sequential Householder QR for the tall file path and compute right SVD results from its triangular factor. The full spectrum path keeps the original matrix outside RAM, with work proportional to the square of its column count. An explicit randomized row-space sketch reduces work for small target ranks. Power iterations could improve that approximation on slowly decaying spectra at the cost of more passes over the input.

Stream SVG primitives and offer explicit stride selection for a smaller plot. A pixel- or extrema-based aggregation could preserve short features for very large series, with a different display contract. Use legacy binary VTK as a small portable scalar export. VTK XML is a candidate for larger grids, additional fields and partitioned datasets. [Processing and export contracts](research/implemented/beyond-ram.md)

## 2026-11-27 — Streaming imports and tiled output publication

**Status** — Implemented in the 0.21 development branch and open to owner revision

Convert supported external formats to the existing `.atn` layout with bounded buffers. This makes imported data available to every existing file reader with one implementation of bounds and tile access. It takes an extra file and one conversion pass. Direct reads of validated NPY files could save that copy for binary inputs. Add a shared read-only source interface if repeated binary reads justify the additional format-specific lifetime and layout checks.

Use one temporary sibling for a tiled result. The caller writes only the tiles it needs and publishes the result at commit. Assembling a result from scratch has tile-sized data writes, and replacing an existing result gives current readers a stable snapshot. A persistent chunk store could support incremental edits and restartable writes, with the added cost of metadata and recovery. Revisit that alternative when implementing the cache and recovery work. [File contracts](research/implemented/typed-tensors.md#streaming-imports) · [0.21 roadmap](ROADMAP.md#arda-021--beyond-ram-data-processing-and-visualization-ame-v2)

## 2026-11-24 — Sparse PCG performance and numerical checks

**Status** — Proposed

**Question** — Should Moria change its sparse solver in response to the SciPy benchmark?

On the single-threaded, million-row tridiagonal test, Arda and SciPy both converged in 12 iterations with a relative residual of about 5.8 × 10⁻¹⁰. Arda's PCG call took 255 ms and SciPy's took 127 ms. Standalone SpMV in the solver runs took 8.89 ms and 3.36 ms per call, respectively. Arda includes structural checks and a true-residual computation in its solver timing. The benchmark verifies SciPy's true residual after stopping its solver timer. The timings show where to investigate, but they do not isolate the cost of validation or extended-precision accumulation. [Moria benchmark results](docs/MORIA_0.14.3.md) · [Benchmark harness](benchmarks/moria_bench.py)

**Recommendation** — Keep the Moria defaults, including the recomputed residual, breakdown detection, symmetry and diagonal checks, and extended-precision CSR accumulation. The result contract is useful to callers, and one well-conditioned matrix is too narrow a basis for changing the numerical default.

**Revisit** — During the 0.18.0 kernel benchmarking work, time setup, SpMV, vector updates, and final verification separately. Include final verification in both end-to-end timings and report it separately as well. For repeated solves with the same immutable CSR matrix, measure whether reusing the symmetry check and Jacobi diagonal helps. Compare a Float64 SpMV prototype with the current kernel on representative SPD matrices, including ill-conditioned and cancellation-heavy cases. Consider adopting the faster kernel if it delivers a reproducible improvement while preserving residual and solution-error tolerances and breakdown reporting. [CPU kernel roadmap](ROADMAP.md#arda-018--high-performance-cpu-execution-and-adaptive-planning-ake-v1-ace-v1)

## 2026-11-24 — Dense Float64 matrix multiplication

**Status** — Accepted

Dense matrix multiplication optimization belongs in 0.18. Establish a reproducible baseline in 0.18.0 for the default and OpenBLAS builds against Eigen and NumPy. In 0.18.1, require a reproducible speedup for the default build at 512 × 512 and 1024 × 1024 while preserving numerical tolerances and applying the existing 10% regression target to the 128 × 128 case. [Roadmap update](https://github.com/Saxermi/Arda/commit/d160a8c97a3a6518b8db267862c64229102b432d)

## 2026-11-24 — Portable reusable dense factorizations

**Status** — Accepted for the 0.15 development checkout

Use partial-pivoted LU for square general systems, lower Cholesky for exactly symmetric SPD matrices, and unpivoted Householder QR for rectangular factors and full-column-rank least squares. Share pivoted LU with the existing vector `numc.solve` API. Keep factors immutable and let callers reuse them across vector or matrix right-hand sides. CholeskyQR and randomized variants warrant investigation for suitable tall matrices after the portable baseline is measured. Their performance claims depend on conditioning, precision and hardware. [LAPACK guide](https://www.netlib.org/lapack/lug/node37.html) · [Recent randomized CholeskyQR analysis](https://arxiv.org/abs/2607.15561) · [Arda methods](research/implemented/linear-algebra.md#reusable-float64-factorizations)

## 2026-11-24 — Guarded tridiagonal and pivoted band solves

**Status** — Accepted for 0.15 development

Use row-normalized Thomas elimination when the tridiagonal coefficients pass an explicit strict row diagonal dominance check. Use compact band storage with partial row pivoting when the caller needs more general diagonals or wider bands. The serial kernels give a portable baseline with workspace proportional to the stored band and held right-hand sides. Parallel algorithms are candidates for later benchmarks. [Contracts and validation](research/implemented/linear-algebra.md#structured-direct-solvers) · [LAPACK band driver](https://www.netlib.org/lapack/explore-html/db/df8/group__gbsv_gaff55317eb3aed2278a85919a488fec07.html) · [Recent parallel band work](https://doi.org/10.1016/j.cam.2025.117254)

## 2026-11-24 — Optional LAPACK SVD and rank cutoff

**Status** — Accepted for 0.15.1 development

Use `DGESVD` as the first rectangular Float64 SVD backend. It provides reduced vectors and a values-only mode with a linear minimum workspace bound. `DGESDD` uses divide and conquer for the vector path and can trade additional workspace for speed. Rank and pseudoinverse use a common relative cutoff. The condition number uses the raw computed singular-value ratio so users can distinguish conditioning from numerical truncation. Mixed-precision preconditioned Jacobi SVD is a candidate when accuracy of small singular values is a workload requirement. Its reported benefits depend on the cost of the higher-precision preconditioner and need independent validation on Arda's target machines. [Arda validation](research/implemented/linear-algebra.md#lapack-reduced-svd) · [DGESVD](https://www.netlib.org/lapack/explore-html/d1/d7f/group__gesvd_gac6bd5d4e645049e49bb70691180abf07.html) · [DGESDD](https://www.netlib.org/lapack/explore-html/df/d22/group__gesdd_ga8941e5ff50de36580dae8940015e9cb0.html) · [Zhou, Tisseur, and Webb 2026](https://arxiv.org/abs/2602.18134v2)

## 2026-11-24 — LAPACK eigenpair representation

**Status** — Accepted for 0.15.1

Share the existing `DSYEV` contract between `calc.eigh` and `linalg.eigh`. Use `DGEEV` and separate real and imaginary tensors for general right eigenpairs. This allows complex results on the current Float64 runtime. Mixed-precision Jacobi methods with relative-gap error bounds merit comparison for symmetric positive definite problems. The general nonsymmetric solver uses the established Hessenberg/QR LAPACK path. [Eigenpair contracts](research/implemented/linear-algebra.md#lapack-eigensolvers) · [Zhou, Tisseur, and Webb 2026](https://arxiv.org/abs/2606.28069)

## 2026-11-24 — Seeded sampling and serial statistics

**Status** — Accepted for 0.15.2

Use explicit PCG32 generators with a versioned seed and stream contract, unbiased integer rejection, Box–Muller normal draws, and Poisson product sampling or transformed rejection by mean. Use sorting for exact linear quantiles, shifted Welford updates for moments and Neumaier compensation for sums. Counter-based streams and pairwise-mergeable moments are candidates for parallel execution. For batch throughput, compare selection-based quantiles and faster normal samplers at matched statistical accuracy. Changing the sampler can change seeded sequences, so tie such a change to an explicit version contract. [Arda methods and measurements](research/implemented/random-and-statistics.md) · [Research on compensated parallel sums](https://doi.org/10.1002/cpe.70886)

## 2026-11-24 — Structured operators and sampled approximation

**Status** — Accepted for 0.15.3

Represent complex scalars with two Float64 components and delegate principal elementary functions to C11 libm. Keep matrix operators compact and share the forward and transpose product interface with dense and sparse inputs. Use Gaussian range finding, reorthogonalized subspace iteration, and the existing optional LAPACK SVD for the projected matrix. A separate stream estimates residual error so callers can judge a chosen rank. Block Krylov is a candidate for tighter spectra when a larger basis fits the memory budget. For objective-only optimization, start with central coordinate differences and seeded random directions, and record objective evaluations. Revisit orthogonal or adaptive directions on high-dimensional objectives after measuring convergence and estimator variance. [Contracts and measurements](research/implemented/structured-computing.md)

## 2026-11-24 — AMDE v1 metadata, call provenance and simplification

**Status** — Accepted by the project owner and locally validated for 0.15.4. [Release validation and overhead measurements](docs/RUMIL_0.15.4.md)

Enable bounded compact user-function MathIR by default; retain `--mathdoc=none` to skip collection. Dynamic calls remain opaque source expressions, not inferred native identities. This preserves static-query non-execution and avoids resolving mutable runtime bindings.

Allow bounded, display-only formal scalar-real identities in level 0 for call-free, external-free expressions: integer additive/multiplicative identity literals, double negation and repeated parameter factors. Levels 1 and 3 preserve source operations; assumptions distinguish the mathematical display from runtime type, domain, overflow and rounding semantics. Do not remove arbitrary operands, cancel denominators, fold numerical operations or change the executable IR. Broader symbolic algebra remains in 0.24.3.

**Revisit** — Measure compilation time, RSS and execution overhead with compact metadata enabled and disabled; expand simplification only with documented assumptions and regression evidence. [Contracts](research/implemented/mathdoc.md#limited-mathematical-simplification-accepted-0154-policy)

## 2026-11-24 — Scalar numerical methods and range-loop documentation

Use libm for established real special functions. Combine the log-Gamma terms analytically for unbalanced Beta arguments to reduce cancellation. Use sign brackets for Brent and safeguarded Newton. The natural cubic spline has a linear-cost tridiagonal setup. Gauss–Kronrod quadrature reuses samples between its two rules and uses a panel budget with explicit failure. Keep the older Simpson routine for uniform fixed grids. [Library contracts and method comparisons](research/implemented/mathematical-library.md)

AMDE models one source loop with a local accumulator and a literal nonzero step. Check that the captured `range` binding resolves to the native callable at query time. Render pure additions and multiplications in closed sum and product notation, and preserve the ordered update in recurrence and source views. The model uses metadata independent of the number of iterations. [Range-loop contract](research/implemented/mathdoc.md#single-range-loops)

## 2026-11-24 — CPU tensor buffers and file access

Share one GC-traced buffer across views. Keep the existing Float64 kernels on the legacy array interface and expose explicit materialization from the typed tensor API. Arbitrary strided views are read-only so overlapping coordinates have unambiguous mutation behavior.

Keep the first disk format contiguous. Map stable files read-only or read explicit flat blocks with `pread` when truncation must be recoverable. Publish complete replacement files by same-directory rename after flushing the file. This allows existing mappings to retain their old inode. [Tensor and storage contracts](research/implemented/typed-tensors.md)

## 2026-11-25 — Budgeted tensor workspace and tile writes

Charge heap-backed tensor payloads and native workspace to one per-VM budget. Report mappings separately so logical file size can grow without changing the heap limit. Keep one idle scratch allocation for equal-size reuse under the budget. Streaming mean and population variance use a single reservation and a shifted Welford accumulator.

Publish tile changes as complete replacement files in 0.16.3. This preserves existing read-only maps and file iterators and keeps the original file available if publication fails. Each edit takes a full file copy and bounded scratch. [Memory and tile contracts](research/implemented/typed-tensors.md#memory-budgets-and-streaming)

## 2026-11-25 — Defer large-file performance benchmarks

**Status** — Deferred until a test machine with suitable SSD space is available. Small automated fixtures cover correctness and budget enforcement. Throughput and peak RSS remain unmeasured for the 20 GB streaming-statistics and 80 GB file-backed reduction targets. [Roadmap validation targets](ROADMAP.md#arda-016--virtual-tensors-and-memory-management-ame-v1)

Plan for about 30 GB of free SSD space for the 20 GB benchmark alone, 100 GB for both read-only benchmarks run one dataset at a time, or 120 GB to retain both datasets. An optional atomic tile-write benchmark on the 80 GB file needs about 180 GB free before creating the dataset, since the original and full temporary replacement coexist. Allow about 200 GB if the 20 GB dataset is also retained. These estimates are in decimal GB and include working headroom.

**Revisit** — Use fully allocated files and record throughput and peak RSS for cold and warm runs. Check output against an independent reference and measure tile writes separately from read-only reductions.

## 2026-11-25 — Low-rank contractions and scientific types

Use structured CP, Tucker and tensor train inner products and bounded direct evaluation when cancellation threatens the result on small shapes. Use deterministic LAPACK sweeps as the reference for TT approximation. Keep randomized rounding and TT-cross for later comparison. [Low-rank tensor contracts](research/implemented/low-rank-tensors.md)

Represent scientific quantities with SI values and separate display-unit metadata. Check dimensions once per operation and reuse the Float64 kernels. Separate absolute temperatures from temperature differences. Keep 64-bit logical dimensions in specifications and assertions while retaining compact indices in live layouts. MathIR displays source subscripts with unresolved shapes and bounds. [Scientific type contracts](research/implemented/scientific-types.md)

## 2026-11-26 — Vilya runtime and language contracts

**Status** — Accepted

- Use the existing typed tensor layout and shared buffers for tensor AD. Keep the optimized numerical kernels and retire redundant public names where operations have the same contract. Put mutation versions on shared buffers so writes through an owner or an alias invalidate a saved value.
- Extend `ad` to dense Float64 tensors first. Accumulate contributions within a reverse sweep. Each successful backward call replaces the gradients it visits. Publish gradients only after a successful sweep. Charge gradient payloads against the tensor memory budget and keep MathIR separate from runtime tracing.
- Use IEEE results for ordinary real floating-point operations and reject nonfinite values in differentiation. Keep checked integer arithmetic. Require an explicit scalar condition for tensors and tracked values.
- Use maps with named fields for caught errors and iterative solver reports. Migrate in-tree examples and callers directly when an interface changes. Present both English and Elvish-inspired spellings in the main tutorial.
- Make `range` lazy and make materialization explicit with `list`. Give the standard library an explicit import spelling and resolve bare standard names consistently. Keep quoted paths for local modules.

## 2026-11-26 — Derivative queries and fixed CSR patterns

**Status** — Accepted for the 0.17.1 development branch

Use the executed tape for seeded VJPs and JVPs. Treat the selected node as independent for partial derivatives. Queries leave published gradients intact. Compute a full Jacobian along the smaller basis and a scalar-output Hessian by differentiating reverse accumulation. Reuse scratch buffers between basis sweeps. Dense results follow the existing rank and heap limits.

Let `zero_grad` release the stored gradient and `detach` expose a shared primal without graph edges. Scope `no_grad` to a callable and restore the caller's recording state after errors. Keep CSR offsets and columns immutable. Differentiate an explicit vector of stored coefficients in CSR order, including a coefficient whose current value is zero. [API and evidence](docs/VILYA_RUNTIME.md#gradient-queries-and-sparse-matvec)

## 2026-11-26 — Retained gradients and elementwise checkpoint replay

**Status** — Adopted for the 0.17.2 development implementation and open to owner revision

Use selected-gradient backward as an opt-in mode. Reuse one private gradient buffer when the byte count matches. Allow explicit consumption of the output's history after publishing successfully. This preserves existing callers and makes release visible. It requires a retain list and can leave shared history owned by other nodes. An automatic policy could require fewer flags and release more memory. It would change immediate access to intermediate gradients or repeated backward behavior and needs owner approval.

Interpret `samples` as the weight of a batch-mean gradient. The published result is the full weighted mean, including unequal batch sizes. Callers must know the sample count and clear an unweighted gradient before mixing conventions. Accumulating raw sums would support custom normalization and weighting, with additional bookkeeping and a separate division step for callers.

Pack pure dense elementwise operations between one or two explicit boundary nodes. Replay their numerical recipe while retaining the already sampled random values. This makes side effects and generator state independent of recomputation. It limits checkpoint coverage to supported operations and adds compute time. Callback replay would cover more workloads and could save and restore RNG state, with stronger requirements for effect tracking, generator ownership and error recovery. Broader replay needs owner approval. [Contracts and measurements](docs/VILYA_RUNTIME.md#memory-efficient-backward-and-checkpoints)

## 2026-11-26 — Explicit activation offloading with bounded reads

**Status** — Adopted for the 0.17.3 development implementation and open to owner revision

Use an explicit disk quota and let callers name the dense Float64 intermediates to spill. This makes placement auditable and lets applications choose activations or checkpoint boundaries according to their workloads. Callers have to select and rebind those intermediates. A graph planner could choose placements automatically and reduce that work, at the cost of liveness and I/O estimates and new scheduling behavior.

Use immutable snapshots in immediately unlinked files. Mapping the snapshot preserves the ordinary tensor interfaces for forward reads, while chunked reads bound derivative workspace. Forward page-cache residency depends on the OS, and strided access can reread chunks. Reloading each whole activation would simplify read management and may help random access. It would make derivative workspace proportional to the largest reloaded tensor. [Runtime contract](docs/VILYA_RUNTIME.md#activation-offloading)

## 2026-11-26 — Local sensitivity products and factored covariance

**Status** — Adopted for the 0.17.4 development implementation and open to owner revision

Evaluate numerical sensitivity on a concrete tape and keep formal derivative TeX in MathIR. Execution captures the current arguments and control flow. Symbolic output works independently for a bounded subset under real differentiability assumptions. A shared symbolic graph could expose more numerical internals for explanation, at the cost of preserving effects, closure bindings, tensor shapes and dynamic dispatch in the symbolic representation.

Use seeded products and allow independent standard deviations or a supplied covariance factor. This bounds memory and lets a rectangular factor express rank-deficient covariance directly. The caller prepares a factor for general correlated inputs. A dense covariance overload could accept the original matrix and factor it internally for convenience. It would require quadratic storage, factorization work, and an explicit policy for symmetry, small negative eigenvalues and singular inputs. [Runtime contracts](docs/VILYA_RUNTIME.md#sensitivity-and-uncertainty)

## 2026-11-26 — Draft ownership for distributed training

**Status** — Proposal for owner review before any distributed implementation

Use stable logical parameter IDs and aggregate local gradient sums with exact sample counts. Start the design with replicated parameters and optimizer state because this gives each rank local reads and a straightforward comparison with serial training. Each rank pays the full model and optimizer memory cost. Sharded ownership would lower those memory costs and require an explicit map from parameters to ranks, remote reads and coordinated restart. The proposal leaves ownership granularity and the eventual distributed API open. [Draft contract and acceptance cases](research/planned/computing-systems.md#draft-distributed-parameter-and-gradient-ownership-contract)

## 2026-11-26 — Register blocking with separate multiply and add by default

**Status** — Implemented for 0.18.1 and open to owner revision

Use register tiles over the existing row-major Float64 inputs. This reuses right-hand values across rows without an additional packed matrix or tensor workspace. Keeping each dot product's order and leaving contraction disabled preserves the default rounding behavior. Packing panels would improve locality for more shapes and give larger microkernels predictable access. Packing also needs extra storage, data movement and budget checks.

Expose AVX2 FMA and GNU libmvec as explicit choices. They can improve throughput, and vector providers and fused arithmetic can differ in the last bits. Selecting them automatically would broaden their speed benefits and change the default numerical behavior. [Kernel contracts](research/implemented/transforms-and-kernels.md#0181-register-blocked-matrix-multiplication)

## 2026-11-26 — Optional OpenMP for coarse native CPU work

**Status** — Implemented for 0.18.2 and open to owner revision

Use compiler-managed OpenMP teams for large packed GEMM and AXPY. A per-VM setting defaults to one thread. Static output partitions preserve per-element arithmetic order and keep VM state and error handling on the caller thread. The runtime can reuse workers, and the implementation stays small. OpenMP adds a build dependency and leaves worker placement and some scheduling behavior to its provider.

A native pool could give Arda direct control of worker lifetime, CPU placement and shutdown. It would require new synchronization, lifecycle management and error tests. Use the linked provider's threading for CBLAS builds to avoid nested Arda and BLAS teams. [Thread controls and measurements](research/implemented/transforms-and-kernels.md#0182-controlled-cpu-parallelism)

## 2026-11-26 — Explicit symmetric Q4 and Q8, with widened arithmetic

**Status** — Implemented for 0.18.3 and open to owner revision

Use immutable weight snapshots with symmetric 32-value row blocks and a Float32 scale. This keeps storage predictable and makes zero easy to represent. Uniform per-block rounding can lose small coefficients near outliers. Asymmetric blocks could use the code range more effectively for skewed inputs, while adding zero-point metadata and arithmetic. Calibrated scales could improve model quality and require representative data and a calibration pass.

Decode one block at a time and multiply Float64 activations. This preserves the caller's activation precision and bounds scratch. Integer products with quantized activations could improve throughput for larger batches. They would introduce activation quantization error and require scale management and overflow analysis. The separate Float16/BFloat16 path widens into Float32 and gives callers explicit control over that trade-off. [Contracts and evidence](research/implemented/quantization.md)

## 2026-11-26 — Explicit fusion, calibrated plans and CPU placement

**Status** — Implemented for 0.18.4–0.18.6 and open to owner revision

Keep fusion explicit and round each Float64 operation in expression order. This reduces full
tensor materialization with predictable numerics. Callers must opt in and select one of the
supported regions. A compiler pass could recognize more expressions and require fewer source
changes. It would need dependency, aliasing and exception-order checks before applying a rewrite.

Use a bounded, per-VM search for ACE and report measured medians separately from the lower-bound
cost model. Cached measurements keep normal executions cheap but can age as machine load changes.
Always-on adaptive tuning could respond to load and locality changes. It would also add timing
variance and work to ordinary executions.

Keep prefetch and CPU pinning opt-in. One POSIX worker makes prefetch workspace and lifetime
predictable. An asynchronous I/O backend could overlap more requests but brings extra platform
and queue-management costs. Keep caller affinity and OpenMP worker affinity explicit. An
Arda-managed NUMA scheduler could put work and pages on chosen nodes directly, with added
worker lifecycle and memory-placement complexity. Cold SSD and multi-node NUMA data are
needed before revisiting these defaults. [Contracts and measurements](research/implemented/cpu-compute.md)

## 2026-11-27 — Aulë solver contracts, transfers and verification

**Status** — Implemented for 0.19.0–0.19.4 and open to owner revision

Use one additive `solver` interface over the existing native operator representations
and recompute the final residual. This keeps old calling conventions and makes stop
reasons comparable. It adds a second entry point and an extra operator pass. A direct
migration could reduce API surface, but would require changing existing programs.
Synchronous user-defined operators would extend coverage, with extra rooting, error
unwinding and VM-call costs. They remain an optional extension.

Start with bounded Krylov bases and caller-selected methods and preconditioners. This
keeps storage and assumptions visible. Automatic method selection can save choices when
operators have verified properties, while an incorrect classification can invalidate
a recurrence or waste work. Scope adaptive precision to explicit `solver.refine`.
Float32 factors can make corrections cheap, but the method may stagnate or require a
full Float64 factorization. An always-Float64 path avoids fallback handling and gives
up the lower-precision factorization.

Use rediscretized geometric V-cycles with linear transfer and semicoarsen strong
directions. The matrix-free stencil keeps storage bounded on regular grids. General
Galerkin or algebraic multigrid could serve more operators and variable coefficients,
with higher setup, storage and testing costs. Keep the known CG and SciPy paths as baseline
comparators. [Algorithms and local validation](research/implemented/aule-solvers.md)

## 2026-11-27 — Retire the parallel iterative-solver API

**Status** — API migration approved by the owner

Use `solver` for iterative solves and solution verification, and `linop` for operator
construction and application. Remove the duplicate entries and their private sparse workspace
type. The old reusable workspace avoided allocations across solves. The common solver instead
budgets transient scratch per call and uses tensor memory accounting. A compatibility layer
would preserve the old signatures and accounting contract alongside the new one.

Route least-squares examples through LSQR. CGLS was a separate recurrence for the same
least-squares problem. The current result preserves both data and normal residuals. Use
the existing specialized stencil for up to three axes and a general matrix-free stencil
for higher ranks. This keeps the four- and eight-dimensional examples runnable. Generalizing
the Multigrid hierarchy would add variable-rank transfer kernels and needs separate validation.
[API migration](research/implemented/aule-solvers.md#solver-api-migration)

## 2026-11-27 — Initial Ulmo output, implicit stepping and grid contracts

**Status** — Implemented for 0.20.0–0.20.2 and open to owner revision

Treat RK45 sampling and trajectory retention as separate options. Fixed output times
preserve the integration steps, while retained dense output trades memory for later
queries. A synchronous stream avoids keeping all snapshots. A forced-step approach
would simplify interpolation at fixed outputs but could add many steps and make the
integration depend on the sampling schedule. Checkpoints are in-memory snapshots at
segment boundaries. A persistent format needs versioning and I/O failure handling.

Start implicit integration with fixed-step Euler, BDF2 and Radau IIA order three.
Newton uses a dense residual Jacobian and existing LU or GMRES. This makes the first
implementations easier to verify and supports small stiff systems. Adaptive
higher-order methods or matrix-free Newton–Krylov would reduce work or storage for
some problems, with changes to step selection, preconditioning and failure recovery.

Use uniform Cartesian stencils with explicit homogeneous boundary conventions and
stability checks. Upwind fluxes conserve mass on closed or periodic grids but add
numerical diffusion. Higher-order limiters could sharpen transport and would require
additional stability and monotonicity tests. The Poisson wrapper applies an explicit
zero-mean gauge on the compatible constant-nullspace cases.
[Contracts and measurements](research/implemented/ulmo-simulation.md)

## 2026-11-27 — P1 transfer and fixed-step simulation derivatives

**Status** — Implemented for 0.20.3–0.20.4 and open to owner revision

Use conforming midpoint subdivision for segments and triangles. The coarse P1
space is contained in the fine space, so midpoint interpolation preserves the
field and its integral to roundoff. Local closure also splits neighbors of marked
cells. Propagating repeated partial splits can reduce element quality. Newest-vertex
bisection would give a stronger basis for shape-regularity and adaptive complexity
analysis at the cost of compatible edge labels and a refinement hierarchy. A
general remesher could optimize shape or remove nodes. Transfer in that case would
need a conservative projection and an overlap integration or mass solve.

Use continuous P1 pressure and cellwise velocity recovery for experimental steady
Darcy flow. It reuses the scalar diffusion solver and is exact for a constant
mobility and affine pressure. Cellwise recovered velocities can have unequal normal
fluxes across a face. Mixed Raviart–Thomas FEM would represent a locally conservative
flux and would need extra face degrees of freedom and a mixed-system solver.

Differentiate the selected discrete RK4 and Cartesian heat steps on a fixed time
schedule. Reverse replay stores block boundaries and rebuilds one block at a time.
This reproduces the numerical trajectory and gives an explicit bound on retained
checkpoint/replay states. Replay costs extra primal steps and requires a deterministic
RHS. Multistage checkpoint scheduling can spend a given memory budget more efficiently,
at the cost of stage-specific state management. Differentiating adaptive stepping,
implicit solves or events would require contracts for step selection, linear solves
and event derivatives. A continuous adjoint is also viable for smooth models and can
use a separate integrator. Its gradient approximates the continuous problem and can
differ from the derivative of the numerical trajectory.

[Methods, API and validation](research/implemented/ulmo-simulation.md)

## 2026-11-27 — Alternatives for Ulmo refinement, flow and reverse replay

**Status** — Owner requested the three alternatives and a comparison. Implemented
as opt-in choices, with the original defaults available for the same problems.

Newest-vertex bisection stores immutable parent and generation records, keeps
the newest vertex on each leaf and closes the selected edges across adjacent
triangles. It avoids the small angles observed in repeated partial midpoint
subdivision on the benchmark grid. Closure can add triangles and retaining the
tree uses memory. The existing midpoint path remains a compact option, and
uniform midpoint subdivision does not exhibit the local benchmark's small-angle
failure.

The mixed triangular Darcy solver uses RT0 integrated edge flux and P0 cell
pressure. It enforces the element balance and represents each internal edge
flux once. Diagonally scaled MINRES reuses the sparse Krylov solver. The system
has more unknowns and costs more than the P1 pressure solve followed by a
gradient. Hybridization or an equivalent nonconforming pressure solve followed
by flux reconstruction could reduce that cost and would require a separate
assembly and reconstruction path.

The stage-aware RK4 schedule holds a budgeted tail of differentiated steps
during replay. It reuses each retained four-stage tape in the reverse sweep
and cuts RHS invocations. The retained graphs increase tensor memory and GC
work. The block schedule remains the default. A stage-aware dynamic program
with model-specific checkpoint byte costs could pick better retention points
and would add scheduler and graph-memory accounting complexity.

[Contracts and direct measurements](research/implemented/ulmo-simulation.md#alternative-ulmo-methods)

## 2026-11-27 — Resource-scoped tuning and Krylov audit fixes

Filter ACE candidates by the live output and scratch budget before tuning.
Reuse measurements only with the same eligible choices, actual stable teams
and known CPU placement. This preserves useful entries when returning to an
earlier mask or budget. Timing reuse on multi-node systems would require a
placement policy or measurements associated with particular allocations.

Restart GMRES after a productive near-invariant cycle using the freshly
computed residual. This recovers correctable roundoff without adding an
unbounded retry policy. Keep the public tolerance tied to verified residuals.
Borrow packed right-hand sides and reuse transient CG vectors inside the
synchronous solver. The copy path stays necessary for signed-stride inputs.
For conditioning, keep the bounded dense path and support exact diagonal
ratios. Large sparse inverse-norm estimates would need a separate contract
for reliable transpose solves.
[Audit](research/implemented/ace-aule-audit.md)

## 2026-11-27 — Ulmo experiment scheduling, restart and domain contracts

Run sweep callbacks on the current VM in input order and stream each row
synchronously. This gives a bounded active case count while existing kernels
keep their own thread controls. An explicit LU, Cholesky or QR factor is passed
through unchanged. Parallel or isolated workers would need a callback and
object transfer contract, deterministic output ordering and shared resource
accounting.

Publish each checkpoint as one binary record with a solver identifier and
validated state and metadata. Reusing the tensor writer's atomic publication
keeps state and metadata together and preserves Float64 values. This format
covers the RK45 and heat contracts. General serialization of VM objects or
arbitrary callbacks would require an explicit integrity and compatibility
model. Heat copies the state only on request so a later mutation of the
public result cannot change that snapshot.

Use one axis of contiguous slabs, with packed external faces and the existing
stencil. This adds a local contract for testing future exchanges while keeping
the boundary discretization identical. Multi-axis blocks and MPI transport can
build on the same face ordering once a workload warrants their complexity.

Run the implementation gate on the cloud machine for 0.20.5.
[Experiment contracts](research/implemented/ulmo-simulation.md#0205-experiments-and-domains)

## 2026-11-27 — Ulmo hardware validation before Arda 1.0

Complete 0.20.6 with a clean source archive, cloud validation and measured
comparisons. Record Ulmo's physical 8 GB laptop check in the 0.28.2 hardware
matrix and run it on the final 1.0 release candidate alongside the full test
matrix. This ties the measurements to the actual 1.0 source. [Roadmap](ROADMAP.md#physische-laptop-tests-vor-10)

## 2026-11-27 — Bounded experiment records and scientific reports

Use a typed, versioned manifest with a one-mebibyte maximum record size,
atomic publication and a SHA-256 digest. This preserves Int64 and Float64
values through a reload and lets one check an input or checkpoint separately.
Binary records require an Arda reader. A text manifest would be easier to edit
and inspect with other tools, with additional rules needed for numeric
round-trips and which exact bytes the digest covers. Keep reading legacy solver
checkpoints. Writing only the checksummed layout makes new checkpoint corruption
detectable at the cost of hashing every state byte. A separate digest file would
leave older readers usable but require coordination of two publications.

Use the same static AMDE description in four report renderers. Keep declared
units, verification and optional trace separate. Passing already collected
measurements keeps export independent of execution. An execution wrapper could
automate collection and bind measurements to one invocation, with new contracts
for callbacks, failures, trace memory and result lifetime.

Run feasible cloud validation for every milestone. Collect owner-dependent
hardware and manual tests in the final pre-1.0 acceptance matrix.
[Contracts and cloud acceptance](research/implemented/beyond-ram.md#0214--experiment-manifests-and-amde-reports)

## 2026-11-27 — Palantír syntax and iterator lifetime

Use immutable tuples and sets. The set keeps first-insertion order for
iteration and hashes the same values that Arda compares equal. This makes
iteration reproducible and lets tuples and sets serve as stable set elements.
Mutable sets would enable in-place updates and would need mutation and
iterator invalidation rules.

Use `f(parameter: expression)` for named arguments. Arda already accepts
assignment expressions in calls. The colon syntax leaves those expressions
usable and differs from the more familiar equals-sign spelling. Adopting the
latter would need a migration rule. Type names describe public signatures.
A type checker or enforced argument contract would need separate rules for
conversion, shape and interoperability.

Generators keep one suspended continuation. Closing it frees its state.
Context managers run their user-defined exit on language-level scope exits.
The first implementation rejects yielding inside a held context. Supporting
that case would require an explicit unwinding protocol for close and
abandonment, especially where a suspended context owns a native resource.
[Language contracts](docs/PALANTIR_RUNTIME.md#0220-language-contracts)

## 2026-11-27 — Palantír VM slots, method dispatch and limits

Keep ordinary local bindings in compiler-assigned operand-stack slots when
the function cannot create a capturing closure. Functions that can capture
keep the heap environment. This removes repeated allocation and name
resolution in common cases. Per-binding capture analysis could extend
slot allocation to more functions at the cost of additional closure and
unwind state.

Resolve direct methods before argument evaluation and carry the receiver
alongside the callee. Table layout stamps validate the cached lookup while
the current field value remains authoritative. A class-only method cache
would be simpler and would need additional checks for instance overrides.

Measure the atomic sweep before changing its scheduling. Incremental
reclamation could reduce the longest pause on larger heaps and would need
a separate reclamation phase with explicit rules for resource release.
Execution budgets apply at VM instruction boundaries. Finer-grained
cancellation in numerical kernels would require cooperative checks in
each implementation and its external backend contracts.
[VM profiling and validation](docs/PALANTIR_RUNTIME.md#profiling-and-validation)

## 2026-11-27 — Store captured bindings independently of other locals

Track capture on each lexical binding. A function can use stack slots and
retain selected bindings in heap environments at the same time. Nested
functions still share mutable bindings. A closure can read an outer value
before a declaration and the newly declared value afterward, so the compiler
keeps both reachable bindings when necessary. Bytecode lowering resolves
storage after the declarations and nested functions are known, then
relocates jumps when unused scope instructions are removed.

This keeps unrelated stack data out of the closure's lifetime and avoids
allocating environments in scopes that contain no captured bindings. Closures
sharing the same environment can still retain one another's captured bindings.
An explicit array of shared cells for each closure could narrow retention
further and enable indexed capture access. That would also need a representation
for lookup before a later declaration becomes active and separate lifetime
handling for those cells.
[Runtime contract and measurements](docs/PALANTIR_RUNTIME.md#per-binding-capture-analysis)

## 2026-11-28 — Exact lazy graphs, explicit budgeting and bounded introspection

Use explicit Float64 graphs over versioned buffers. Alias writes invalidate
affected graphs. This keeps graph creation cheap and preserves the eager
default. Invalidation means callers must rebuild input nodes after writing.
Taking immutable snapshots would let planned work survive writes and would
consume extra copy time and memory. A future API could offer an explicit
snapshot policy for callers who need that property.

Reuse scratch after each node's last consumer, tile the general evaluator and
fuse two specific patterns with their original arithmetic order. Users can
force a reference schedule for diagnosis. This keeps the implementation
portable and workspace predictable. General fusion could remove more passes
and would need a larger compiler transformation and numerical validation
surface. Faster reassociated reductions, contraction and approximate kernels
would need separate numerical contracts.

Keep the selected plan stable and expose the estimates and observed run
separately. A second budget check can reject a reusable plan. Adaptive retry
could select a smaller tile when conditions change and would need to expose
the actual plan and preserve failure ordering and output publication. Rate
calibration is explicit so published timing estimates can be reproduced.

Expose runtime contract checks and retain a bounded static cost summary.
Unknown paths stay unknown. This keeps inspection side-effect-free and lets a
caller give interval and recursion assumptions. It limits coverage to a
small analyzable subset. Path-sensitive analysis or dedicated contract
syntax could extend that subset and would require more compiler state,
semantics for custom predicates and cost limits for the analyzer.
[Execution and analysis contracts](docs/PALANTIR_ACE.md)

## 2026-11-28 — Versioned host ABI and bounded scientific data exchange

Expose opaque C handles and typed read-only leases. This makes the runtime
representation private and lets a host keep data alive through GC. Callers
must release the leases before closing the VM. An always-copy API would be
simpler to own and would pay input or output copy costs on every exchange.
The Python adapter borrows compatible immutable external arrays and
converts SciPy's signed indices. Adding an alternate CSR index layout could
avoid index conversions in compatible cases and would require auditing
every sparse algorithm that uses the existing layouts.

Make foreign binding a host privilege with explicit, fixed scalar signatures.
This gives an embedder a small reviewed capability surface and excludes
arbitrary pointer or callback arguments. Supporting pointer and callback
signatures would enable more native libraries and would need separate
ownership, lifetime and reentry rules. Full recovery from process-level
allocation failure would require changes to allocator and unwind contracts
across the runtime. Use structured VM limits and errors at the current
embedding boundary.

Validate GGUF and SafeTensors catalogs in the portable runtime and copy
only the selected scalar tensor. This keeps the runtime independent of an
inference backend and lets it validate the byte ranges before materializing
data. A mapped or GGML-backed reader could handle larger weights and
quantized encodings. It would need a mapping lifetime and mutation
contract or an explicitly optional backend and separate numerical tests.
[Interoperability contracts](docs/EARENDIL_INTEROP.md)

## 2026-11-28 — Explicit MPI ownership and versioned mathematical descriptions

The standalone script owns an explicitly initialized MPI session.
Each pending request roots its buffer and communicator. Nonblocking sends
copy their input once, so user writes through aliases can continue while
MPI owns the private copy. Borrowing the original buffer could save that
copy and would require a write exclusion rule that covers every alias.
Collective validation checks the shared shape, operation and local budget
before transferring the result. Direct MPI calls would save the preflight
communication and would leave mismatched calls to the provider's behavior.

Render MathML from structured MathIR and authored native entries. Keep
host-provided descriptions as versioned text and leave unknown provider
internals unavailable. A TeX conversion library could cover more of the
existing registry and would add a dependency and require separate checks
for unsupported constructs and source associativity.
[MPI and metadata contracts](docs/EARENDIL_INTEROP.md#0233-mpi-foundations)

## 2026-11-30 — Cycle 001 numerical and ownership corrections

Use compensated explicit transpose products and carry two residual
components through the least-squares normal check. A rounding bound governs
stop certification. The CSR path spends per-column workspace to keep
linear passes over the stored rows. A transposed sparse representation
would allow independent column reductions and would add conversion time
and a full sparse storage copy. Recurrence estimates trigger candidate
checks and the final result always recomputes the stopping measurements.
Matrix-free stationarity needs an explicit operator error contract to use
the same certification.
[Operator and solver contract](research/implemented/aule-solvers.md)

Retain the spectral metric under DEC-003. Exact power-of-two scaling
preserves the common real/imaginary vector scale and the original norm
metadata. Evaluate the residual without narrowing differences into
Float64 temporarily. Range-extended operator products would cover more
factor and mixed-scale cases and need wider scratch and changes across
operator implementations.
[Spectral verification](research/implemented/aule-solvers.md#0194-verification-trace-and-execution-contracts)

Use a shared centered, dynamically scaled moments recurrence for
Float64 dispersion. It supports one-pass streams and constant workspace.
A shifted two-pass reduction is a useful in-memory reference and would
require rereading a file to use the same algorithm for streams. Use
per-component extended exponents in inverse FFT butterflies only when
the usual transform has insufficient headroom. Global prescaling is
cheaper and can lose representable subnormal results in mixed-scale
transforms. The extended path spends one additional bounded linear buffer.
[Dispersion](research/implemented/mathematical-library.md#distributions-and-dispersion) · [Inverse transforms](research/implemented/transforms-and-kernels.md#radix-2-fft-and-ifft)

Publish host tensor and CSR objects only after all storage and GC queue
capacity are available. This preserves transactional ownership of a
borrowed buffer and lets the host recover with a status. A general
fallible allocator would cover more ABI and runtime operations and
requires consistent unwind and recovery rules throughout the VM.
For synchronous direct linear algebra, reuse the existing private-buffer
cleanup before a language error unwinds.
[Host status contract](docs/EARENDIL_INTEROP.md#0230-c-embedding)

Batch file CSR reads and writes and devote two segments to the vector
cache at the existing workspace limit. The stream keeps original row and
column order. This favors short rows that share a few vector regions.
A larger cache could improve wider scatter and would need an agreed
budget and locality contract.
[File computation](research/implemented/beyond-ram.md#0212--file-computation)

The owner approved a new VM for an aborted import, an explicit project
working directory, the word-negation migration and deferred physical
MPI qualification. The decision register records the exact dispositions
and the public contract choices held for inventory review.
[Cycle 001 owner dispositions](docs/reviews/DECISION_REGISTER.md#owner-dispositions-after-cycle-001)

### Cycle 001 Float64 machine text

DEC-002 uses explicit `text.format_float64` and `text.parse_float64` APIs.
The implementation uses C decimal conversion at binary64 round-trip
precision and a checked ASCII grammar. The conversion retains legacy display
behavior and preserves the host's numeric locale and floating-point environment.
Shortest-round-trip formatting could produce smaller output. It would need a
different conversion implementation and its own boundary-case validation.
[Machine text contract](docs/PALANTIR_RUNTIME.md#float64-machine-text)


## Cycle 001 spectral diagnostics and verification receipts

Use an opt-in operator-scaled criterion alongside the established
product-relative metric. Explicit matrices use a Frobenius upper bound to
avoid a spectral factorization, and known symmetric grid operators use a
row-sum bound. A tighter spectral estimate would cost additional operator
applications and would need its own reliability contract. The two metrics
give complementary evidence near a nullspace. The result identifies which
criterion determined the verdict.

An explicit verifier issues a read-only receipt after recomputing the
residual. In MPI this costs a halo exchange and global reductions. MathDoc
labels legacy caller-supplied data separately and consumes live receipts
without a manual adapter. Replacing the established report outright would
require callers to migrate existing uses of its fields and criterion.
[Verification contract](research/implemented/aule-solvers.md#cycle-001-normwise-verification-and-receipts)


## Cycle 001 packed execution and replay evidence

Use a versioned replay artifact alongside the input receipt. It carries
the current executable hash where available, build features, declared
backend settings and a recomputed numerical receipt. A separate comparison
can check the same scientific criterion across distinct build identities.
Adding an optional section to the old manifest would combine transport
into one artifact and require more compatibility rules around the
input-only format. The replay API costs one executable hash and a separate
verification call. It leaves unknown provider-library and worker evidence
visible without guessing from requested settings.
[Replay contract](docs/IMLADRIS_TOOLS.md#versioned-scientific-replay-records)

## Cycle 002 numerical verification and recurrence

Explicit verification accumulates a two-component product and defect
before rounding to a public value. A bounded calculation can refuse a
result with cancellation even when its displayed estimate is zero.
Structured products carry a bound for their underlying computation.
CSR transpose certification costs one expansion per output column.
Exact accumulation for all operators would give stronger results and
would require larger workspaces or specialized structured kernels.
Numerical replay of an archived record now requires the residual bound
in addition to the verified flag. Its existing input and identity checks
remain available for older records.

Packed NumC least squares screens a faster recurrence transpose with a
magnitude bound. An untraced periodic check can rule out both residual
criteria from component bounds. A successful packed stop can use extended
precision when a narrow error interval certifies it. Tracing and uncertain
cases use the two-component recomputation. This keeps the measured
workload within the performance target without increasing solver workspace.
Independent re-review of the measurements and numerical controls is pending.

## Cycle 003 solver certification, CSR differentiation and ownership

Certify primal convergence when the recurrence proposes a stop and
recompute at final reporting when no certificate is available. Use the
same residual defect arithmetic as verification for difficult cases.
For ordinary explicit products, a conservative interval can establish
or rule out convergence using existing solver buffers. A final-only
check would catch false success while discarding useful restart
opportunities. Full compensated recomputation on every check uses more
time on the measured dense solves. Structured least-squares reports
continue to expose a normal-residual estimate without certifying
stationarity. [Solver contracts](research/implemented/aule-solvers.md)

Use one compensated accumulator per input column for a supported CSR
reverse contraction. The tensor budget admits this temporary together
with the derivative work vectors. This reuses direct transpose arithmetic
while preserving sparse structure and explicit coefficient gradients.
Compensating the entire tape would also cover cancellation between
distinct nodes and would change gradient storage more broadly.
[Derivative work and storage](research/implemented/optimization-and-ad.md#derivative-queries)

Scope sparse product cleanup to unpublished native buffers of synchronous
SpMV and SpMM calls. Waiting for collection makes same-budget retries
depend on allocation timing. A general VM transaction would broaden the
ownership and callback rules beyond this product path.
[Sparse ownership](research/implemented/sparse-matrices.md#sparse-algebra)
[Operator and solver contracts](research/implemented/aule-solvers.md)

Retained backward uses one native buffer checkpoint for its entire
unpublished sweep. The CSR contraction preserves that checkpoint when
it allocates its own scratch. The collector keeps the checkpoint valid
through forced collection on error. This covers failures after several
adjoints have been staged and keeps the existing live-buffer admission
and reuse strategy. Simulating the sweep in a preflight could predict
budget rejection and would still need cleanup for an error during the
sweep. [Retained backward contract](docs/VILYA_RUNTIME.md#memory-efficient-backward-and-checkpoints)

## Arda 1.0 review contracts

The maintainer selected versioned, opt-in linear replay binding (ARCH-0003),
the existing packed-vector planner scope with fail-closed verification
(ARCH-0005), the reviewed ELF allowlist (FREEZE-0001), and scoped CPU
backend parity with actual-or-unknown worker telemetry (FREEZE-0002).
The ABI inventory counts 35 public function names and the ARDA_1 version
node. The public header and optional FFI entry remain at ABI 1.
[Operator and backend scope](docs/reviews/STABLE_API_0.29.md#frozen-operator-and-cpu-backend-scope)
and [replay semantics](docs/IMLADRIS_TOOLS.md#bound-linear-replay-schema-2).
