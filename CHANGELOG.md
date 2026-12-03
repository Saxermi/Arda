# Changelog

All notable changes to Arda are recorded here. Planned features are documented in [ROADMAP.md](ROADMAP.md), not listed as implemented.

## 1.0.0

Arda 1.0.0 defines the supported language, numerical API, file formats, and
C ABI 1 in the [stable API inventory](docs/reviews/STABLE_API_0.29.md).
Read the [release gate](docs/reviews/RELEASE_GATE.md) for qualification scope
and the [validation report](docs/reviews/evidence/results/release-validation.md)
for measurements on prior revisions. Refresh version-bound experiment
manifests and replay references when upgrading.

- Add runnable English quickstart examples for heat diffusion and MathDoc, with a CPU Poisson PINN linked from the README.

- Add opt-in schema-2 linear replay receipts, freeze the reviewed ELF exports, and document planner and CPU backend contracts.

- Release staged retained-backward buffers before reporting a budget or sweep failure.
- Require a bounded residual for Krylov, mixed refinement, multigrid and distributed PCG convergence.
- Compensate reverse CSR contractions and release failed sparse product buffers before exception handlers run.
- Enclose checked residuals for native local and MPI verification, and require bounded numerical evidence in replay.
- Normalize the least-squares startup vector before narrowing and use a bounded faster transpose for eligible packed recurrence steps.
- Evict idle tensor workspace before allocating payload and keep asymmetric MPI halo buffers distinct.
- Recover the DC mean of wide inverse FFTs where the compensated sum can establish it, and specify signed infinity for final binary64 output overflow.
- Decode decimal source literals using nearest-even while restoring the embedding thread's floating-point environment.
- Bind locked package editor information to approved source bytes and add a reproducible portable build option.

- Add explicit Float64 machine text formatting and typed parsing with locale-independent round trips.

- Batch file CSR reads and writes and cache two vector blocks within the existing workspace limit.

- Resolve standard imports before local files in editor definitions and scientific hover.

- Install the relocatable executable, tools, Python adapter and C embedding libraries as one prefix.

- Add an explicit working directory for project runs and debugging.

- Give word `not` Boolean precedence, retain tight `!` and diagnose unparenthesized comparison chains.

- Release unpublished LU and direct linear algebra buffers immediately on failure.

- Return recoverable C ABI allocation errors for tensor import, clone, borrow and CSR copy.

- Keep numeric source tokens, conversions and serialized decimal points independent of the host locale.

- Avoid intermediate overflow in both inverse FFT entry points.

- Share range-safe centered moments across dense, online and real file streaming statistics.

- Keep eigenpair verification and verified export reliable when rescaling the candidate vector.

- Correct explicit Float64 and CSR transpose accumulation and LSQR/LSMR convergence checks under cancellation.

- Record fresh-source Mandos cloud acceptance and independent Julia and PETSc numerical comparisons. [Cloud acceptance](docs/MANDOS_ACCEPTANCE.md)

- Add Mandos performance comparisons, six local pilot rehearsals, independent AMDE checks and opt-in MPI PCG verification with per-rank profiles. [Cloud acceptance](docs/MANDOS_ACCEPTANCE.md)
- Start the Mandos platform and numerical audit with local seeded input tests, threaded workloads and full-precision binary numerical references. [Mandos validation](docs/MANDOS_VALIDATION.md)

- Run standalone sources directly in C and expose in-process static frontend services to the editor and notebook tools.
- Reuse checked, content-addressed package snapshots with cache repair and explicit cleanup.
- Track debug binding names and bytecode lifetimes while preserving stack slots for uncaptured locals. [Developer tools](docs/IMLADRIS_TOOLS.md)

## 0.27.4 — Scientific documentation and reproduction (development)

- Show static LaTeX and MathML, declared units, assumptions, cost bounds and plans in the CLI, LSP hover and Jupyter documentation cells.
- Add opt-in residual verification to scientific reports and checksummed input manifests with explicit path approval and version checks.
- Add rank-local MPI and Linux NUMA profiling, printable Slurm job templates and explicitly selected English and Elvish formatter modes. Require ASCII bare module names. [Scientific developer tools](docs/IMLADRIS_TOOLS.md#0274--scientific-documentation-and-reproduction)

## 0.27.3 — Process profiling and plan inspection (development)

- Report per-process CPU, wall time, peak RSS, managed memory, tensor memory and Linux I/O. Add repeated CLI benchmarks and report files.
- Export compute and lazy graph plans as JSON, render DAGs as DOT, and report output, workspace and available bytes on planner budget failures. [Profiling and plan inspection](docs/IMLADRIS_TOOLS.md#0273--profiling-benchmarks-and-plan-inspection)

## 0.27.2 — Editor tools, debugger and Jupyter (development)

- Add a stdio language server with diagnostics, lexical completion, semantic highlighting, definition lookup and formatting edits.
- Add a line debugger with breakpoints, stepping, call stack and binding inspection. Add an optional persistent Jupyter kernel through the host ABI. [Developer tools](docs/IMLADRIS_TOOLS.md#0272--editor-debugger-and-notebook)

## 0.27.1 — Reproducible local projects (development)

- Add TOML manifests, exact local and transitive dependency resolution, SHA-256 lockfiles and verified source snapshots for package imports. Add deterministic project bundles. [Project format](docs/IMLADRIS_TOOLS.md#0271--reproducible-local-projects)

## 0.27.0 — Command line and diagnostics (development)

- Add explicit run, REPL, syntax check, formatter, test, documentation, build and baseline profiling commands. Report frontend source columns and support JSON diagnostics. [CLI and diagnostics](docs/IMLADRIS_TOOLS.md#0270--cli-and-diagnostics)

## 0.26.5 — Distributed training and ML reports (development)

- Add synchronous Float64 data-parallel AdamW with sample-weighted MPI reductions, rank-zero checkpoint restart and a rank-independent sample partition.
- Add scaled dot-product attention, static ML equations and bounded training and Llama inference reports. [API and validation](docs/AINULINDALE_DISTRIBUTED.md)

## 0.26.4 — Scientific machine learning (development)

- Add checkpointed terminal objectives and sparse observation loss. Ship and verify CPU examples for Neural ODE fitting, inverse heat diffusivity, a Poisson PINN and a learned spectral heat operator. Add a differentiable Fourier convolution and a parameterized periodic heat FNO with cross-grid tests. [Examples and verification](docs/AINULINDALE_SCIML.md)

## 0.26.3 — Memory-efficient fine-tuning (development)

- Add Float64 LoRA, frozen packed Q4/Q8 adapter training and factored Adafactor for matrices. Reuse weighted gradient accumulation, activation offload and Adam/AdamW checkpoints. [API and measurements](docs/AINULINDALE_SCIML.md#0263-fine-tuning)

## 0.26.2 — Out-of-core Llama inference (development)

- Add mapped GGUF and bounded row streaming with a reusable read window, optional weight cache, next-layer prefetch hints, batched prompt evaluation and I/O counters. Validate with TinyLlama 1.1B. [Inference guide and results](docs/AINULINDALE_INFERENCE.md)

## 0.26.1 — CPU Llama inference (development)

- Add a portable Llama GGUF v3 decoder with SentencePiece, RMSNorm, grouped-query attention, RoPE, SwiGLU, seeded sampling and a budgeted Float32 KV cache. Support Q4_0, Q8_0 and Q6_K projections and compare token IDs and logits with independent references.

## 0.26.0 — CPU neural network foundations (development)

- Add a Float64 `nn` module with linear and convolution layers, ReLU and tanh, layer normalization, stable softmax and cross-entropy, regression losses and classification accuracy.
- Reuse tensor AD for weighted gradient accumulation and activation checkpointing. Add typed SGD, Adam and AdamW and a checksummed parameter and optimizer checkpoint.
- Add runnable regression, MLP and small Transformer encoder training examples with independent NumPy checks and reproducible timings. [Training guide and results](docs/AINULINDALE_NN.md)
- Add opt-in tiled Conv2D with bounded patch workspace and streamed SGD, Adam and AdamW with atomic checkpoint publication and read-only state mapping. [Resource measurements](docs/AINULINDALE_NN.md#tiled-convolution-and-streamed-optimizer-updates)

## 0.25.8 — HPC acceptance tools (development)

- Add a Slurm example and a reproducible strong/weak scaling runner for SpMV, halo traffic, load balance and checkpoint I/O. Document single-host results and the outstanding hardware checks. [HPC acceptance](docs/ANCALAGON_HPC.md#0258-cluster-acceptance)

## 0.25.7 — ACE-HPC planning and reports (development)

- Inspect current MPI placement and halo traffic, check incremental workspace per rank and shared-memory group, and select local or distributed SpMV for the assigned ranks.
- Add an opt-in measured run report, a bounded ring profile and strong/weak efficiency calculations from supplied timings.

## 0.25.6 — Distributed checkpoint and restart (development)

- Stream each dense Float64 shard with a SHA-256 digest, publish a single generation manifest after coordinated success, and restart on the same logical partition.

## 0.25.5 — Distributed sparse solvers (development)

- Add distributed SpMV, CG and block-Jacobi PCG with independent global residual verification and partitioned Dirichlet Poisson assembly.

## 0.25.4 — Distributed dense and CSR storage (development)

- Add row-sharded Float64 vectors and tensors, local CSR construction with Int64 global indices and reusable sparse halo exchange plans.

## 0.25.3 — MPI hardening (development)

- Add request polling, communicator duplication and ordered subgroups. Share a collective preflight with the distributed numerical module.

## 0.25.2 — Explicit hybrid device pipelines (development)

- Add a double-buffered CPU/OpenCL AXPY schedule with explicit offload, transfer, workspace and wait accounting.

## 0.25.1 — Optional OpenCL compute (development)

- Add explicit OpenCL device selection, Float32 and checked Float64 kernels for elementwise operations, sum, matrix multiplication and CSR SpMV.

## 0.25.0 — Device API and CPU reference (development)

- Add bounded device storage, upload and download, events, synchronization and CPU reference kernels. [Device and distributed HPC](docs/ANCALAGON_HPC.md)

## 0.24.3 — Symbolic algebra and parallel lowering (development)

- Add bounded symbolic rewrites, domain-checked differentiation, real evaluation and TeX inspection.
- Partition pure pointwise regions across explicit OpenMP teams and distinguish traced execution from optimized execution in reports.

## 0.24.2 — Experimental JIT and AOT (development)

- Lower verified packed Float64 regions to machine code with optional LLVM 19 and a bounded, VM-local JIT cache.
- Add guarded fallback and atomic native object export with a versioned C kernel signature.

## 0.24.1 — Strict numerical scheduling (development)

- Fold scalar constants, eliminate dead arithmetic and reuse identical subexpressions in verified numerical regions.
- Fuse ordered multiply and add loops, reuse tile scratch and plan strided matrix multiplication within an explicit workspace cap.

## 0.24.0 — Typed numerical IR (development)

- Compile and verify pure Float64 tensor regions with `ir.compile`, `ir.inspect` and `ir.execute`.
- Expand native MathML coverage through a checked-in table generated from level-zero TeX. The converter is a development-only dependency. [Numerical IR and MathML](docs/FEANOR_IR.md)

## 0.23.4 — Mathematical metadata interchange (development)

- Export structural MathML for supported MathIR and native formulas.
- Add schema-versioned provenance and host registration of descriptions for foreign functions.

## 0.23.3 — MPI foundations (development)

- Add optional `MPI=1` execution with communicators, typed messages, GC-safe asynchronous requests and collective operations.
- Check collective signatures and local tensor budgets across participating ranks before transferring numeric data.

## 0.23.2 — Model tensor exchange (development)

- Inspect and load named tensors from little-endian GGUF v3 and SafeTensors files with checked headers, shapes, encodings and extents.

## 0.23.1 — Foreign calls and Python interoperability (development)

- Add an optional libffi build for host-registered scalar functions with fixed signatures.
- Add a Python adapter for independent VMs, pinned read-only NumPy views and native SciPy CSR exchange.

## 0.23.0 — C embedding (development)

- Build `libarda.a` and `libarda.so` with an opaque versioned host API for evaluation, calls, structured errors, GC roots and buffer leases. [Host API and limits](docs/EARENDIL_INTEROP.md)

## 0.22.4 — Contracts and mathematical introspection (development)

- Add explicit `contract.require`, `contract.ensure` and `contract.assume` checks.
- Add AMDE plans and conditional cost intervals for supported scalar functions, native nested ranges and bounded direct recursion. Static queries use compiler metadata without running the function.
- Report the selected algorithm, measured elapsed time, estimate error and bounded block trace through `compute.run` and `compute.report`.

## 0.22.3 — Adaptive execution plans (development)

- Explain and reuse exact whole-array, tiled and fused graph schedules. Distinguish heap, mapping and explicit file blocks. Check workspace and output against the tensor budget at planning and execution.
- Apply canonical CSR and structured operators to vectors without densifying them.

## 0.22.2 — Lazy Float64 graphs (development)

- Add pure, opt-in elementwise graphs and ordered reductions with shared buffers and file inputs. Detect version changes through aliases and reuse scratch according to node lifetimes.
- Fuse multiply-add with separate Float64 rounding and fuse the sine-decay reduction.

## 0.22.1 — VM performance and execution controls (development)

- Added stack slots for functions without capturing closures, guarded attribute lookups, an allocation-free immediate method-call path, and a fused integer comparison branch.
- Refined closure capture to track lexical bindings individually, so unrelated locals can use stack slots and be released while a closure lives.
- Added execution budgets, optional cooperative interruption, script file-access control and GC sweep diagnostics. [Runtime and profiling](docs/PALANTIR_RUNTIME.md#0221-vm-controls)

## 0.22.0 — Language foundations (development)

- Added immutable tuples and sets, shared iteration and generators, named arguments and descriptive annotations, formatted strings and context managers. [Language contracts](docs/PALANTIR_RUNTIME.md#0220-language-contracts)

## 0.21.4 — Beyond-RAM Data Processing and Visualization (development)

- Added versioned experiment manifests with input fingerprints, output quotas and atomic publication. Added integrity checks for persistent RK45 and heat checkpoints.
- Added bounded AMDE reports in Markdown, JSON, HTML and LaTeX, with separate static documentation and observed verification or trace. [Experiment and report contracts](research/implemented/beyond-ram.md#0214--experiment-manifests-and-amde-reports)

- Added blockwise file map, filter and reduce, tiled Float64 matrix multiplication, file CSR matrix–vector multiplication, tall-matrix QR, and full and randomized right SVD. [Computation contracts](research/implemented/beyond-ram.md#0212--file-computation)
- Added streamed SVG line, scatter, histogram, heatmap, contour and vector plots, and legacy binary VTK scalar-grid export. [Export contracts](research/implemented/beyond-ram.md#0213--svg-and-vtk-exports)
- Added streaming imports of dense little-endian NPY arrays and numeric CSV/TSV tables into `.atn` files. [Import contracts](research/implemented/typed-tensors.md#streaming-imports)
- Added staged tensor outputs with bounded tile access, a logical disk budget, and atomic publication. [Output contracts](research/implemented/typed-tensors.md#staged-tensor-outputs)

## 0.20.6 — Scientific Simulation Release Validation

- Completed clean-source Ulmo validation with local builds, independent references, sanitizers, and measured comparisons. The physical Ulmo replay is scheduled in the pre-1.0 laptop validation. [Validation report](research/implemented/ulmo-simulation.md#0206-release-validation)

## 0.20.5 — Experiments and Domains

- Added bounded `compute.sweep` with ordered streaming, case errors and explicit reuse of a supplied linear algebra factor.
- Added versioned persistent checkpoint files for RK45 and Cartesian heat, including resume across processes.
- Added local Cartesian slabs with explicit ghost-face extraction and a subdomain Laplacian.
- Documented selected Ulmo ODE, PDE and FEM methods in AMDE. [Contracts and validation](research/implemented/ulmo-simulation.md#0205-experiments-and-domains)

## 0.20.4 — Differentiable Simulation

- Fixed dense condition estimates returning infinity for representable results near the Float64 limit.
- Added resource-aware ACE tuning cache keys and budget filtering, bounded GMRES recovery after near-invariance, and lower-workspace CG. Fixed failed tensor-read buffer cleanup and empty-pattern ILU setup. [ACE and solver audit](research/implemented/ace-aule-audit.md)
- Added opt-in newest-vertex bisection with a mesh hierarchy, conservative triangular RT0/P0 Darcy flow and RK4 stage-tape checkpointing. [Comparison against the original methods](research/implemented/ulmo-simulation.md#alternative-ulmo-methods)
- Added fixed-step RK4 and Cartesian heat JVPs and discrete adjoints for initial state and parameters.
- Added terminal-observation parameter fitting with L-BFGS, in-memory block checkpoints and synchronous streaming. [Sensitivity contracts](research/implemented/ulmo-simulation.md#0204-differentiable-simulation)

## 0.20.3 — Linear Finite Elements

- Added native P1 segment and triangle assembly, exact integration of P1 loads and mass terms, cellwise diffusion and reaction, and symmetric Dirichlet elimination into canonical CSR.
- Added residual indicators, conforming budgeted refinement, integral-preserving P1 prolongation and experimental Darcy velocity recovery. [Finite-element contracts](research/implemented/ulmo-simulation.md#0203-linear-finite-elements)

## 0.20.2 — Structured-Grid PDEs

- Added matrix-free Poisson, heat, wave and conservative advection–diffusion on Cartesian grids with homogeneous Dirichlet, Neumann and periodic boundaries.
- Added explicit stability checks, bounded workspace and an analytical heat example. [Simulation methods](research/implemented/ulmo-simulation.md#0202-cartesian-grid-pdes)

## 0.20.1 — Implicit ODEs

- Added implicit Euler, BDF2 and order-three Radau IIA with Newton iteration, Jacobian or JVP callbacks and reuse of the existing LU and GMRES paths.

## 0.20.0 — ODE Trajectories and Events

- Added fourth-order dense output for RK45, scheduled and streamed state output, crossing events and in-memory checkpoint restart.
- Added velocity Verlet in kick–drift–kick leapfrog form. [ODE contracts](research/implemented/ulmo-simulation.md#0200-rk45-output-events-and-restart)

## 0.19.4 — Verified Numerical Solvers

- Added independent residual reports for linear solutions, real and complex eigenpairs, and singular triplets. Added optional dense condition estimation, bounded solver traces and method requirements.
- Consolidated the previous iterative solve, Poisson and sparse verification calls under `solver` and `linop`. Migrated the examples and retained rank 1–8 Poisson operators. [Migration table](research/implemented/aule-solvers.md#solver-api-migration)

## 0.19.3 — Mixed-Precision Refinement

- Added explicit Float32 LU corrections with a higher-precision residual and budgeted Float64 fallback. Reused structured low-rank and Kronecker operators through the solver contract.

## 0.19.2 — Geometric Multigrid

- Added matrix-free Dirichlet Poisson operators and a geometric V-cycle with semicoarsening for anisotropic weights.

## 0.19.1 — Krylov Methods and Partial Spectra

- Added CG/PCG, MINRES, restarted GMRES, BiCGSTAB, LSQR, LSMR and bounded reorthogonalized Lanczos and Arnoldi projections. Added Jacobi, block Jacobi, ILU(0) and IC(0).

## 0.19.0 — Common Operator and Solve Contract

- Extended Float64 operator apply and transpose to typed dense, sparse, structured and matrix-free inputs. Added a common solver result and workspace contract. [Contracts and measurements](research/implemented/aule-solvers.md)

## 0.18.6 — CPU Topology, Placement and Backend Comparison

- Added optional hwloc discovery, Linux caller affinity and explicit first-touch tensor initialization.
- Added backend comparison with common tolerance, warm-up and repeated timings, plus actual kernel and worker reports. [Controls and validation](research/implemented/cpu-compute.md#0186-topology-and-backend-comparison)

## 0.18.5 — Explainable CPU Execution Plans

- Added reusable Float64 GEMM/GEMV plans, workspace estimates, explicit backend overrides and execution reports.
- Added a calibrated lower-bound model and bounded, opt-in kernel tuning with a per-VM cache. [Plan contracts](research/implemented/cpu-compute.md#0185-ace-v1-plans)

## 0.18.4 — Tiled and Fused Float64 Kernels

- Added tiled GEMM/GEMV for ordinary Float64 tensors, including strided views with bounded panel scratch.
- Added opt-in two-buffer prefetch for file statistics and explicit fused elementwise and reduction kernels with ordered Float64 arithmetic. [Compute contracts](research/implemented/cpu-compute.md#0184-bounded-kernels)

## 0.18.3 — Block Quantization and Mixed-Precision CPU Products

- Added symmetric Q4/Q8 matrix snapshots, per-block Float32 scales, payload metadata and explicit dequantization.
- Added packed GEMV and GEMM with portable C, AVX2 and AArch64 NEON paths. Products consume bounded weight blocks.
- Added explicit Float16 and BFloat16 matrix products with Float32 accumulation and SIMD widening where supported. [Contracts and measurements](research/implemented/quantization.md)

## 0.18.2 — Controlled CPU Parallelism

- Added optional OpenMP teams for large packed Float64 matrix products and AXPY. Per-VM thread settings default to one, and small operations stay serial.
- Added native thread availability and last packed GEMM team size to `compute.cpu()`. CBLAS thread settings remain provider-owned. [Thread controls and measurements](research/implemented/transforms-and-kernels.md#0182-controlled-cpu-parallelism)

## 0.18.1 — CPU Kernel Dispatch and Register Blocking

- Added runtime-selected register-blocked Float64 matrix multiplication for x86 SSE2/AVX2 and AArch64 NEON. The previous kernel remains selectable.
- Added explicit AVX2/FMA selection and optional GNU libmvec sine, cosine and exponential for ordinary Float64 arrays. [Kernel contracts and measurements](research/implemented/transforms-and-kernels.md#0181-register-blocked-matrix-multiplication)

## 0.18.0 — CPU Kernel Baselines

- Added a reproducible dense Float64 GEMM comparison against Eigen and NumPy, plus CPU microbenchmarks for GEMV, SpMV, AXPY, reductions, math, copies and VM loops.
- Added `compute.cpu()` for CPU feature reporting and an optional LTO build. [Measurements and build recipes](research/implemented/transforms-and-kernels.md#0180-cpu-baseline)

## 0.17.4 — Sensitivity and Uncertainty

- Added local scalar-output sensitivity reports and static symbolic derivative TeX for supported MathIR expressions.
- Added Hessian-vector products and linear propagation with diagonal or factored covariance, including covariance-vector products for tensor outputs.
- Added seeded streaming Gaussian Monte Carlo estimates of scalar output moments. [Runtime contracts](docs/VILYA_RUNTIME.md#sensitivity-and-uncertainty)
- Validated the 1,000-step checkpoint benchmark and documented a proposed ownership and reduction contract for distributed training. [Benchmark results](research/implemented/optimization-and-ad.md#vilya-a1-checkpoint-benchmark) · [Draft contract](research/planned/computing-systems.md#draft-distributed-parameter-and-gradient-ownership-contract)

## 0.17.3 — Budgeted Activation Offloading

- Added opt-in snapshots of selected dense Float64 activations in temporary files under an explicit disk quota.
- Derivative sweeps read saved activations in bounded chunks and can combine spilling with elementwise checkpoint replay.
- Added counters for disk usage, writes, reads, and checkpoint replay work. [Runtime contracts](docs/VILYA_RUNTIME.md#activation-offloading)

## 0.17.2 — Memory-Efficient Backward and Checkpoints

- Added selected-gradient backward with last-use scratch recycling and explicit release of the output's tape after a successful sweep.
- Added sample-weighted accumulation of batch-mean gradients.
- Added deterministic checkpoint replay for dense elementwise tape segments. Replay preserves captured random samples and the gradient contracts. [Vilya runtime contracts](docs/VILYA_RUNTIME.md#memory-efficient-backward-and-checkpoints)

## 0.17.1 — Gradient Controls and Derivative Queries

- Added explicit gradient clearing, zero-copy detachment, and a dynamically scoped no-grad call.
- Added VJP, JVP, dense Jacobian and scalar-output Hessian queries over recorded operations.
- Added CSR matrix-vector differentiation for the dense input and separately supplied values in fixed structural order. [Vilya runtime contracts](docs/VILYA_RUNTIME.md#gradient-queries-and-sparse-matvec)

## 0.17.0 — Vilya runtime and tensor autodiff

- Extended reverse-mode autodiff to dense Float64 tensors. Backward checks saved tensor versions and publishes gradients after a successful sweep.
- Added lazy Int64 ranges, explicit standard-library imports, structured caught errors, and named reports for iterative solvers.
- Retired redundant dense access names and the legacy axis sum. Moved SGD and Adam to `opt`. Migrated examples and callbacks to the new contracts. [Vilya runtime contracts](docs/VILYA_RUNTIME.md)

## 0.16.5 — Scientific Types

- Added SI quantities with dimension-checked arithmetic, explicit conversion, absolute and interval temperatures, and Float64 tensor products and sums.
- Added metadata-only shape and dtype assertions, 64-bit logical shape specifications, and MathIR notation for straight-line subscripts.
- Extended the bounded direct-evaluation check for near-cancelling inner products to CP, Tucker, and tensor trains. [Scientific type contracts](research/implemented/scientific-types.md) · [Low-rank tensor contracts](research/implemented/low-rank-tensors.md)

## 0.16.4 — Low-Rank Tensors

- Added immutable CP, Tucker, and tensor train representations with element access, contraction, norms, same-format dot products, and explicit materialization.
- Added optional LAPACK TT-SVD and controlled tensor train rounding with a discarded-tail estimate. [Low-rank tensor contracts](research/implemented/low-rank-tensors.md)

## 0.16.3 — Tensor Memory Budgets and Tiled I/O

- Added per-VM tensor buffer budgets, byte counters and a reusable workspace buffer.
- Added explicit block iteration and tile reads and atomic tile writes for tensor files.
- Added workspace planning and streaming mean and population variance. [Memory budgets and streaming](research/implemented/typed-tensors.md#memory-budgets-and-streaming)

## 0.16.2 — Tensor File Storage

- Added read-only memory mapping, bounded block reads and atomic tensor file creation with a per-file byte budget. [Tensor contracts and validation](research/implemented/typed-tensors.md)

## 0.16.1 — Typed Tensors

- Added CPU tensor dtypes, explicit casts, broadcast arithmetic, reductions, batched multiplication, contractions, indexing helpers and complex FFTs. [Tensor contracts](research/implemented/typed-tensors.md)

## 0.16.0 — Shared Tensor Buffers

- Moved legacy Float64 arrays and their views onto shared buffer handles. Added read-only aliases and checked tensor views with signed or zero strides. [View contracts](research/implemented/typed-tensors.md#buffers-and-views)

## 0.15.5 — Mathematical Library

- Added Gamma, Beta, integer-order Bessel and error functions with logarithmic and tail APIs.
- Added bracketed Brent and Newton methods, linear and natural cubic interpolants, and adaptive Gauss–Kronrod quadrature.
- Added Gaussian and exponential density, CDF and survival functions, seeded exponential draws, and batch variance and standard deviation.
- Extended AMDE to describe a single supported range loop as a sum, product or recurrence. [Release validation](docs/RUMIL_0.15.5.md)

## 0.15.4 — Mathematical Documentation (AMDE v1)

- Added static native mathematical documentation through callable queries and the `mathdoc` module. Shape-based cost estimates cover dense solve, matrix multiply, dot product, and CSR matrix–vector multiply. [Contracts](research/implemented/mathdoc.md)

- Added bounded compiler-side MathIR for straight-line user functions, source-level LaTeX views, explicit unresolved call provenance and `--mathdoc=none|compact`. Compact metadata is the default. Level 0 applies limited scalar-real display identities. [Release validation](docs/RUMIL_0.15.4.md)

## 0.15.3 — Complex Scalars and Structured Operators

- Added complex scalars with mixed real arithmetic, principal elementary functions and real and imaginary accessors.
- Added portable low-rank, diagonal, banded, Toeplitz and Kronecker operators with forward and transpose products. Optional LAPACK builds provide randomized SVD with an independent probe error estimate.
- Added `opt.zeroth_order` with central coordinate differences and seeded random directions. [Release validation](docs/RUMIL_0.15.3.md)

## 0.15.2 — Random Generators and Statistics

- Added seeded PCG32 generator objects, uniform, normal, integer and Poisson draws, choice with replacement, and shuffled copies.
- Added median, quantile, sample covariance, Pearson correlation, linear regression, histograms, compensated sums and cumulative sums, extrema indices, clipping, and streaming population moments. [Release validation](docs/RUMIL_0.15.2.md)

## 0.15.1 — SVD, Eigenvalues, and Conditioning

- Added optional LAPACK reduced SVD, pseudoinverse, numerical rank, and 2-norm condition numbers for real Float64 matrices. [Contracts and validation](research/implemented/linear-algebra.md#lapack-reduced-svd)
- Added `linalg.eigh` and `linalg.eig` with optional LAPACK. General eigenpairs expose real and imaginary components. `calc.eigh` shares the symmetric solver and keeps its existing return layout. [Release validation](docs/RUMIL_0.15.1.md)

## 0.15.0 — Dense Factorizations and Direct Solvers

- Added immutable, reusable dense LU, Cholesky, and Householder QR factors and solves for vector and matrix right-hand sides. The one-shot `numc.solve` shares the LU kernel.
- Added determinant, trace, diagonal extraction, inverse via one LU factorization, guarded Thomas tridiagonal solves, and pivoted compact band solves.
- Checked reconstruction, solve residuals, singularity handling, and one-shot `numc.solve` compatibility with the portable, BLAS/LAPACK, and sanitizer builds. [Release validation](docs/RUMIL_0.15.0.md)

## 0.14.4 — Sparse Computing Release Validation (Moria)

- Compared canonical CSR for three million unsorted COO triplets and the full million-row SpMV result against SciPy.
- Measured assembly, COO construction, canonicalization, SpMV, and PCG on the release workloads. Added a scaled SPD reference case and clarified the sparse complexity and convergence documentation.
- See [local validation and reproducible measurements](docs/MORIA_0.14.4.md).

## 0.14.3 — Moria (Sparse Solvers and Memory Budgets)

- CG and Jacobi-PCG for sparse SPD systems. Results include the independently recomputed residual, solution, iteration count, and convergence reason.
- Reusable solver workspace, explicit residual verification, and a configurable budget for managed sparse payload and solver storage.
- See the [Moria 0.14.3 guide](docs/MORIA_0.14.3.md) for API contracts, validation, and local measurements.

## 0.14.2 — Moria (Sparse Algebra and Operators)

- Sparse matrix–vector and sparse–dense matrix multiplication, transpose, addition, scaling, and diagonal extraction.
- Real coordinate Matrix Market general and symmetric I/O, static operation descriptors, and a sparse matvec workspace estimate.
- Shared internal linear operator interface for dense, CSR, and matrix-free Poisson kernels.

## 0.14.1 — Moria (Sparse Assembly)

- Native typed assembly with atomic batch insertion, checked capacity growth, and canonical CSR finalization.
- Direct identity, diagonal, and tridiagonal CSR constructors.
- In-place row sorting bounds canonicalization scratch while preserving the order of duplicate summation.

## 0.14.0 — Moria (Sparse Foundations)

- Native immutable COO and canonical CSR/CRS matrices, checked indices, finite Float64 values and GC-owned, accounted payloads.
- Direct bidirectional COO/CSR conversion without dense intermediates; deterministic duplicate summation, removal of exact zeros and empty-row support.
- Shape, format, nnz, payload bytes, checked lookup, copied components and explicit dense bridges honoring tensor strides and the existing dense limit.
- Versioned static mathematical descriptions of conversion algorithms, preparing the future Rúmil engine.
- Ten new regression methods and one independent SciPy reference method (24 cases), with 136 regular and nine reference methods passing locally in default, BLAS/LAPACK and sanitizer configurations.
- See [Moria specification and validation](docs/MORIA_0.14.0.md). Assembly, algebra, solvers and budgets arrived in subsequent Moria milestones.

## 0.13.1 — Scientific maintenance

- Reformatted the C sources without altering numeric algorithms; added clang-format configuration for future formatting.
- Recoverable lexer, parser and compiler errors with scoped allocation cleanup, including module imports and interactive input.
- Bytecode compilation roots participate in GC reachability through frames, closures and parameter environments. Added `--gc-stats`.
- Enabled ASan/UBSan/LeakSanitizer; six maintenance regression tests (126 total). Eight optional independent numerical reference test methods.
- Per-file object builds, header dependencies, separate backend/sanitizer directories, flag stamps, automated embedded-module generation and check target.
- COO/CSR conversion is specified for 0.14, not implemented in this release.

## 0.13.0 – High-dimensional scientific computing

- Native `high`: Jacobi-PCG, matrix-free d-dimensional Poisson CG, rectangular CGLS, stencil, fused scale/add, tensor inner products and axis reductions; finite checks and RMS RK error estimator.
- Embedded `ode.rk45`: adaptive Dormand–Prince 5(4) for scalar and tensor state.
- Embedded `opt.lbfgs`: limited-memory quasi-Newton solver with user gradients, Armijo search.
- Faster dot (independent extended accumulators), runtime-dispatched AVX2 blocked matrix multiplication with SSE2/scalar fallbacks, strided copy odometer.
- 13 new test methods; 120 total passed across default, sanitizer and BLAS/LAPACK builds. Eight-dimensional manufactured Poisson test with 65,536 unknowns. No GPU, general sparse matrices, or tensor automatic differentiation yet.

## 0.12.0 — Nenya

- Scalar reverse-mode autodiff: GC-traced DAG, iterative postorder and gradient accumulation.
- Native SGD and Adam updates on Float64 parameter vectors; linear regression training example.
- No tensor AD, higher derivatives or GPU yet.

## 0.11.0 — Narya (integrated)

- Composite trapezoidal/Simpson quadrature; callback-based Simpson and classical RK4 in embedded Arda library.
- Native linear-system RK4, radix-2 FFT/IFFT; optional LAPACK DGESV and DSYEV.
- Fixed-step, uniform grids; no adaptive stiff solver or arbitrary FFT lengths.

## 0.10.0 — Anor (integrated)

- Rank 1–8 dense Float64 tensors with shape and strides; GC-traced zero-copy views.
- Trailing-axis broadcasting with zero strides and an outer-axis odometer.
- SSE2 contiguous arithmetic with scalar fallback; retained blocked matmul/CBLAS.
- Explicit reshape, positive-step slicing, permutation, indexing and copy APIs.

## 0.9.0 — Ithil Scientific

- GC-owned dense float64 vectors and matrices, heap accounting and native numerical kernels.
- `numc` module: 26 operations including linear algebra, statistics and elementwise functions.
- Scalar broadcasting, indexing, iteration, optional CBLAS matrix multiplication.
- 11 new test methods, including 9 error subcases, retaining 69 previous tests.
- Regression and linear-system example; reproducible numerical benchmarks.
- Limitations: rank 1/2, no tensor views, no LAPACK, no GPU, no automatic differentiation.

## 0.8.1 — Shadowfax Performance Update
- Prehashed names and stamped table-index inline caches, without cached GC pointers.
- Six fused bytecode instructions for assignment statements, integer-literal arithmetic and comparison branches.
- Inline value helpers, one allocation per function environment with parameter storage, fast GC threshold check.
- Seven additional regression tests; four verified comparative benchmarks; quest example.

## 0.8.0 — Rivendell
- Single inheritance, inherited constructors, method overriding, isinstance.
- Call-time default arguments, lambdas, filtered list comprehensions, list/string slicing.
- Validated UTF-8 text with codepoint indexing, length and iteration.
- Native math, time, text, io, collections modules; numeric conversion functions.

## 0.7.0 — Shadowfax (integrated in 0.8.0)
- Checked signed 64-bit integers and distinct floating-point values.
- Tagged-union Value representation, direct parameter slots, weak string interning.
- Elide scopes without local bindings and redundant if jumps.
- Reproducible benchmarks; regression and sanitizer tests.

## 0.6.0 — The Eldar VM
- Indentation syntax, bytecode compiler, stack VM, incremental marking GC.
- Classes, modules, exceptions, dictionaries, iterators, file I/O.
