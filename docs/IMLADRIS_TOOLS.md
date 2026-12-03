# Arda 0.27.0–0.27.4 — Scientific developer tools

*Development codename: Imladris*

Build the CLI and shared library with `make all`. Standalone file runs,
including `arda run FILE` outside a project, the REPL and the native
checker use the C11 entry point. Project commands and the LSP and Jupyter
protocol adapters use Python 3.11+ from PATH. Keep the `tools/` directory
alongside the source build.

With `libarda.so` beside the executable, tooling checks and tokenizes
source directly in its own process through `arda_source_check` and
`arda_source_tokens`. LSP diagnostics and Jupyter completion can reuse
this interface for every request. The C callbacks borrow tokens only
until they return. Builds supplying only the executable use the existing
CLI frontend as a fallback. This path also supports ASan builds when
Python cannot load the instrumented shared library.

## Install and relocate a release build

Run `make install PREFIX=/path/to/arda` for an unprivileged installation.
Use `DESTDIR` to stage the same tree for a package. The prefix holds the
executable in `bin`, static and shared C libraries in `lib`, the public C
header in `include`, and version-matched developer tools and the Python
adapter under `libexec/arda`. Move the entire prefix together. The
standalone executable can run Arda scripts by itself. Developer commands
also use Python 3, and the Jupyter kernel requires its optional Python
packages.

For a C consumer, compile with `-I"$ARDA_PREFIX/include"`. Link the static
archive explicitly with `-lm -pthread` and any libraries selected by the
build. To link dynamically, add `-L"$ARDA_PREFIX/lib" -larda` and arrange
for the loader to find the shared library at its current location.
Python consumers can set `PYTHONPATH="$ARDA_PREFIX/libexec/arda/python"`
and `ARDA_LIBRARY="$ARDA_PREFIX/lib/libarda.so"`. The Jupyter kernelspec
records absolute paths, so register it again after moving the prefix.
Use `make test-install` to run the portable installation and relocation
smoke test.

### Reproducible portable build on Linux

Use the same clean Git archive, compiler, binutils, linker, system headers,
architecture and explicit feature flags in both builds. Set
`SOURCE_DATE_EPOCH` to the commit timestamp from
`git show -s --format=%ct REVISION`. In each clean extraction, run

```sh
LC_ALL=C make -j2 CC=gcc AR=ar REPRODUCIBLE=1 all
sha256sum build/blas0-lapack0-sanitize0-repro/{arda,libarda.a,libarda.so}
```

Use GNU binutils with deterministic archives and a GCC or Clang release
that supports `-ffile-prefix-map`. The option normalizes the source
directory in compiler output while keeping debug information. Record
the toolchain versions and compare the hashes. Install from the same
configuration with `REPRODUCIBLE=1`. Different toolchains, platform
libraries, backend options or architectures need their own qualification.


## 0.27.0 — CLI and diagnostics

| Command | Behavior |
| --- | --- |
| `arda run FILE`, `arda FILE`, `arda repl` | Explicit source and REPL commands plus the existing direct forms. Run accepts existing runtime flags such as `--gc-stress`. |
| `arda check FILE` | Lexes, parses and compiles in memory without running the bytecode or resolving imports. Returns nonzero for invalid source. |
| `arda fmt [--check] FILE...` | Normalizes block indentation to four spaces and spacing for common operators and punctuation. Check mode lists files that would change. |
| `arda test [FILE...]` | Runs explicit Arda tests or `tests/test_*.arda` recursively. Each file starts an independent VM. A script can raise an error to fail the test. |
| `arda doc FILE` | Prints Markdown function signatures and supported level-zero MathIR formulas from compiled source. No program side effects take place. |
| `arda build [FILE OR DIRECTORY] [-o FILE.tar]` | Checks its sources and writes a reproducible source archive. A project bundle contains its Arda sources, manifests and lock. A standalone file bundle contains that file. |
| `arda profile FILE` | Runs the program and measures wall time, CPU, memory, GC and available I/O counters. |

Parser and ordinary lexer diagnostics report one-based line and UTF-8 byte
column. Compiler diagnostics point to the start of the affected source
statement. `arda check --json` returns an array of structured diagnostics.
The checker also reads up to 16 MiB from standard input with `-` and accepts
`--source-name=FILE`. Runtime errors include the source path, line and
call stack. Existing `--tokens`, `--bytecode` and runtime flags remain available.
Use `arda -- FILE` to pass a file whose name would be parsed as an option
or a subcommand.

The formatter uses the native lexer and rechecks the candidate's token
stream and compilation before replacing the file. It preserves keyword
dialects, string contents, comments and line breaks. Continuation
indentation and ambiguous gaps keep their input formatting.
The dedicated profiling and documentation expansions remain in the next
roadmap milestones. [Roadmap](../ROADMAP.md#arda-027--scientific-developer-tools-and-ecosystem)

## 0.27.1 — Reproducible local projects

A project has an `arda.toml` with an optional entry source and exact local
dependencies.

```toml
[project]
name = "temperature-study"
entry = "main.arda"

[dependencies.temperature]
version = "1.0.0"
path = "vendor/temperature"
```

The local package contains its own `arda.toml` with a matching `[package]`
name and version, and a `main.arda` entry. Transitive dependencies use the
same format and resolve paths relative to the declaring manifest. Package
paths must resolve inside the project. The dependency graph admits one
exact version and location per name and rejects cycles. Package contents
are the Arda sources and package manifests. Run from the root with
`arda run` or pass the project directory explicitly. Package imports
use the `pkg:` prefix.

```arda
import "pkg:temperature" as temperature
print(temperature.celsius(283.15))
```

Relative scientific inputs and outputs use the caller's working directory.
To choose a reproducible directory explicitly, run
`arda run --workdir /path/to/restored-project /path/to/restored-project`.
An explicit source filename is resolved from the caller before execution.
Quoted module imports continue to resolve from their importing source and
`pkg:` imports use the verified project snapshot. Project source bundles
contain Arda sources, manifests and the lock when present. Stage scientific
data alongside the sources or supply it at a separately chosen working
directory. The legacy `arda FILE` invocation uses the caller's working
directory.

`arda lock` records sorted relative paths, exact versions and SHA-256
digests of the named source bytes in `arda.lock`. Review and version this
file with the manifests. A locked run verifies the dependency graph and
uses a read-only source snapshot in `.arda/cache/packages-v1`. The
snapshot key is the SHA-256 of the verified lockfile. Each hit compares
cached files and directory layout to the verified sources before the VM
uses them. A missing or damaged entry is rebuilt and published under an
exclusive lock. Running processes hold a shared lease, so `arda cache clean`
waits until the active runs finish. Use this command to reclaim old
snapshots and unfinished staging directories. Build, check, lock and
editor indexing read source as data.
The dependency format has no install hooks. Running a project explicitly
executes its Arda code with the usual runtime permissions. Shared
checksums establish reproducibility against a trusted lockfile.
The current package format supports local sources within a 64 MiB
aggregate dependency budget. Build bundles package source, while
application data files can be distributed independently.

```sh
./arda run examples/imladris
(cd examples/imladris && ../../arda test)
./arda build examples/imladris --output temperature-study.tar
```

[Example manifest](../examples/imladris/arda.toml) · [TOML specification](https://toml.io/en/v1.0.0)

## 0.27.2 — Editor, debugger and notebook

### Language server

Configure an LSP client to launch `arda lsp` over stdio for
`*.arda` files. The server handles diagnostics for open buffers, lexical
completion, semantic token highlighting, go-to-definition for visible
bindings and local, locked package, or matching embedded source declarations.
It uses the native token stream and converts positions to UTF-16 coordinates.
Bare standard module names take precedence over adjacent files, matching the
runtime. Use a quoted `"./name.arda"` path to select a local file explicitly.
A standard native member without a source declaration has no definition or
source hover. Embedded source navigation requires a byte-for-byte match
with the running executable's embedded source.
[Language Server Protocol 3.17](https://microsoft.github.io/language-server-protocol/specifications/lsp/3.17/specification/)

### Debugger

Run `arda debug program.arda` to stop on entry or set an initial stop
with `arda debug --break 12 program.arda`. The terminal supports
`continue`, `step`, `next`, `out`, `break [FILE:]LINE`, `clear`,
`stack`, `locals`, `print NAME` and `quit`. Inspection reads existing
bindings without evaluating expressions. Debug compilation emits names,
instruction ranges and slot locations after bytecode lowering. Ordinary
locals retain their stack slots. Closures still use their captured
environments, and the debugger resolves shadowed names against the
active ranges at the breakpoint. The terminal debugger is line-based
and can also run in an editor's terminal.
Native kernels remain individual calls from the debugger's perspective.

### Jupyter

Install `ipykernel` and `jupyter_client` in the Python environment used
by the developer tools. Register the kernel using that same environment.

```sh
python -m pip install ipykernel jupyter_client
./arda kernel --install --user
```

Use `--prefix DIR` if Jupyter discovers kernels from a separate
environment. The kernel spec records the absolute interpreter and build
paths. Re-register it when moving the build. Cells share one Arda VM and
can use `print(...)` for output, native completion and syntax checks.
The kernel collects unreachable values and code after each cell. Use
`--max-instructions` and `--max-vm-bytes` during registration to select
per-execution and managed-memory limits. The host VM runs notebook code
with normal file access. Output shown through Jupyter is capped at 1 MiB
per stream per cell. Restarting the kernel resets the Arda session.
[Jupyter messaging protocol](https://jupyter-client.readthedocs.io/en/stable/messaging.html)

## 0.27.3 — Profiling, benchmarks and plan inspection

```sh
arda profile --output heat-profile.json science.arda
arda bench --runs 7 --warmup 2 --output heat-bench.json science.arda
arda explain heat-plan.json
arda explain --run --json --max-vm-bytes=4096 science.arda
```

The runtime measures wall time from before source loading through MPI
finalization, user and system CPU time and page faults. The launcher
also records the child process elapsed time. Managed heap, budgeted
tensor memory and peak process RSS are reported separately. The Linux
RSS high-water mark comes from `/proc/self/status`. Linux I/O includes
bytes passed through read/write calls and bytes attributed to the
storage layer. Cache hits can produce zero storage reads. Reading the
counters adds a small fixed cost to these measurements. Unsupported
counters use JSON `null`.

Each benchmark trial uses a new process and an unchanged package lease.
Warmups can prime operating-system or library caches shared between
runs. Standard output goes to the null device. Benchmarks save the
individual samples and minimum, median and maximum timings, along with
build flags when available. Treat startup and filesystem conditions as
part of the workload. For compute kernel benchmarking, put representative
work inside each Arda process or use the kernel benchmark tools.

Use `compute.export_plan(plan, "plan.json")` for a dense product, lazy
graph, structured apply or streaming statistics plan. Lazy graphs record
topological operation IDs and dependencies. Payload values and serialized
callables are excluded. Display the graph with `arda explain --dot
plan.json`, or pipe it to Graphviz to create an SVG. The JSON report
supplies the same dependencies as a textual alternative. Plan output and
scratch bytes are incremental requirements above live tensors. The
available bytes refer to the configured tensor budget. Run
`arda explain --run` explicitly to capture runtime error codes and
diagnostics. Budget failures from the compute planners include output,
workspace and remaining budget where applicable.

## 0.27.4 — Scientific documentation and reproduction

- Use `arda doc FILE` for text or `arda doc --json FILE` for LaTeX,
  MathML, assumptions, declared units, scalar cost bounds and the static
  plan. Put `# units: x in K, result in K` on the line before a
  definition at the same indentation. The comment declares documentation
  metadata. Source analysis treats supported numeric expressions and
  native range bindings as assumptions. Use
  `mathdoc.getCost(f, specification)` for parameter-dependent counts.
- Hover over a function or its call in an LSP client to see the source
  summary. For imported locked packages, the server resolves definitions
  and formulas from the source bytes approved by the current lock.
  A differing open draft or a changed file with a stale lock suspends
  imported definitions and hover. Drafts remain indexed within their own
  documents. In Jupyter, start a cell with `%%doc` and place the definitions
  on the following lines. The kernel publishes native MathML and a plain
  text alternative. These three documentation views compile the source and
  leave program state untouched.
- Set `require_verified: true` on `mathdoc.export` and pass the
  `verification` receipt from a local `solver.verify*` result or the
  receipt returned by `dist.verify`. The exporter checks the recomputed
  residual against its recorded criterion and threshold before publishing.
  It labels a live receipt as `native_receipt`. Existing caller-supplied
  measurement maps retain the finite residual and tolerance check and are
  labeled `caller_supplied`. A serialized native receipt remains an audit
  record. Verified export using that schema requires a live recomputation.
  Attach estimates, plans, units and manifests with `cost`, `plan`, `units`
  and `reproduction`.
- `compute.cpu()` distinguishes the last packed matmul's selected backend,
  Arda-requested threads and observed workers. When CBLAS controls the
  team, the two worker fields are `mun`. They are also `mun` before any
  nonempty packed matmul runs. An empty matmul preserves the latest
  observation.
- Supply `compute.manifest` a map from logical names to
  `{"path": ..., "max_bytes": ...}` specifications. Save the result with
  `experiment.save`. Later, `compute.reproduce(manifest, approved_inputs)`
  checks the manifest schema, exact Arda version and each SHA-256 against
  locally approved files. The input map also bounds reads, so an external
  manifest cannot select local paths or raise caller limits. Verification
  returns a receipt and involves only reading and hashing. Include your
  source, package lock and dataset when they affect the result. Build
  flags and hardware still matter for claims of bitwise reproducibility.
- Use `arda fmt --dialect english` or `--dialect elvish` to select
  aliases. The default preserves spelling. Comments, strings and
  interpolated literal contents remain verbatim. The formatter checks
  the lexer token stream and parses the result before publishing it.
  Bare module and package names use ASCII. Quoted filesystem paths
  and Unicode identifiers elsewhere remain available.

### CPU tutorial — Solve a three-cell steady-state balance

Copy [the project example](../examples/imladris/) to a writable directory.
The Matrix Market input contains a symmetric tridiagonal system with
diagonal 4 and neighboring entries −1. The right-hand side is
`[2, 4, 10]`, which gives the analytical solution `[1, 2, 3]`.
Both the source and data fit in a few kilobytes. Run the following in the
copied project with `arda` on your path.

```sh
arda lock
arda test
arda doc science.arda
arda profile --output heat-profile.json science.arda
arda explain heat-plan.json
```

The example solves the system with CG, recomputes the residual with
`solver.verify`, and writes an HTML report, a JSON workspace plan and a
checksummed manifest. Open the HTML file for the formula and numerical
checks. Inspect the manifest receipt after moving the source or data by
supplying the new local paths. `arda build` bundles project source files.
Store and distribute Matrix Market inputs separately.

### MPI, NUMA and Slurm

With an MPI-enabled build, the process report includes the initialized
world rank and size, the elapsed time of successful MPI and distributed
native API calls, and time spent finalizing MPI. API timing includes
local work inside distributed calls. For communication-specific
measurements use the existing `dist.profile` and distributed run
reports. On Linux the optional NUMA section counts resident mapping
pages per node at the end of the run. It is a placement snapshot,
with page counts that can include shared mappings and multiple page sizes.

```sh
arda slurm --nodes 2 --tasks 4 --cpus-per-task 1 --minutes 10 mpi_workload.arda > job.sh
```

The command prints an `srun` template with one JSON report per rank.
Review the binary and source paths and the site's MPI launcher
configuration before using the script. The template generator does
its work locally and leaves job submission explicit.

### Versioned scientific replay records

`experiment.replay_record(manifest, verification[, options])` creates an
`arda.replay` record with the live receipt’s schema (1 by default). Build the input manifest with
`compute.manifest` and obtain a live receipt by recomputing the workflow's
numerical criterion. Include the program and scientific input files in
the manifest. The replay record copies the input manifest and the declared
options. Save it separately with `experiment.save`. Input-only receipts
and their existing `compute.reproduce` contract remain available.

The record includes the Arda release, executable SHA-256 when it can be
observed, compiler and build features, configured runtime options and the
checked residual and tolerance. The runtime section normally describes
the explicit verifier. With `{"execution":"eager_matmul"}` it instead
records the last packed eager matmul in that VM, so capture the record
before a subsequent packed operation. The verification section still
describes the verifier, including its precision and rank count. Declare
the algorithm and externally configured options in the optional
`backend_options` map of up to 64 named scalar values. A CBLAS team and
dynamic library identity are unknown. A Linux CLI can identify its
running executable via procfs. Embedded hosts and platforms without
that facility record `mun` for the executable hash.

Run the workflow independently and call
`experiment.check_replay(reference, approved_inputs, verification[, options])`
with a fresh native verification receipt. The function rechecks the input
contents under the caller's approved paths and budgets. It reports
executable, build, runtime configuration and observed-worker comparisons
separately from whether the recorded and new residuals both meet the
same criterion and tolerance, with an explicit residual upper bound.
Earlier records remain readable and their identity can still be compared.
A fresh bounded reference is needed for numerical replay of records
saved before that field was introduced. Unknown executable and team comparisons
are `mun`. The comparison covers the recorded measurement. The caller
must run the intended workflow, associate the result with its input
manifest and select a criterion that can distinguish incorrect outputs.
A run record does not execute code, authenticate archived observations,
or qualify another machine.


#### Bound linear replay (schema 2)

Pass `{"bind_problem":true,"tol":1e-10}` to `solver.verify(A,b,x,...)` and
use its native verification receipt in the usual record and check calls.
Zero RHS requires an explicit `atol` for an exportable absolute receipt.
Schema 1 measures the residual and checks the file manifest independently.
Schema 2 also identifies the explicit matrix and RHS actually read by the verifier
and snapshots every checked Float64 solution component. The saved reference
must come from a trusted run of the intended workflow. File provenance and
the association between a program and a MathDoc report remain caller responsibilities.

Problem SHA-256 covers a dense/CSR tag, dimensions, logical row-major dense
entries or canonical CSR offsets and (column,value) pairs, followed by RHS
values. Each word uses eight little-endian bytes. Dense NumC and typed views
with identical logical bits compare equally. Sparse verification uses the
canonicalized input. The tags deliberately distinguish dense and sparse runs.
Hashing adds one linear pass through the representation and RHS. An immutable
hex string stores the checked result at 16 characters per element, capped at
32,768 components, with charged encoding scratch. Structured, spectral and
distributed verification continue to emit measurement-only receipts.

Bound replay requires two passing bounded residuals at the same criterion
and threshold, an exact problem digest match, and, for every component,
`abs(x_ref-x_run) <= threshold * max(1,abs(x_ref),abs(x_run))`.
A different solution of a singular system can pass its own residual and
still fail replay. Build and worker identity comparisons are reported
separately. Legacy readers can continue producing and consuming schema 1.


## Validation

```sh
make test test-reference test-host test-python
make sanitize
make format-check check-generated
ARDA_BIN="$PWD/arda" PYTHONPATH=tests python -m unittest notebook_imladris -v
```

### Ubuntu 24.04 release acceptance

The release gate ran as an unprivileged user on a fresh Ubuntu 24.04.5
LTS x86-64 container from the official image
`ubuntu@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b`.
The implementation commit `7cb3887` (tree
`131d119be57ecb9ce612716f5bf5f8a4cad3e548`) was archived before building
with GCC 13.3 and Python 3.12.3. Build and project files were written to
a temporary filesystem.

1. Created a new project manifest for `science.arda`, imported the
   Matrix Market matrix and ran a separate `arda test` that checked
   every component and the solver residual.
2. Solved the system with Arda and independently with SciPy 1.17.0.
   The Arda solution was `[1, 2, 3]`, with relative residual zero and
   agreement with SciPy within `1e-13` relative tolerance.
3. Exported static formulas, profiling and benchmark JSON, an HTML
   report, a plan with 24 bytes of output and zero workspace, and a
   checksummed reproduction manifest. Reloaded the manifest, verified
   both approved inputs and rejected the matrix after a byte change.
4. Created two byte-identical source bundles, extracted one into a
   separate project directory and supplied the input matrix again.
   The restored project passed its test and reproduced the original
   solution and reports. The generated Slurm template passed `sh -n`.

| Ubuntu build | Regression tests | Numerical references |
| --- | ---: | ---: |
| GCC portable | 407 passed, 2 optional skips | 107 passed, 12 LAPACK skips |
| GCC ASan/UBSan/LSan | 406 passed, 3 optional skips | — |
| OpenBLAS/LAPACK | 407 passed, 2 optional skips | 119 passed |

Open MPI 4.1.6 passed all 23 local tests, including reports from both
ranks of the profiling case. The static and shared C host tests, five
Python interop tests, Jupyter protocol test, formatting, embedded source
checks and generated MathML all passed.

This gate covers the scientific developer workflow on Ubuntu. Physical
storage and laptop measurements are tracked in the final pre-1.0
acceptance. [CPU tutorial](#cpu-tutorial--solve-a-three-cell-steady-state-balance)

### 0.27.3–0.27.4 cloud results

| Cloud build | Regression tests passed | Numerical reference tests passed |
| --- | ---: | ---: |
| GCC portable | 407, 2 optional skips | 107, 12 LAPACK skips |
| GCC ASan/UBSan/LSan | 406, 3 optional skips | 107, 12 LAPACK skips |
| OpenBLAS/LAPACK | 407, 2 optional skips | 119 |

Open MPI passed 23 local tests, including profiling two ranks. PoCL
passed six OpenCL CPU tests. Static and shared host ABI, Python
interop, generated sources, native MathML and C formatting passed.
A real Jupyter client rendered a documentation cell with a
side-effect sentinel and confirmed that the session had not executed
the cell body. The Slurm template passed the shell syntax check.
The cloud has one NUMA node and uses a single MPI host.

The CPU example ran from a freshly copied project on Debian 13. Arda
and SciPy 1.17.0 returned `[1, 2, 3]`. Arda reported relative residual
0 and produced the plan, manifest and HTML report. With GCC 14.2
`-O2`, one pinned CPU on an Intel Xeon Platinum 8573C, two warmups and
nine samples, the median runtime including report I/O was 3.17 ms
(2.67–7.16 ms). The child launch median including profiling overhead
was 7.65 ms. The median peak RSS was 2.34 MiB and the peak budgeted
tensor memory was 120 bytes. These are end-to-end timings of the
small tutorial. The Ubuntu release gate is recorded above. The
roadmap tracks physical hardware runs before 1.0.

### 0.27.2 cloud results

| Cloud build | Regression tests | Numerical reference tests |
| --- | ---: | ---: |
| GCC portable | 401 passed, 2 optional backend skips | 107 passed, 12 LAPACK skips |
| GCC ASan/UBSan/LSan | 400 passed, 3 optional backend skips | 107 passed, 12 LAPACK skips |
| OpenBLAS/LAPACK | 401 passed, 2 optional backend skips | 119 passed |

The Open MPI/OpenCL build passed 22 local MPI tests and six device tests
with the PoCL CPU provider. Static and shared host ABI, five Python
interop tests, generated sources, MathML and C formatting passed. The
ASan build passed the static host ABI tests and used executable
fallback for Python tooling.

On the cloud Intel Xeon Platinum 8573C host a 3,180-byte module with
100 simple functions was
checked and tokenized 75 times per path on one pinned CPU. The median
was 7.08 ms with the executable subprocess path and 1.35 ms through the
shared C frontend, a 5.2× change. Both paths returned identical token
records. This measures check plus tokenization, excluding the full
editor protocol and rendering. The cache tests confirm a warm run
reuses the same files and that source changes or cache tampering cannot
reach execution through the locked run path.

The notebook test used ipykernel 7.4.0 and jupyter_client 8.10.0 over local
IPC. After warmup the Arda VM reported 46,049 managed bytes for every
measured cell. Three process RSS samples ranged from 45.8 to 45.9 MiB.
The client verifies
persistent state, syntax errors and instruction-limit recovery before
running 120 allocating cells. The package regression tests verify
transitive dependencies, deterministic archives, relaunch after
extraction and rejection of changed sources before execution.
[CLI, package, debugger and LSP tests](../tests/test_imladris.py) · [Notebook test](../tests/notebook_imladris.py)
