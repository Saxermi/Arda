# Arda

Arda is a research-driven, CPU-first programming language for scientific computing. It is designed for students running numerical projects on ordinary laptops, including systems with limited RAM or without a dedicated GPU. Use it to solve equations, simulate physical systems, and inspect the mathematical assumptions and numerical checks behind a result.

The standalone C11 runtime includes numerical arrays, sparse and matrix-free operators, simulation tools, and selected file-backed kernels with explicit workspace budgets.

[Quick start](#quick-start) · [Examples](#examples) · [Numerical contracts](#what-runs-on-the-portable-build) · [Develop](#develop-and-embed) · [Arda 1.0.0](#arda-100)

## Quick start

Build on Ubuntu or Debian with a C toolchain, Make, Git and Python 3.11 or newer. The portable configuration requires neither BLAS nor MPI.

```sh
sudo apt install build-essential git python3
python3 --version
git clone https://github.com/Saxermi/Arda.git
cd Arda
make -j2
./arda --version
```

Use `make -j1` to limit concurrent compiler processes. On distributions that ship an older default Python, select an installed Python 3.11+ with `make PYTHON=/path/to/python3` and use the same interpreter for the companion tools.

Save this English-syntax program as `solve.arda`. The verifier recomputes a residual bound for the supplied candidate and checks it against the requested tolerance.

```arda
import numc as n
import solver as s

let a = n.array([[3, 2], [1, 2]])
let b = n.array([7, 5])
let x = n.solve(a, b)
let receipt = s.verify(a, b, x, {"tol": 1e-12})["verification"]

if receipt["verified"]:
    print("Verified solution:", n.tolist(x))
else:
    raise {"code": "verification", "message": "residual exceeded tolerance"}
```

```sh
./arda check solve.arda
./arda solve.arda
```

Expected output from the second command is `Verified solution: [1, 2]`. Run `./arda repl` for an interactive session; enter `:quit` to exit. The [Wiki](https://github.com/Saxermi/Arda/wiki) collects language and module guides.

## Examples

### Simulate heat diffusion and plot the result

[diffusion.arda](examples/quickstart/diffusion.arda) evolves a sine-mode temperature profile in one dimension with zero-temperature boundaries. It checks the relative error against the analytic solution and uses Arda's `plot.svg` to export the final profile. Run it from a scratch directory so its two output files stay there.

```sh
repo=$PWD
out=$(mktemp -d)
(cd "$out" && "$repo/arda" "$repo/examples/quickstart/diffusion.arda")
printf 'Open %s/temperature.svg\n' "$out"
```

![Final temperature profile rising from the first interior node to the center and falling symmetrically](docs/images/heat-diffusion.svg)

### Read formulas and estimate cost with MathDoc

[mathdoc.arda](examples/quickstart/mathdoc.arda) calls `getTex()` on a native solver and on a user-defined kinetic-energy function. These static queries return LaTeX without executing the inspected functions. The script also uses `getCost()` to estimate arithmetic and output bytes from matrix shapes.

```sh
./arda examples/quickstart/mathdoc.arda
```

![Captured MathDoc output for Ax=b and kinetic energy, followed by 48 estimated scalar FLOPs and 96 output bytes](docs/images/mathdoc-output.png)

MathDoc coverage depends on the function and query level. Measured runtime and peak process memory come from profiling. For supported problems, `mathdoc.export` can attach a numerical receipt, and opt-in schema-2 replay can bind a checked result to explicit problem inputs. [MathDoc contracts](research/implemented/mathdoc.md) · [Replay and reporting](docs/IMLADRIS_TOOLS.md#versioned-scientific-replay-records)

### Train a small physics-informed model on the CPU

[poisson_pinn.arda](examples/poisson_pinn.arda) trains an eight-unit network on a one-dimensional Poisson problem. It prints the initial loss, forcing residual, and relative solution error. It checks the predicted boundary values and compares the learned profile with both the analytic sine solution and Arda's grid solver.

```sh
./arda examples/poisson_pinn.arda
```

See the [scientific ML guide](docs/AINULINDALE_SCIML.md) for the trial function and reference results.

## What runs on the portable build

| Task | Where to start |
| --- | --- |
| Dense and sparse linear algebra | `numc`, `linalg`, `sparse`, `linop`, and `solver`. Use structured operators or CSR when the problem structure warrants them. Check solver and verification support for the chosen representation. [Solver contracts](research/implemented/aule-solvers.md) |
| Simulation and optimization | `ode`, `pde`, `fem`, `sim`, `ad`, and `opt` cover documented time integration, PDEs, finite elements, differentiation and parameter fitting. [Simulation methods](research/implemented/ulmo-simulation.md) |
| Data larger than the working set | `tensor` opens supported typed files. `compute` provides selected buffered operations, including streaming statistics and reductions. Workspace budgets, process RSS and disk usage are separate. [File and plotting contracts](research/implemented/beyond-ram.md) |
| Reproducible scientific runs | `experiment` saves manifests. `mathdoc` exposes supported assumptions and reports, and `solver` recomputes applicable verification criteria. [Developer and reproducibility tools](docs/IMLADRIS_TOOLS.md) |
| Small differentiable models | `nn` and `sciml` provide tensor autodiff, training and selected scientific layers. [Training contracts](docs/AINULINDALE_NN.md) |

Optional builds add OpenMP for selected kernels, CBLAS/LAPACK for supported dense operations and decompositions, and MPI for documented distributed workflows. Device and LLVM builds have separate prerequisites and support limits. [Backend contracts](research/implemented/cpu-compute.md) · [MPI and device scope](docs/ANCALAGON_HPC.md)

## Develop and embed

Use `arda check`, `fmt`, `doc`, `profile` and `debug` to inspect programs. The project tools can lock content-addressed local packages and specify a working directory for runs. The [developer tools guide](docs/IMLADRIS_TOOLS.md) covers the CLI, debugger, editor integration and notebooks.

```sh
make -j2 test check-generated
make test-host test-install
make sanitize
```

Tests run locally. Optional numeric reference tests use [the development requirements](requirements-dev.txt) and `make test-reference`. See the [contribution guide](CONTRIBUTING.md) for the repository policy.

Install into a user-writable prefix with `make install PREFIX="$HOME/.local"`. The prefix contains the CLI, matching tools, public C header, static and shared libraries, and Python adapter. The [embedding guide](docs/EARENDIL_INTEROP.md) documents ABI 1, ownership and buffer leases.

| Source area | Entry point |
| --- | --- |
| Runtime, VM and native kernels | [src](src) |
| Standard modules and generators | [lib](lib) · [tools](tools) |
| Public C and Python interfaces | [include/arda.h](include/arda.h) · [python](python) |
| Examples and algorithm references | [examples](examples) · [research](research) |

## Arda 1.0.0

Arda 1.0.0 defines the supported language, tools, numerical APIs, and C ABI 1
in the [stable API inventory](docs/reviews/STABLE_API_0.29.md). See the
[changelog](CHANGELOG.md#100) for changes and upgrade notes.

The [published validation report](docs/reviews/evidence/results/release-validation.md) identifies the tested revision, configurations and workload sizes. It covers portable and sanitizer checks, optional CPU backends, single-host MPI, replay between two machines, and synthetic 20 GiB statistics and reduction under a 128 MiB process address-space limit. The measurements apply to those workloads and configurations.

The [1.0 API inventory](docs/reviews/STABLE_API_0.29.md) defines compatibility at the level of documented entry points, representations and configurations. Full-size storage trials, additional platforms, multi-node MPI qualification and the remaining independent review and usability work are deferred under the [scoped release decision](docs/reviews/DECISION_REGISTER.md#scoped-10-release). Before publishing 1.0, the release gate requires checks of the exact archive, installation and ABI.

## Toward Arda 2.0

Priorities after 1.0 include broader platform and storage qualification,
independent feedback on the learning workflows, and more opportunities to
run scientific problems with bounded working memory. The
[development roadmap](ROADMAP.md) tracks proposals and their evidence goals.
Valinor is the development codename for the 0.29 release-candidate milestone.

Run only trusted programs. Standalone scripts can access files with the process's permissions. Solver convergence and numerical error depend on the problem, representation and criterion. [Runtime and resource contracts](docs/PALANTIR_RUNTIME.md)

## License and attribution

Arda is distributed under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for optional backends and development dependencies and [CITATION.cff](CITATION.cff) for research citations.

Arda's naming conventions and optional Elvish-inspired syntax draw inspiration from the works of J. R. R. Tolkien. Arda is an independent project and is not affiliated with or endorsed by the Tolkien Estate or any associated rights holders.
