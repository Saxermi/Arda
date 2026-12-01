# Cycle 001 evidence index

Review fixtures live in `reproductions/`. `reference-calculations/` contains independent analytic and numerical checks. `validation-scripts/` contains repeatable validation and registry checks. `results/` retains command output from scoped experiments and the official suite on the pinned Git revision. The [cycle summary](../cycles/001/SUMMARY.md) records what each result supports.

## Environment and baseline procedure

Use clean source for `330e94ce1c850e5c01b0154a21b89b9c42383574`. Use Linux x86-64 with a C11 compiler, Python 3.12 or another supported version, and the optional dependencies relevant to the selected features. Cycle 001 used Debian 13, GCC 14.2.0, glibc 2.41, NumPy 2.3.5, SciPy 1.17.0 and JAX 0.12.1. Record compiler flags and dynamic linkage. Install dependencies in an isolated environment. The review used Debian upstream OpenBLAS and MPI development packages extracted to a scratch prefix and linked the selected provider explicitly.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
make -j2 all
./arda --version
make test test-reference test-host test-python check-generated
make format-check check-mathml
make fuzz
ARDA_BIN="$PWD/build/blas0-lapack0-sanitize0/arda" \
  python3 -m unittest discover -s tests -p 'notebook_imladris.py' -v

make -j2 SANITIZE=1 build/blas0-lapack0-sanitize1/arda
(
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1
    export ARDA_BIN="$PWD/build/blas0-lapack0-sanitize1/arda"
    python3 -m unittest discover -s tests -p 'test*.py' -v
    python3 -m unittest discover -s tests -p 'reference_*.py' -v
    make SANITIZE=1 FUZZ_CASES=160 fuzz
)

make -j2 BUILD=build/review-openblas BLAS=1 LAPACK=1 OPENMP=1 VECMATH=1 FFI=1 \
  build/review-openblas/arda test-host test-python
ldd build/review-openblas/arda
ARDA_BIN="$PWD/build/review-openblas/arda" python3 -m unittest discover -s tests -p 'test*.py' -v
ARDA_BIN="$PWD/build/review-openblas/arda" python3 -m unittest discover -s tests -p 'reference_*.py' -v
OMPI_MCA_rmaps_default_mapping_policy=:oversubscribe MPIEXEC_FLAGS=--oversubscribe \
  make -j2 MPI=1 BUILD=build/review-mpi test-mpi
```

Provide a `PATH` containing clang-format 19.1.7 and Python with latex2mathml 3.81.1 for generation checks. Notebook protocol work used ipykernel, psutil and jupyter_client in the review environment. Full reference counts require JAX CPU, gguf and safetensors alongside NumPy/SciPy. If the system has more than one BLAS provider, set the test environment's library search order to the intended OpenBLAS build and retain `ldd` output. Selectively narrower specialized probes in the numerical report record the provider they actually used. [Environment details](results/environment.txt) · [Optimized linkage](results/openblas-linkage.log)

## Independent checks and result interpretation

- [Language](../cycles/001/LANGUAGE.md) links scalar and embedded-locale scenarios.
- [Numerical](../cycles/001/NUMERICAL.md) links exact-rational least-squares and descriptive-statistics calculations, binary IFFT checks and analytic scientific workflows.
- [Runtime reliability](../cycles/001/RUNTIME_SAFETY.md) links managed heap, module session, host allocation/status and LU budget checks.
- [HPC](../cycles/001/HPC.md) links accuracy-matched kernel, measured provider/thread, file-I/O and local MPI experiments.
- [Verification](../cycles/001/VERIFICATION.md) links the exact eigenpair oracle and publication test.
- [Developer experience](../cycles/001/DEVELOPER_EXPERIENCE.md) links installation, projects, LSP and C/Python interoperability.
- [Coherence](../cycles/001/COHERENCE.md) links independent typed-representation and distributed report checks. Its synthesis follows the independent specialist passes.

The complete test counts are in the [validation matrix](../VALIDATION_MATRIX.md). Initial missing optional packages affected preliminary runs. Full reference and notebook logs reflect the later isolated dependency setup. A skipped configuration remains unverified. All performance and resource claims use the configurations recorded with the result. [External follow-up](../EXTERNAL_VALIDATION.md)
