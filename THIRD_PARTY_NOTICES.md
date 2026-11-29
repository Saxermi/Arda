# Third-party notices

Arda's own source and documentation are distributed under the [MIT License](LICENSE). This inventory covers the 0.14.3 source tree, build options and local scientific validation. The repository's native scientific sources and generated Arda library headers were inspected for reuse declarations. No vendored third-party numerical implementation was identified in that inventory. Historical algorithm provenance is tracked in the [research directory](research/README.md).

## Runtime and optional numerical providers

| Component | Use in Arda | License and distribution |
| --- | --- | --- |
| Platform C and math libraries | The default build uses C11 and links `-lm` for elementary functions and scalar math. | Provider-specific. Check the concrete platform runtime when redistributing it. |
| CBLAS provider | Optional `BLAS=1` links system `-lblas` and calls `cblas_dgemm`. OpenBLAS was used in local evaluation. | The OpenBLAS top-level license is BSD 3-Clause. Preserve the applicable upstream and component notices if distributing its code or binaries. Other providers have their own terms. [OpenBLAS 0.3.29 license](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.29/LICENSE) |
| LAPACK provider | Optional `LAPACK=1` links system `-llapack -lblas` and calls `dgesv`, `dsyev`, `dgeev`, and `dgesvd`. | Reference LAPACK uses BSD-style redistribution terms, including its attribution and disclaimer. Check the actual implementation and ABI supplied by the packaging environment. [Reference LAPACK 3.12.1 license](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/LICENSE) |

The Makefile links libraries installed in the build environment. For a package that bundles libraries, verify the exact binary, upstream revision, transitive components and applicable notices. Keep the notice files required by each component with that distribution. [Build configuration](Makefile)

The optional `VECMATH=1` build links the system GNU C Library vector math library. Arda calls its x86-64 vector ABI through original adapters. Provider versions and redistribution terms follow the installed GNU C Library. [GNU C Library licensing](https://www.gnu.org/software/libc/)

The optional `OPENMP=1` build uses the compiler-supplied OpenMP runtime. The GCC build links GNU libgomp. Its runtime terms include the GCC Runtime Library Exception. [GNU libgomp](https://gcc.gnu.org/projects/gomp/) · [GCC Runtime Library Exception](https://www.gnu.org/licenses/gcc-exception-3.1.html)

The optional `HWLOC=1` build links the installed hwloc 2.x library for topology discovery.
Arda does not vendor hwloc source. Preserve the upstream BSD 3-Clause notices when distributing
the library. The prefetch worker uses the platform POSIX threading implementation.
[hwloc license](https://www.open-mpi.org/projects/hwloc/license.php)

The optional `FFI=1` build links the installed libffi library for
host-registered scalar calls. Arda ships its own adapter and uses the
public libffi interface. Preserve libffi's upstream notice when
redistributing the library. [libffi 3.4.8 license](https://github.com/libffi/libffi/blob/v3.4.8/LICENSE)

The optional `MPI=1` build compiles and links through the installed MPI
provider's compiler wrapper. Open MPI 5.0.7 was used in the cloud tests.
Arda uses the MPI C interface and ships no provider code. Preserve the
applicable Open MPI and dependency notices if redistributing the provider.
[Open MPI 5.0.7 license](https://github.com/open-mpi/ompi/blob/v5.0.7/LICENSE)

The optional `LLVM=1` build links the system LLVM library. Arda calls the
LLVM C API for verification, optimization, object emission and ORC loading.
LLVM 19.1.7 is licensed under Apache 2.0 with LLVM exceptions. Preserve the
applicable upstream notices when redistributing the library.
[LLVM 19.1.7 license](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/LICENSE.TXT)

The optional `OPENCL=1` build links an installed OpenCL ICD loader. The
Khronos OpenCL headers use Apache 2.0. The Debian ocl-icd loader used in
validation uses BSD 2-Clause. PoCL 6.0 is used as a CPU OpenCL test
provider and has an MIT-licensed core with component-specific notices.
Arda ships original kernel sources. [Khronos headers](https://github.com/KhronosGroup/OpenCL-Headers/blob/v2025.07.22/LICENSE) · [ocl-icd](https://github.com/OCL-dev/ocl-icd) · [PoCL license](https://github.com/pocl/pocl/blob/v6.0/LICENSE)

The additional MPI validation provider is MPICH 4.2.1. Its redistribution
terms and component notices accompany the provider. [MPICH copyright](https://github.com/pmodels/mpich/blob/v4.2.1/COPYRIGHT)

## Local development and comparison tools

| Component | Use | License source |
| --- | --- | --- |
| Python 3 and its standard library | Build-time header generation, local tests, benchmark harnesses and the optional developer CLI and language server. | Python Software Foundation and historical notices. [Python license](https://docs.python.org/3/license.html) |
| latex2mathml 3.81.1 | Optional developer generator for the native presentation MathML table. Arda ships the generated formulas. | MIT, copyright Ronie Martinez. [Upstream license](https://github.com/roniemartinez/latex2mathml/blob/3.81.1/LICENSE) |
| ipykernel and jupyter_client | Optional dependencies for the Arda Jupyter kernel and its local protocol tests. Installed separately. | BSD 3-Clause. [ipykernel license](https://github.com/ipython/ipykernel/blob/main/LICENSE) · [jupyter_client license](https://github.com/jupyter/jupyter_client/blob/main/LICENSE) |
| NumPy | Optional reference validation and benchmarks. Listed in `requirements-dev.txt`. | BSD 3-Clause for the NumPy project. Built packages can carry additional bundled notices. [NumPy 2.3.5 license](https://github.com/numpy/numpy/blob/v2.3.5/LICENSE.txt) |
| SciPy | Optional reference validation, Matrix Market comparison and solver benchmarks. Listed in `requirements-dev.txt`. | BSD 3-Clause for the SciPy project. Built packages can carry additional bundled notices. [SciPy 1.17.0 license](https://github.com/scipy/scipy/blob/v1.17.0/LICENSE.txt) |
| Eigen | External C++ baseline discussed for the 0.18 dense benchmark. It is not linked or required by Arda. | Eigen 3.4 is primarily MPL 2.0, with component terms described by the project. [Eigen licensing](https://gitlab.com/libeigen/eigen/-/blob/3.4.0/COPYING.README) |
| llama.cpp b6000 | Optional independent CPU comparison via `benchmarks/llama_reference.c`. | MIT, with additional notices for release binary components. [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/b6000/LICENSE) |

## Formats, references and project identity

Arda implements Matrix Market exchange against the NIST format description. The bibliography records scientific attribution and contains bibliographic metadata and links. Papers, reference implementations, standard text, model weights and input datasets have their own terms. For any future reuse, record the source revision, license, changes and notice requirements here. [Matrix Market](https://math.nist.gov/MatrixMarket/formats.html) · [Bibliography](research/REFERENCES.bib)

The Llama benchmarks use externally obtained TinyStories and TinyLlama GGUF files. The TinyLlama repository lists Apache-2.0. The inference guide records the artifact hashes and links to the upstream model terms. [Validation artifacts](docs/AINULINDALE_INFERENCE.md#reproduction-and-sources)

Literary inspiration is described in the README. Use original logos, artwork and documentation. Permission to use Arda under MIT applies to Arda's licensed material. [Project attribution](README.md#license-and-attribution)

Arda implements GGUF v3 and SafeTensors scalar tensor readers from the
format specifications. The optional local reference tests use the upstream
Python writers to create synthetic fixtures. The runtime has no dependency
on either writer. [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [SafeTensors format](https://github.com/safetensors/safetensors#format)

## Preliminary patent research

A targeted reading for planned quantization identified two application publications whose claims merit review if Arda adopts similar designs. Claim 1 of US20230350678A1 describes a single processor instruction that quantizes elements from input vector registers and packs them into an output register. Claim 1 of WO2025165444A1 describes a combination of codebook rank reduction, optimization against layer reconstruction error and quantization of a resulting factor. These specific combinations are design-review leads for future fused instructions or learned codebook compression. Arda 0.18.3 uses ordinary scalar software instructions to choose scales and pack integer codes. Its SIMD kernels decode those blocks and compute products. The implementation uses uniform scales computed from the largest absolute value in each block. Family status, territorial coverage and applicability remain unverified. [US application](https://patents.google.com/patent/US20230350678A1/en#claims) · [PCT publication](https://patents.google.com/patent/WO2025165444A1/en#claims)

Before integrating a concrete novel mechanism, search by its claim elements, check the relevant family and current status, and escalate credible unresolved overlap. A preliminary search cannot establish freedom to operate. [WIPO PATENTSCOPE](https://www.wipo.int/en/web/patentscope) · [EPO Espacenet](https://www.epo.org/en/searching-for-patents/technical/espacenet) · [WIPO patent FAQs](https://www.wipo.int/en/web/patents/faq_patents)
