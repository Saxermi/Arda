# Arda 0.26.5 cloud acceptance

*Development codename: Ainulindalë*

The 0.26 candidate covers CPU neural networks, Llama GGUF inference,
bounded weight access, low-rank fine-tuning, Scientific ML, distributed
training and ML reports. The merge candidate targets the portable CPU build and optional MPI on
Linux. Physical hardware measurements are grouped in
the final pre-1.0 matrix. [Roadmap and hardware matrix](../ROADMAP.md#physische-laptop-tests-vor-10)

## Coverage

| Milestone | Acceptance evidence |
| --- | --- |
| 0.26.0 | Float64 regression, MLP and Transformer training, plus independent NumPy checks of layers, losses, tiled convolution, optimizer state and checkpoint restart. [Training reference](AINULINDALE_NN.md) |
| 0.26.1–0.26.2 | CPU Llama tokenizer, logits and greedy token comparisons with llama.cpp. Resident, mapped and streamed execution agree in the same build. The bounded streaming window and cache have measured I/O, context and memory counters. [Inference reference](AINULINDALE_INFERENCE.md) |
| 0.26.3 | Frozen Float64 and packed Q4/Q8 LoRA, adapter restart and activation offload. Adafactor and packed AD derivatives checked against independent numerical references. [Fine-tuning reference](AINULINDALE_SCIML.md#0263-fine-tuning) |
| 0.26.4 | Neural ODE, inverse heat, Poisson PINN, a fixed spectral heat surrogate and a Fourier Neural Operator. The FNO is checked at unseen diffusivities and at a second grid resolution. [Scientific ML reference](AINULINDALE_SCIML.md#0264-scientific-ml) |
| 0.26.5 | Sample-weighted CPU training on 1, 2 and 4 local ranks, compared to a full-batch serial run. Uneven and empty shards, checkpoint recovery, static ML formulas and bounded reports are tested. [MPI and reporting reference](AINULINDALE_DISTRIBUTED.md) |

## Results

| Build from the clean source archive | Regression tests | Numerical references |
| --- | ---: | ---: |
| GCC 14.2 portable | 391 passed, 2 optional backend skips | 107 passed, 12 LAPACK skips |
| GCC 14.2 ASan/UBSan/LSan | 391 passed, 2 optional backend skips | 107 passed, 12 LAPACK skips |
| OpenBLAS/LAPACK | 391 passed, 2 optional backend skips | 119 passed |

The Open MPI/OpenCL build passed 22 single-host MPI tests and six OpenCL
CPU/device tests. The LLVM/OpenMP build passed 18 focused backend and ML
tests. All five Scientific ML examples also passed under sanitizer and GC
stress. The static and shared host ABI tests and all five Python interop
tests passed. C formatting, embedded library sources and generated
MathML passed their consistency checks.

The clean-archive examples reproduced the regression, MLP, Transformer
and all five Scientific ML cases. The LoRA workload reached held-out
RMSE 0.000180 with 152 trainable values and confirmed that the base
weights remained byte-identical. The periodic FNO achieved relative
L2 medians of 1.63% on the 24-point grid and 2.18% on the 48-point grid.
The distributed training example reached the same printed held-out
RMSE of 0.076145 at 1, 2 and 4 ranks and exported both reports.

| GGUF fixture | Maximum absolute logit difference versus llama.cpp | Acceptance limit |
| --- | ---: | ---: |
| TinyStories 260K Float32 | 0.000004921 | 0.000010 |
| TinyStories 15M Q4_0 | 0.272014 | 0.35 |
| TinyStories 15M Q8_0 | 0.307501 | 0.40 |
| TinyLlama 1.1B Q4_0 and Q6_K | 0.478822 | 0.55 |

All four models matched the prompt token IDs and four of four greedy
tokens on the shared continuation in the three Arda weight modes. The
resident, mapped and streamed logits were bitwise equal within this
build. Comparisons used a single pinned logical CPU and context 64.
This pass checked correctness while other local tests ran. Dedicated
time, memory and I/O measurements are recorded in the milestone reports.
[Inference measurements](AINULINDALE_INFERENCE.md#out-of-core-measurement) · [Training and reporting measurements](AINULINDALE_DISTRIBUTED.md#single-host-training-comparison)

## Reproduce the checks

Build from a versioned Git source archive in a clean directory. The 0.26
ML implementations and generated sources were tested from commit
`3a50b89047be2278ff30165b2c5f083d6c6fbd74` on Linux x86-64. The commands
below use independent build configurations for the optional backends.
The NumPy and SciPy dependencies are listed in `requirements-dev.txt`.
An installed JAX CPU provider enables the additional AD references.

```sh
git archive --format=tar.gz --prefix=Arda-0.26.5/ HEAD -o Arda-0.26.5.tar.gz
tar -xzf Arda-0.26.5.tar.gz
cd Arda-0.26.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

make test test-reference test-host test-python
make sanitize
make BLAS=1 LAPACK=1 test test-reference
make MPI=1 OPENCL=1 MPIEXEC_FLAGS=--oversubscribe test-mpi
make format-check check-generated check-mathml
```

The Llama comparisons use the optional reference helper from llama.cpp b6000
and the SHA-256-verified GGUF files listed in the inference report. Run the
NN and Scientific ML examples without model downloads. The MPI example
writes both its experiment manifest and a static formula report.
[Inference reproduction](AINULINDALE_INFERENCE.md#reproduction-and-sources) · [Training example](../examples/nn_distributed.arda)

## Deferred workloads

Cold and warm physical SSD behavior, energy, thermals and the 7B GGUF
run are scheduled for the final hardware acceptance. The MPI measurements
here cover one host. Model/tensor/pipeline parallelism, optimizer sharding
and 70B disk-backed inference remain research workloads.
[Physical tests before 1.0](../ROADMAP.md#physische-laptop-tests-vor-10)
