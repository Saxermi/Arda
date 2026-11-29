# Arda 0.26.5 — Distributed training and ML reports

*Development codename: Ainulindalë*

## Synchronous CPU training

The `distnn` module uses an optional `MPI=1` build. Initialize MPI once
and call collective operations in the same order on all ranks of the
communicator.

| Call | Contract |
| --- | --- |
| `distnn.start(comm, model[, seed, options])` | Rank zero supplies an ordered `{"parameters": [...], "state": nil}` map, an AdamW checkpoint map, or a path to an `nn.save` checkpoint. The other ranks may pass `nil`. The step, moments, model tensors, seed and options are synchronized from rank zero. |
| `distnn.partition(comm, count)` | Returns the rank's half-open bounds for the same global sample count. The first ranks receive one extra sample when division leaves a remainder. |
| `distnn.step(comm, replica, local_samples[, objective])` | Calls `objective(active_parameters)` for nonempty local batches. The callback returns the **mean loss over that rank's examples**. The result contains a fresh `replica`, the global mean `loss` and the global `samples`. |
| `distnn.save(comm, path, replica[, max_bytes])` | Rank zero writes an atomic checksummed NN checkpoint. Every rank participates and observes save failure. |

For rank $r$ with $n_r$ examples and local mean gradient $g_r$, the global
gradient is $\sum_r(n_r/N)g_r$ with $N=\sum_r n_r$. The same weights are
used for the reported loss. A rank without samples contributes zero and
does not call the objective. An empty global batch raises an error.
Each rank applies AdamW to the same reduced gradients using an identical
model and state. Reduction order can change Float64 rounding across rank
counts. Within a given run, replicas use matching numeric implementations.

Parameter and optimizer moment tensors in a replica are read-only views.
Pass the replica maps returned by the collective calls without editing
their lists or configuration. Objective callbacks use rank-local code and
data. Errors during local objective evaluation, buffer preparation,
optimizer updates and root checkpoint I/O are exchanged before peers
advance. The exception carries the lowest failing rank and the stage,
with the original error available locally. Failed steps leave the caller's
replica available for a retry. MPI process or transport failure is outside
this recovery contract.

The root seed defines model initialization and can identify a reproducible
global sample order. Seed random work by global sample identity when
changing the number of ranks. Independent rank-local random streams can
change the workload when the partition changes. The existing NN checkpoint
stores the weights, AdamW hyperparameters, moments and step. Supply the seed
and any data cursor from the run metadata when restarting. Only rank zero
needs access to the checkpoint file.

Training is Float64 with a complete parameter and optimizer replica per
rank. Each iteration reduces one vector per parameter tensor and several
scalar values for status, counts and the loss. Activation memory scales
with the local batch. Parameters and AdamW moments still occupy $O(P)$
storage on every rank for $P$ parameter values. Grouping small gradients
into larger buffers could lower collective latency at the cost of packing
and temporary storage. Sharding gives a different memory and communication
trade-off and needs a distributed optimizer and checkpoint contract.
[Independent MPI tests](../tests/mpi_ml.py) · [MPI all-reduce](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node136.htm) · [Horovod](https://arxiv.org/abs/1802.05799) · [PyTorch fully-sharded data parallel](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

## Static equations and observed reports

`getTex()` and `mathdoc.getMathML` cover `nn.linear`, `nn.conv2d`,
`nn.layer_norm`, `nn.attention`, `nn.mse`, `nn.cross_entropy`, `ad.vjp`
and `distnn.step`. The registry provides formulas, assumptions and
algorithm descriptions without executing a callable. Where a detail level
has a documented formula, request it with `getTex(level)`. The attention
callable computes single-head, unmasked scaled dot-product attention on
Float64 matrices. Its tensor operations support automatic differentiation.
[Attention reference](https://arxiv.org/abs/1706.03762) · [MathDoc regression tests](../tests/test_mlreport.py)

```arda
import ad
import distnn
import mathdoc
import nn

print(nn.attention.getTex())
print(ad.vjp.getTex(3))
mathdoc.export(distnn.step,"training-formula.md","markdown")
```

- `mlreport.training(parameters, loss_curve, samples, seconds[, tolerances, ranks, seed])`
  records the parameter count and bytes, rank count, measured sample rate,
  run seed, and up to 2,048 ordered scalar loss observations. Memory counters
  describe the local VM where the report is constructed.
- `mlreport.inference(session, prefill_tokens, prefill_seconds, decode_tokens, decode_seconds[, ttft_seconds, tolerances])`
  records prefill and decode rates separately and captures the configured
  Llama context, parameter count, position, memory and I/O counters. Tied
  storage is counted once, and quantization changes storage independently
  of the parameter count. The caller measures the stages and defines the
  TTFT boundary. Omitted TTFT and empty-stage rates are `nil`.

Tolerances are named nonnegative scalar thresholds supplied by the caller.
Reports store summary values, not tensors. Persist a report with
`experiment.save(path, report)` to reuse its bounded, atomic manifest
format. [Training example](../examples/nn_distributed.arda) · [Measured inference example](../examples/llm_generate.arda)

## Single-host training comparison

The example trains a 3–12–1 tanh regressor on 193 samples, using 80
AdamW updates and seed 2605. It evaluates 32 separate samples. Each run sees
the same global batches, with balanced contiguous rank partitions.
Parameters and the final loss agree at Float64 rounding scale.

| MPI ranks | Training time, median | Aggregate samples per second | Rank-zero peak budgeted tensors | Held-out RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 40.53 ms | 381,000 | 107.3 KiB | 0.076145 |
| 2 | 23.99 ms | 643,000 | 56.3 KiB | 0.076145 |
| 4 | 50.30 ms | 307,000 | 30.8 KiB | 0.076145 |

The mean training loss fell from 0.635945 to 0.006304 for all three layouts.
Timings are medians over seven independent launches on the same Linux
x86-64 Intel Xeon Platinum 8573C cloud host with a two-CPU quota. The
build used GCC 14.2.0 `-O2`, Open MPI 5.0.7 and one numerical thread per
rank. The time covers training from the first update through the last and
takes the maximum elapsed time across ranks. It excludes MPI launch,
initialization and report publication. Four oversubscribed ranks ranged
from 29.8 to 81.2 ms. Tensor peaks describe rank zero and exclude process
RSS. These are single-host measurements.

```sh
make MPI=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mpirun --oversubscribe -n 2 ./arda examples/nn_distributed.arda
make MPI=1 MPIEXEC_FLAGS=--oversubscribe test-mpi
```

The example writes the measured `distnn-training.exp` and the static
`distnn-training.md`. Release-scale measurements on physical hardware are
scheduled for the final acceptance. [Hardware matrix](../ROADMAP.md#physische-laptop-tests-vor-10)

## Cloud checks

| Build | Regression tests | Numerical references |
| --- | ---: | ---: |
| Portable | 391 passed, 2 optional backend skips | 107 passed, 12 LAPACK skips |
| Portable ASan/UBSan/LSan | 391 passed, 2 optional backend skips | 107 passed, 12 LAPACK skips |
| OpenBLAS/LAPACK | 391 passed, 2 optional backend skips | 119 passed |

The OpenMPI/OpenCL build passed 22 single-host MPI tests and six OpenCL
CPU/device tests. The focused distributed training tests also passed in
an ASan/UBSan MPI build with MPI provider leak detection disabled. The
distributed checks compare global mean loss, model
parameters, both AdamW moments, and restart continuation at one, two and
four ranks with the serial full-batch path. Cases include batches of
five and three samples, uneven shards, an empty shard, and retry after
rank-local callback, optimizer or checkpoint errors. The combined L2
difference of parameters and moments over the serial comparison was below
$10^{-12}$. The new attention reference independently checks its forward
result and query, key and value gradients against NumPy. Static and shared
host ABI tests, five Python interop tests, C formatting, generated sources
and MathML checks also passed.

For the TinyLlama 1.1B GGUF with context 64, Arda 0.26.5 matched all prompt
token IDs and all four greedy IDs on the shared continuation against
llama.cpp b6000. Arda's resident, mapped and streamed logits were identical.
The maximum cross-engine logit difference was 0.479 (acceptance limit 0.55)
with RMS 0.0758. An independent measured-report run of the streamed example
recorded 1,100,048,384 parameters, 2.51 prefill tokens/s, 0.744 decode
tokens/s and 1.995 seconds to the first token after tokenization. This run
used a five-token prompt, 11 further decode evaluations, the warm cloud
file cache and one pinned logical CPU.
[Inference fixture and reproduction](AINULINDALE_INFERENCE.md#reproduction-and-sources)
