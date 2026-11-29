# Arda 0.26.0 — CPU Neural Network Foundations

*Development codename: Ainulindalë*

`nn` trains small dense Float64 models through Arda's tensor operations and
automatic differentiation. The portable C11 build supports the examples.
Float64 inputs and parameters use the VM's tensor memory budget. Integer
classification labels contain zero-based class indices.

## Layers and metrics

| Call | Contract |
| --- | --- |
| `nn.linear(x, weights[, bias])` | Rank-two input `[rows, in]`, weights `[in, out]` and optional bias `[out]`. |
| `nn.conv2d(x, kernel[, bias, stride, padding])` and `nn.conv2d_tiled(x, kernel[, bias, stride, padding, tile_rows])` | NHWC images and contiguous HWIO kernels. Performs cross-correlation with zero padding and equal strides on both spatial axes. Stride defaults to one and padding to zero. |
| `nn.relu(x)`, `nn.tanh(x)` | Elementwise activation. ReLU uses zero derivative at zero. |
| `nn.layer_norm(x[, scale, bias, epsilon])` | Rank-two row-wise population variance and optional affine terms on the last axis. Epsilon defaults to `1e-5`. |
| `nn.softmax(logits)`, `nn.log_softmax(logits)` | Rank-two row-wise normalization using a maximum shift before exponentiation. |
| `nn.mse(predicted, expected)`, `nn.rmse(predicted, expected)` | MSE averages across the entire identically shaped tensor. RMSE returns a detached metric. |
| `nn.cross_entropy(logits, labels)`, `nn.accuracy(logits, labels)` | Cross-entropy averages over rows and gathers the true-class log probabilities. Accuracy resolves argmax ties to the lowest class index. |

Softmax uses `exp(z - max(z))` followed by division by the row sum.
Cross-entropy uses log-softmax so it can represent small true-class
probabilities through their logarithms. The row shift is detached on
the AD tape because it cancels algebraically in both operations.
Layer normalization computes the mean and then the mean square of
centered values. Inputs and intermediate results must stay within the
representable Float64 range. [Softmax error analysis](https://doi.org/10.1093/imanum/draa038) · [Layer normalization](https://arxiv.org/abs/1607.06450)

Convolution forms a packed `[N*Hout*Wout, Kh*Kw*Cin]` patch matrix
and reuses Arda's matrix multiply. The patch operation's AD edges
scatter contributions into the original input and skip zero padding.
This introduces a workspace proportional to the number of patches
times the patch width. The tiled version bounds that workspace and uses
its own AD node for derivative products.
[Independent direct convolution reference](../tests/reference_nn.py)

## Training and checkpointing

`nn.batches(features, targets, batch_size)` yields pairs of views along
the leading sample axis, including the final short batch. The input
order is preserved. `nn.parameters(values)` attaches AD leaves and
`nn.gradients(parameters)` reads gradients in the original order.

`nn.backward(loss, leaves)` retains gradients for those leaves and
consumes the output tape. With a positive `samples` argument, successive
calls accumulate the gradients of mean losses weighted by the sample
counts. For a new optimizer step, make fresh leaves or clear the
existing accumulators with `nn.zero_grad(leaves)`.

`nn.checkpoint(output, boundary[, second_boundary])` uses the existing
AD checkpoint mechanism to replay a supported pure elementwise region,
including ReLU. It exchanges stored intermediate activations for
additional work during backward. Use `ad.no_grad` around inference to
disable recording for operations on tracked inputs. [AD contracts](VILYA_RUNTIME.md#memory-efficient-backward-and-checkpoints)

`nn.sgd(params, grads, lr)` returns updated tensors. `nn.adam(params,
grads, state[, options])` and `nn.adamw` return maps with `parameters`
and `state` fields. The first call takes `nil` as the state. The options
are `lr`, `beta1`, `beta2`, `epsilon` and, for AdamW, `weight_decay`.
Adam defaults are `1e-3`, `0.9`, `0.999`, `1e-8` and zero decay.
AdamW defaults to `0.01` decay. Bias correction uses the stored step.
Beta values stay fixed for a given optimizer state. Updates allocate
new tensors so previous parameters and moments remain usable.
[Adam](https://arxiv.org/abs/1412.6980) · [AdamW](https://arxiv.org/abs/1711.05101)

`nn.save(path, parameters[, state, byte_limit])` publishes one
versioned, checksummed file. `nn.load(path[, byte_limit])` restores
the ordered tensor values, shapes and optional optimizer record.
It also checks the VM's tensor memory budget. The packed Float64
payload and the restored tensors overlap temporarily in memory.
The model architecture and data ordering are supplied by the caller.
Resume tests exercise the same next AdamW step after reloading.
[Persistence tests](../tests/test_nn.py)

## Provenance and cloud validation

The implementation composes Arda's existing tensor AD, GEMM, and
checkpoint format with original layer and optimizer orchestration.
The small encoder example uses single-head scaled dot-product attention,
residual connections and layer normalization. For this milestone,
the Float64 CPU path serves as a reference for future inference.
Research on Muon studies matrix-aware optimizer updates and optimizer
state costs in large language model training. Applying it here would
require matrix-specific update rules and a separate convergence study.
[Transformer paper](https://arxiv.org/abs/1706.03762) · [Muon scaling study](https://arxiv.org/abs/2502.16982)

The NumPy checks cover cross-entropy, its gradient and Hessian-vector
product at large logits, affine layer normalization, convolution on
a strided view, and multiple AdamW steps. Convolution gradients are
compared with central differences of an independent direct calculation.
GC stress exercises weighted accumulation and activation replay.
The model tests also cover file corruption, optimizer continuation,
invalid shapes and memory/disk budgets. [Numerical tests](../tests/reference_nn.py)

## Reproduce the training results

```sh
make
./arda examples/nn_regression.arda
./arda examples/nn_mlp.arda
./arda examples/nn_transformer.arda
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 benchmarks/nn_training.py
```

The three examples use deterministic synthetic data and starting parameters.
Regression fits `y = 3x - 2` with weighted SGD over uneven mini-batches.
The MLP classifies the sign of a product from two inputs with AdamW.
The encoder uses three context tokens to classify a separate query token
and trains with Adam. The NumPy baseline implements the same workloads
with vectorized forward passes and explicit backward formulas.
[Training benchmark](../benchmarks/nn_training.py)

### Cloud results

Linux x86-64 cloud, Intel Xeon Platinum 8573C, GCC 14.2 `-O2`, portable
Arda build and NumPy 2.3.5. Both paths were pinned to one logical CPU,
with one BLAS thread. Times are medians of seven whole training loops
after one warmup. Dataset construction and process startup are outside
the timed section. Peak tensor bytes are Arda's measured budgeted
high-water mark and exclude VM objects and process overhead.

| Model | Train / test samples | Steps | Initial train loss | Held-out loss | Held-out metric | Arda / NumPy (ms) | Arda tensor peak (bytes) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Linear regression | 96 / 32 | 180 | 6.99967 | 1.014e-16 | RMSE 1.007e-8 | 12.005 / 6.272 | 6,640 |
| MLP, 8 hidden units | 64 / 32 | 180 | 0.494891 | 0.00342814 | 32/32 correct | 30.567 / 13.909 | 42,064 |
| Transformer encoder, 4 tokens and 136 parameters | 8 / 4 | 80 | 0.735680 | 0.00273014 | 4/4 correct | 60.297 / 88.257 | 21,824 |

Maximum absolute difference across reported numerical results was
`4e-15`. The learned regression parameters were `2.99999998255321` and
`-2`. These timings apply to the stated model sizes and execution paths.

The portable, BLAS/LAPACK and sanitizer runtime suites each ran 378
tests with two expected optional-backend skips. All 109 independent
reference tests passed in the BLAS/LAPACK build. The portable reference
build passed the same suite with 12 LAPACK-dependent skips.
The optional Open MPI build passed all 20 existing MPI tests. The focused
nn and device suite passed with the PoCL CPU OpenCL provider.

## Tiled convolution and streamed optimizer updates

`nn.conv2d_tiled` accepts the same tensors and geometry as `nn.conv2d`,
plus a positive `tile_rows` argument that defaults to 32 flattened output
positions. It packs a panel of at most `tile_rows * Kh * Kw * Cin` Float64
values and uses the existing dense GEMM for each panel. Backward computes
input and kernel contributions directly from the spatial windows. The
output and gradients remain ordinary tensors. The full patch path stays
available through `nn.conv2d`.
[Convolution slicing research](https://arxiv.org/abs/2303.04739)

```arda
let step = nn.adamw_stream("model.ckp", params, grads, state, nil, 4096)
let next = nn.map_state("model.ckp")
```

`nn.sgd_stream(path, params, grads, lr[, tile_elements, byte_limit])`,
`nn.adam_stream` and `nn.adamw_stream(path, params, grads, state[, options,
tile_elements, byte_limit])` support heap or mapped Float64 inputs and
the same arithmetic and state rules as the resident optimizers. They
return the step, element count and charged tensor workspace. SGD uses at
most 8 bytes per tile element. Adam and AdamW use at most 24 bytes, plus
a fixed 8 KiB native checksum buffer. The default tile has 4,096 elements.

Each step writes a complete versioned checkpoint to a temporary sibling
file, reads it in file order for SHA-256, then publishes it by atomic
rename. The disk budget covers the new file, including metadata and
checksum. A previous checkpoint remains readable if an update fails.

`nn.load` can read these checkpoints as resident tensors. `nn.map_state`
verifies the checksum and returns shared read-only views. Mapped inputs
are accounted separately from tensor heap. The OS may cache mapped pages
and file I/O. The checkpoint format retains its existing 16-million-word
payload limit. [POSIX positional writes](https://pubs.opengroup.org/onlinepubs/9799919799/functions/pwrite.html)

### Resource comparison

Portable GCC `-O2` build on one logical Xeon Platinum 8573C CPU, seven
measured runs after one warmup. Conv2D uses input `[2,29,35,8]`, a 3 × 3
kernel with 12 output channels, stride one and padding one. The optimizer
uses 131,071 weights and publishes a checkpoint on the cloud overlay
filesystem in both paths. The mapped seed and gradient are prepared
before timing. Peak bytes measure the VM tensor budget high-water mark.

| Workload | Existing path (ms) | New path (ms) | Existing / new tensor peak (bytes) |
| --- | ---: | ---: | ---: |
| Conv2D forward | 2.598 | 0.722 | 1,695,872 / 545,024 |
| Conv2D forward and backward | 46.051 | 13.920 | 3,398,656 / 995,136 |
| AdamW and checkpoint publication | 25.561 | 22.675 | 6,291,424 / 98,304 |

The convolution output matched exactly in this benchmark. The maximum
absolute gradient difference was `4.26e-14`. SGD, Adam and AdamW write
byte-identical files to their resident counterparts in the resource
tests. The late-failure case leaves the input checkpoint intact and
releases the tile. [Resource benchmark](../benchmarks/nn_resources.py) · [Resource tests](../tests/test_nn_resources.py)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0 python3 benchmarks/nn_resources.py
```

The training benchmark also compares the small Transformer with two
NumPy loop layouts. In a single-core follow-up, Arda took 56.950 ms,
NumPy called separately for each sequence took 76.661 ms, and NumPy
batched across sequences took 17.242 ms. The reported training results
matched within the reference tolerance. [Training benchmark](../benchmarks/nn_training.py)
