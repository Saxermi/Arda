# Arda 0.26.3–0.26.4 — Fine-tuning and scientific ML

*Development codename: Ainulindalë*

## 0.26.3 fine-tuning

`nn.lora_init(in_features, out_features, rank[, seed])` returns two Float64
matrices `[A, B]`. The shapes are `[in, rank]` and `[rank, out]`. The first
factor is seeded uniform on ±`1/sqrt(in_features)` and the second starts at zero.
`nn.lora_linear(x, base, A, B[, alpha, bias, activation_plan])` computes

$$Y = X W + (alpha/r)(XA)B + b.$$

`W` has shape `[in, out]` and `x` has shape `[batch, in]`. The base and
optional bias are detached. Reverse mode differentiates both branches with
respect to `x`. The optimizer publishes ordinary tensors that can be saved
with Adam or AdamW state. The base model, factors' rank and scale must also
be available when resuming. Use `nn.backward(loss, params, samples)` for
weighted gradient accumulation. The optional activation plan offloads the
tracked projection `XA` using `ad.offload_plan`. Selected surrounding
regions can use the existing activation checkpoint API.
[Training resource contracts](AINULINDALE_NN.md)

```arda
import nn
import tensor as t

let base = t.zeros([4,2],"float64")+0.2
let x = t.array([1,2,3,4,4,3,2,1],"float64",[2,4])
let target = t.zeros([2,2],"float64")+0.5
let factors = nn.lora_init(4,2,1,42)
let active = nn.parameters(factors)
let prediction = nn.lora_linear(x,base,active[0],active[1],1)
nn.backward(nn.mse(prediction,target),active)
let update = nn.adam(factors,nn.gradients(active),nil,{"lr":0.02})
nn.save("adapter.ckp",update["parameters"],update["state"])
```

`nn.qlora_linear` takes the same arguments with a packed base in orientation
`[out, in]`, created with `quant.quantize(weight, "q4")` or `"q8"`. The
forward path uses Arda's packed CPU GEMM. Backward decodes one block at a time
and accumulates the input derivative from the reconstructed weights.
The added adapter work is $O(br(m+n))$ for $b$ rows and an
$m$-by-$n$ base. The packed base product and its input derivative still
require $O(bmn)$ work. The derivative uses a 32-value block buffer.
Gradients, first-order JVPs and HVPs use the same fixed linear map. The formats
use Arda's symmetric Q4/Q8 encoding. NF4, double quantization, full Llama
training and Adam8bit remain research options. [Quantization contract](../research/implemented/quantization.md)

`nn.adafactor(parameter, gradient, state, lr)` returns
`{"parameter": ..., "state": {"row": ..., "column": ..., "step": ...}}`.
Pass `nil` on step one. The Float64 matrix variant stores row and column
averages of $g^2 + 10^{-30}$ with new-sample weight $t^{-0.8}$. The
second moment estimate is the outer product of the two vectors divided by
the mean row moment. It clips the preconditioned update to unit RMS and uses
the supplied learning rate. The persistent moments cost $8(m+n)$ bytes for
an $m$-by-$n$ matrix. Intermediate update tensors still scale with $mn$.
The caller can persist the two moment tensors and the integer step.
[Adafactor paper](https://proceedings.mlr.press/v80/shazeer18a.html)

### CPU adapter comparison

Both arms start at the same 36-by-40 affine base with the same dataset
(seed 2603). The synthetic target adds a rank-two update. Train on 48
rows for 300 Adam steps with learning rate 0.02. Score on a separate
24-row batch. The adapter seed is 2604, rank and scale are 2. Each arm
runs in its own process. The benchmark compares bytes of the frozen
base before and after adapter training.

| Metric | Full model | Rank-two LoRA |
| --- | ---: | ---: |
| Trainable values | 1,440 | 152 |
| Float64 Adam moment payload | 23,040 B | 2,432 B |
| Peak budgeted tensor memory | 225,472 B | 190,080 B |
| Median training time, five runs | 386.5 ms | 213.5 ms |
| Held-out RMSE | 0.00002962 | 0.00017960 |

Both start at RMSE 0.18015 and meet the 0.001 held-out error threshold.
LoRA is 1.81× faster with 15.7% lower charged
tensor peak and a larger prediction error on this fixture. The moment
payload is calculated from shape and dtype. The peak is the runtime's
budgeted tensor counter and excludes interpreter memory and process RSS.
Larger model savings depend on trainable rank, activation memory and
the backward path. [Benchmark driver](../benchmarks/lora_training.py)

## 0.26.4 scientific ML

`sim.terminal_objective(model, t0, y0, parameters, t1, h, objective[, options])`
advances once and then runs the existing discrete checkpoint adjoint.
The callback receives a copy of the terminal state and returns a
two-element list holding finite loss and its scalar or NumC-vector derivative
with respect to that state. The result includes `value`, `solution`,
`initial_gradient`, `parameter_gradient`, `steps`, `checkpoints` and
the replay counters. The callback specifies terminal losses with parameter
dependence through the state. Add any explicit parameter derivative
separately. `sciml.probe_loss` forms half the mean squared error from a
nonempty list of zero-based probes and accumulates duplicate probe
derivatives in the terminal seed.

| Example | Independent comparison | Observed result |
| --- | --- | --- |
| [Neural ODE](../examples/neural_ode.arda) | Analytical trajectory for $y'=-0.8\tanh(y)$. Train on six initial-value/time pairs and evaluate 20 separate pairs. | Held-out RMSE $2.42\times10^{-8}$. Coefficients −0.7999998573 and 1.0000008055. Median fit 30.0 ms. |
| [Inverse heat](../examples/inverse_heat.arda) | Recover diffusivity on 24 interior nodes from three terminal probes on a sine mode after 64 explicit time steps. The discrete mode amplification supplies a closed-form estimate. | Fitted 0.230000000000000 against 0.229999999999995. Median fit 7.55 ms. The synthetic observations are noise-free. |
| [Poisson PINN](../examples/poisson_pinn.arda) | Train a width-eight tanh network for 900 Adam steps on 48 interior collocation points. Compare with $\sin(\pi x)$ on 101 points and a separate 64-node finite-difference solve. | On the same 64 nodes, relative L2 against the analytic solution is $6.73\times10^{-5}$ for the PINN and $1.95\times10^{-4}$ for finite differences. The PINN also reaches $6.73\times10^{-5}$ on the 101-point evaluation grid. Median PINN training 280 ms. |

The PINN uses `sciml.poisson_trial` to evaluate the value and forcing
$-u''$ with a trial function $u=x(1-x)N(x)$. This enforces zero endpoints.
The spatial derivatives are analytic and the library operations are
differentiable in the network weights. The example targets a scalar,
one-dimensional Dirichlet problem.
[PINNs paper](https://doi.org/10.1016/j.jcp.2018.10.045)

### Learned spectral heat operator

The example approximates the fixed map $u(x,0) \mapsto u(x,0.125)$ on 64
interior points with homogeneous Dirichlet conditions and diffusivity 0.1.
The labels come from Arda's explicit heat solver using 256 steps of size
$1/2048$. The input fields mix the first 16 modes. It uses 32 training
fields (seed 133) and 12 held-out fields (seed 842). The Float64 8-by-8
modal matrix is fitted from zero by 250 Adam steps. In row-batch notation
`sciml.spectral_operator` evaluates $(XB) W B^T$ with basis `B` from
`sciml.sine_basis`.
With $b$ fields, $n$ grid points and $r$ modes, each call takes
$O(bnr+br^2)$ work and uses $O(b(n+r))$ intermediate and output storage.

| Method on the 12 held-out fields | Time per batch | Error against the time stepper |
| --- | ---: | --- |
| Learned 8-mode operator | 0.145 ms | Relative L2 median $3.84\times10^{-5}$, worst $8.29\times10^{-5}$ |
| Closed-form 16-mode discrete solution | 0.288 ms | Relative L2 over the batch $9.18\times10^{-15}$ |
| Explicit heat solver | 0.685 ms | Reference |

Training took about 263 ms plus 1.84 ms to build the labels. Prediction was
4.7× faster than sequential time stepping with input and output conversion.
The same fixture has a direct spectral solution that needs no training.
The learned operator is a reference for repeated field-to-field predictions
on the same grid and physics. It has been evaluated on the prescribed
initial-field family.
[Heat operator example](../examples/heat_operator.arda)

### Periodic heat Fourier Neural Operator

[The periodic heat example](../examples/heat_fno.arda) trains one FNO block
on a unit-length periodic domain. It predicts the field at time $1/16$ and
takes a spatially constant diffusivity as input. With $z=(\kappa-0.10)/0.06$,
the pointwise features are $[u_0,zu_0,z^2u_0,z]$. A learned lift maps the
features to six channels. A spectral convolution and pointwise affine map
contribute to the same tanh activation. A final linear projection returns
one temperature channel. The 432 stored Float64 parameters include the
imaginary DC entries, which have zero effect on real outputs.

`sciml.fourier_basis(points, modes)` precomputes read-only cosine and sine
matrices with common normalization per mode. Mode indices run from zero
to `modes-1`. Even-grid Nyquist lies outside the accepted mode range.
`sciml.fourier_convolution(fields, basis, real_weights, imag_weights)`
takes Float64 `[batch, points, in]` fields and two `[modes, in, out]` weight
tensors. It multiplies each retained complex coefficient by its channel
matrix and reconstructs a real `[batch, points, out]` tensor. Existing tensor
AD differentiates inputs and both weight tensors. The projections cost
$O(B N K(C_{\rm in}+C_{\rm out}))$ and mode-wise mixing costs
$O(B K C_{\rm in} C_{\rm out})$ for batch size $B$, grid length $N$ and $K$
retained frequencies. The basis stores $2NK$ Float64 values.

Train on 28 seeded fields of 24 points with diffusivities 0.04 through 0.16
in steps of 0.02. Initial fields contain a mean and the first four frequency
pairs, with independent uniform coefficients in $[-0.5,0.5]$. Use Adam at
0.008 for 1,000 steps, cycling batches of seven. The labels use Arda's
explicit heat solver with 128 steps of size $1/2048$. Test 12 new field and
diffusivity pairs at 0.05 through 0.15 in steps of 0.02, on the original grid
and on 48 points. Both resolutions sample the same held-out fields. The model
weights and retained frequencies stay fixed. The spectral baseline uses
the same modal form as the earlier Dirichlet operator, with exact periodic
multipliers at the midpoint diffusivity 0.10.

| Held-out grid | FNO relative L2 median / worst | Fixed spectral relative L2 median / worst | FNO / fixed spectral / time-step solver per batch |
| --- | ---: | ---: | ---: |
| 24 points | 1.63% / 3.30% | 10.68% / 34.58% | 1.90 / 0.064 / 0.174 ms |
| 48 points | 2.18% / 5.29% | 10.41% / 34.23% | 3.47 / 0.126 / 0.318 ms |

The batch is 12 fields. Median training time was 2.31 seconds, and generating
the training labels took 0.47 ms. Peak budgeted tensor memory through training
was 169,328 bytes. The five-process timing method and CPU build are the same as
below. The time stepper includes per-field input and output conversion. The
FNO reduces the error of the fixed surrogate across this range of diffusivities.
On this small fixture it takes about eleven times as long as direct time
stepping. Generalization was checked for in-range scalar diffusivities and one
finer resolution. Changing the boundary conditions, using spatially variable
diffusivity or adding higher-frequency initial fields defines a different
evaluation.

```sh
taskset -c 0 ./arda examples/heat_fno.arda
```

The reference test compares odd and even grids, multiple channels and strided
fields against NumPy's real FFT. Finite differences independently check the
gradients of the input and both weight tensors. A real FFT backend with a
dedicated adjoint could improve scaling at larger mode counts. Li et al.
introduce the Fourier layer and evaluate parameterized PDEs on multiple
resolutions. Recent work on performance under parameter and discretization
shifts motivates testing the two axes separately.
[Independent reference](../tests/reference_sciml.py) · [Fourier Neural Operator](https://arxiv.org/abs/2010.08895) · [Failure modes in neural operators](https://arxiv.org/abs/2601.11428)

## Reproducing the measurements

Measurements used Linux x86-64 on an Intel Xeon Platinum 8573C, GCC 14.2.0,
the portable `-O2` build and one pinned CPU. The five process runs use Arda's
monotonic clock, excluding process startup. The heat timings are the median
over processes of the median of seven calls using each already prepared
field batch and operator. The time-step reference evaluates each field and
packs its result back into the same tensor layout.

```sh
make -j2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 0 python3 benchmarks/lora_training.py
taskset -c 0 bash -c '
  for trial in 1 2 3 4 5; do
    for example in neural_ode inverse_heat poisson_pinn heat_operator heat_fno; do
      ./arda "examples/$example.arda" || exit
    done
  done
'
make test
make test-reference
```

### Cloud checks

| Configuration | Regression tests | Reference tests |
| --- | ---: | ---: |
| Portable | 388 passed, 2 skipped | 106 passed, 12 skipped |
| Portable ASan/UBSan/LSan | 388 passed, 2 skipped | 106 passed, 12 skipped |
| OpenBLAS/LAPACK | 388 passed, 2 skipped | 118 passed |

The regression skips in these builds require LLVM or an OpenCL CPU
provider. The portable reference skips require LAPACK. Before the FNO
addition, an LLVM/OpenMP build passed 13 focused backend and Scientific ML tests. The OpenMPI/OpenCL build
passed 20 single-host MPI tests and six device tests with the OpenCL CPU
provider. Static and shared host ABI tests and all five Python interop tests
passed. The original four Scientific ML examples and the new FNO example
passed with sanitizers and GC stress.
Format, generated-source and MathML checks passed.

The numerical reference tests compare LoRA and packed gradients including
a non-aligned final block, checkpoint restart, factored moments, terminal
gradients, PINN spatial derivatives and the discrete heat spectrum.
[Regression tests](../tests/test_sciml.py) · [Independent references](../tests/reference_sciml.py)

The implementation is written using Arda's existing tensor operations
and packed formats. The research lineage includes LoRA, QLoRA, Adafactor,
Neural ODEs and PINNs. The Dirichlet heat example uses the classical discrete sine basis as a
compact test of operator learning. The periodic example uses Fourier layers
with diffusivity conditioning and evaluates the same weights on two grids.
[LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [Neural ODEs](https://arxiv.org/abs/1806.07366) · [FNO](https://arxiv.org/abs/2010.08895) · [Failure modes in neural operators](https://arxiv.org/abs/2601.11428)

Owner-dependent hardware measurements are grouped in the final acceptance
matrix. [Physical laptop checks](../ROADMAP.md#physische-laptop-tests-vor-10)
