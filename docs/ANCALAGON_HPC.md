# Ancalagon device and distributed HPC

Arda 0.25.0–0.25.8 adds explicit devices and MPI-distributed numerical
operations. CPU devices use the existing tensor budget. Optional OpenCL
has its own device allocation budget. MPI operations use a standalone
Arda process on each rank.

```sh
make
./arda examples/ancalagon_device.arda

make MPI=1
mpirun -n 4 ./arda examples/distributed_poisson.arda

make OPENCL=1 MPI=1
```

The OpenCL build uses the Khronos C headers and the installed ICD loader.
The provider can be installed independently of the stock CPU build.

## 0.25.0 Device API

- `device.info(backend)` returns availability, device name, Float32 and
  Float64 support, supported kernels, physical device memory when available,
  single-allocation limit, allocation budget and live device allocation.
  `device.available(backend)` returns availability.
- `device.alloc(backend,shape,dtype)` reserves Float32 or Float64 storage.
  For unwritten buffers, initialize with upload or use the buffer as a
  kernel output. Empty buffers are already initialized. Change the device
  budget with `device.budget(backend,bytes)`. CPU allocation is also
  subject to the tensor heap limit.
- `device.upload(buffer,tensor)` requires the matching dtype and shape.
  It accepts strided host tensors and takes an upload snapshot.
  `device.download(buffer)` produces an event owning a new host tensor.
  `device.wait(event)` returns the downloaded tensor or `mun`. Inspect
  completion, copied bytes and staging bytes with `device.poll(event)`.
- `device.enqueue` requires separately allocated output with the matching
  device and dtype. Supported operations are `add`, `axpy`, `sum`,
  `matmul` and `spmv`. Use `device.csr(backend,local_csr[,dtype])` for
  explicit CSR upload. Its default dtype is Float64, and its Float32 mode
  checks the value range before conversion. Matrix multiplication uses
  two-dimensional operands. Sum has output shape `[1]`.
- The CPU backend completes each command during the call. Its events have
  the same API as asynchronous events. Call `device.synchronize(backend)`
  to complete outstanding commands for the selected backend.

`device.enqueue("axpy",out,x,y,alpha)` computes `y + alpha*x`.
`device.enqueue("spmv",out,x,csr)` computes `csr*x`.
`device.enqueue("matmul",out,a,b)` computes `a*b` with matrix indices.
The CPU Float64 matrix path reuses Arda's native GEMM selection. Use
independent output comparison and dtype-appropriate tolerances across
backends. [Device example](../examples/ancalagon_device.arda)

## 0.25.1 Optional OpenCL

`opencl` selects a GPU device with a compiler and matching byte order.
`opencl_cpu` explicitly selects an OpenCL CPU provider for development or testing. Unavailable
devices produce `device_unavailable` when selected for execution.
Query capabilities before requesting Float64. A provider can support
Float32 without offering Float64.

The in-order queue retains pending events and the objects their commands
use. Uploads to OpenCL make an explicitly reported staging copy so that
later host writes cannot alter in-flight data. A read or kernel waits on
its input buffer's writer event. Completed operations release staging,
and errors surface at submission, event inspection or synchronization
with a backend status. The device memory budget covers live allocations
submitted by this VM. The host heap tracks upload staging and downloaded
tensors separately.

The initial kernels use independent output work items for elementwise
operations, matrix multiplication and CSR rows. Sum uses a work-group
tree reduction. Portable CPU accumulation order can differ from OpenCL.
GEMM is a correctness baseline for later device tuning. [Khronos OpenCL API](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html)

## 0.25.2 Bounded hybrid pipeline

`device.hybrid_axpy(x,y,alpha,backend,offload_elements,tile_elements)` takes
packed, same-dtype vectors in host storage. It assigns the leading elements
to the selected OpenCL device and keeps the remainder on the host. Set
the offload count to zero for the CPU baseline. Transfers are scheduled
asynchronously, with at most two reusable device slots containing two
inputs and one output each. The host evaluates its disjoint output range
while OpenCL processes its queued input and output tiles.

The call returns the finished host tensor in `value` and a report with CPU
and device element counts, tile and slot counts, upload and download bytes,
device workspace, synchronization count and time spent waiting on the
host. This is an end-to-end AXPY schedule with explicit placement. Use the
individual upload, enqueue and download calls to compose other kernels.
A portability gate compares Float32 and Float64 with independent NumPy
calculations, including a short final tile.

## 0.25.3 MPI request and group semantics

Use `mpi.duplicate(comm)` for an independent communication context and
`mpi.group(comm,ranks)` for an ordered subgroup. All parent ranks supply
the same list. Excluded ranks receive `mun`. The group is ordered by
position in the list. Calls to `mpi.test(request)` return
`{"complete": bool, "value": ...}`. A pending request has no result.
Once received, that result remains available through `mpi.wait`. Complete
active requests before closing a communicator or exiting. GC retains
pending buffers and performs no MPI collectives.

Arda uses MPI_THREAD_FUNNELED. MPI and distributed API calls on a
communicator start with the same preflight message format. Rank-local
validation errors and mismatched collective signatures are checked before
posting the payload. All ranks still need to enter the corresponding
operation on the same communicator. Application-level barriers and
subgroup operations are explicit. [MPI 4.1 collective ordering](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node172.htm)

## 0.25.4 Distributed dense shards and CSR

- `dist.partition(comm,global_rows)` returns the balanced local half-open
  range `[start,stop)`. Global row counts, offsets and CSR column indices
  use Int64. Local indices and MPI element counts fit 32 bits and obey
  Arda's per-tensor size limits. Uneven and empty partitions are supported.
- `dist.vector(comm,global_size,local)`, `dist.dense(comm,rows,cols,local)`
  and `dist.tensor(comm,global_shape,local)` wrap an existing packed
  Float64 host shard. Rank-one through rank-eight tensors are split along
  their first axis. `dist.local(shard)` returns its local tensor.
  `dist.sum(comm,shard)` and `dist.norm(comm,shard)` reduce across ranks.
  The global Euclidean norm scales values by the maximum magnitude before
  squaring. Reduction order and therefore rounding can vary with rank count.
- `dist.csr(comm,rows,cols,row_offsets,global_columns,values)` builds a
  matrix from each rank's own rows. Row offsets are local and each row has
  strictly increasing global column indices. This includes rectangular
  matrices. Each rank supplies either three lists or three packed,
  rank-one host tensors. The typed forms are Int64 for offsets and columns
  and Float64 for values. Ranks may choose their representation independently.
  Construction validates offsets, index order and range, and finite values
  collectively. It copies into owned native CSR and halo storage and keeps
  no references to its caller's input arrays. Packed ingress avoids the
  boxed lists. It uses the same native bytes and collective preflight as
  list ingress. `dist.info` reports the ownership range and the matrix's local
  NNZ, unique ghost values and values sent per exchange.

Matrix creation sorts and deduplicates requested remote columns.
It exchanges request counts and global indices once, then remaps
each matrix column to a local or ghost slot. Each multiply uses one
nonblocking value exchange. Local-only rows can execute while the exchange
is pending, and the remaining rows execute after completion. The payload
size per rank is proportional to values requested from and by neighbors.
Count and displacement metadata are proportional to the communicator size.
The plan identity is checked across ranks before moving values.
[PETSc distributed AIJ layout](https://petsc.org/release/manualpages/Mat/MatCreateAIJ/) · [MPI nonblocking collectives](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node145.htm)

## 0.25.5 Distributed SpMV, PCG and Poisson

`dist.spmv(comm,a,x)` returns a distributed vector. The system matrix and
right-hand side stay on their owning ranks. `dist.poisson(comm,nx,ny)`
constructs a five-point Dirichlet stencil with zero exterior values and
unit spacing on a rectangular grid. Each rank builds only its rows.

`dist.pcg(comm,a,b[,options])` accepts a real symmetric positive definite
system and starts from zero. The default preconditioner uses principal
blocks of at most 32 rows within each rank, factored locally by Cholesky.
Choose `block: 0` for ordinary CG, `block: 1` for diagonal Jacobi and up to
64 for local blocks. Default options are `rtol: 1e-10`, `atol: 0` and
`maxiter: 1000`. The reported `residual_norm` and `relative_residual`
come from global reductions on the actual residual `b-A*x`. The report
contains `x`, status, iteration count and reason. Nonpositive curvature,
local factor failure and nonfinite values coordinate the same outcome
on all ranks. PCG certifies a candidate using the same bounded residual
criterion as `dist.verify`. It uses the existing halo and residual buffers,
and reduces both the estimate and its bound in two collective calls.
The estimate can be below tolerance while the result remains nonconverged.
PCG reports `stagnation` for an unresolved check at a small estimated
residual or when a fresh correction makes no progress toward certification.

`dist.verify(comm,a,b,x[,options])` recomputes the global Float64 residual
of an existing candidate using the prepared CSR halo and global L2
reductions. Both vectors must use the communicator's ordinary block-row
partition, with lengths matching the range and domain respectively.
All ranks agree on the matrix plan and tolerances before computing.
The verifier uses `rtol` (default `1e-10`) or `atol` when the absolute
threshold is larger. Explicit `atol` is required when the RHS is zero.
Temporary tensor storage per rank is eight bytes per halo send and receive
entry. The verifier encloses each row residual before global reduction and
tests the resulting upper bound against the threshold. The immutable
receipt can be passed to MathDoc by a single writer. It carries the
criterion, threshold, precision and rank count for this measurement.

Per iteration, the local work is proportional to local nonzeros plus
local rows times the block width. Halo exchange and scalar reductions
supply the communication. Cholesky setup takes local work
proportional to the number of rows times the square of the block width,
and local storage proportional to the rows times that width. The caller
supplies the SPD contract. The solver detects common breakdowns. [Hestenes and Stiefel](https://doi.org/10.6028/jres.049.044) · [Distributed Poisson example](../examples/distributed_poisson.arda)

### Research scope

The initial device transport follows the OpenCL buffer and event model.
The sparse path uses standard CSR, owner-based ghost exchange and block
Jacobi. Lacey et al. (2025) study stronger locality techniques for repeated
distributed sparse applications. Their performance results depend on the
task graph, partition and network. The reusable halo pattern here provides
a baseline for evaluating neighbor collectives or cache blocking on a real
cluster. [Lacey et al.](https://doi.org/10.1177/10943420251319332)


The static AMDE registry exposes the AXPY expression, distributed SpMV
and PCG equations, the Dirichlet stencil, algorithm summaries and
assumptions. The documentation queries work before a device or MPI
session has been initialized. Generated MathML covers their base formulas.

## Cloud validation through 0.25.5

- The CPU, LLVM/OpenMP, OpenBLAS/LAPACK, Clang and emulated AArch64 builds
  ran the runtime and numerical reference suites. Portable
  AddressSanitizer and UndefinedBehaviorSanitizer ran with leak checking.
  OpenCL and MPI also ran focused sanitizer checks with leak detection
  disabled for their external providers.
- PoCL 6.0 exercised OpenCL CPU execution in Float32 and Float64. NumPy
  independently verifies a seeded 263-element AXPY and sum, an uneven
  hybrid schedule, and a 29 × 17 by 17 × 23 matrix multiplication.
  Device tests also cover snapshot lifetime, alias rejection, empty
  products, buffer budgets and CSR SpMV.
- Open MPI 5.0.7 and MPICH 4.2.1 pass 15 tests on one host. They include
  polling, ordered groups, halo budget rollback, mismatched collectives,
  more ranks than rows, 64-bit offsets, and a 99-row Poisson problem
  checked against SciPy at one, two and four ranks. Distributed SpMV
  matches the independent reference for all entries in that problem.
  PCG meets the relative residual bound of 1e-11. The harness captures
  each rank's stdout separately so the MPI launcher can multiplex output.
- GPU hardware measurements, energy, and genuine multi-node MPI
  validation remain hardware acceptance items. The physical owner
  validation follows the existing pre-1.0 schedule.

[Device tests](../tests/test_ancalagon_device.py) · [NumPy tests](../tests/reference_device.py) · [MPI and SciPy tests](../tests/mpi_ancalagon.py) · [Hardware matrix](../ROADMAP.md#physische-laptop-tests-vor-10)

## Local measurements

Linux x86-64 cloud host, Intel Xeon Platinum 8573C, two logical CPUs of
quota, GCC `-O2`, `MPI=1 OPENCL=1`, no BLAS, and one OpenMP thread.
Each time is the median of seven runs. RSS is the runner's Linux child
high-water mark, including the launcher for MPI. The hybrid benchmark
pins the run to two logical CPUs and caps the PoCL pool at two workers.
It measures Float64 AXPY on 131,073 elements after two warmups, including
allocations, all transfers and the device wait. PoCL processes 65,536
elements in tiles of 16,384 on the same host CPU.

| AXPY path | Median (ms) | Total transfer (bytes) | Device workspace (bytes) | Median host wait (ms) | RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 0.117 | 0 | 0 | 0.000 | 12,288 |
| PoCL CPU offload | 0.370 | 1,572,864 | 786,432 | 0.080 | 81,640 |

The MPI run solves a 64 × 64 Dirichlet Poisson problem with a manufactured
solution and relative tolerance `1e-11`. One warmup precedes the timed
solves. Time includes preconditioner setup and actual residual verification
and is the maximum rank duration for each solve. Open MPI runs on one
host with binding disabled and allows oversubscription.

| MPI ranks | CG median (ms) | CG iterations | Block-32 PCG median (ms) | PCG iterations | CG / PCG RSS (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14.609 | 212 | 42.463 | 164 | 67,136 / 67,556 |
| 2 | 8.653 | 212 | 19.132 | 164 | 66,800 / 66,660 |
| 4 | 17.249 | 212 | 31.003 | 164 | 67,680 / 66,912 |

The largest relative residuals were `8.33e-12` for CG and `8.97e-12` for
PCG. Block preconditioning reduced the iteration count by 23% while
increasing solve time in each measured configuration. PoCL results measure
the software device path, and the MPI timings reflect the shared CPU quota.

```sh
python3 benchmarks/ancalagon.py hybrid --backend cpu
POCL_MAX_PTHREAD_COUNT=2 python3 benchmarks/ancalagon.py hybrid --backend opencl_cpu
MPIEXEC_FLAGS="--oversubscribe --bind-to none" python3 benchmarks/ancalagon.py poisson --ranks 2 --block 32
```

[Benchmark runner](../benchmarks/ancalagon.py)

## 0.25.6 Checkpoint and restart

`dist.checkpoint(comm, path, shard[, rank_byte_limit])` saves a row-distributed
dense Float64 tensor of rank one through eight. It returns the bytes written
by the calling rank, including shard framing. `dist.restart(comm, path[, rank_byte_limit])`
returns a new shard on the same logical partition. All ranks call with the
same path on a shared filesystem. Optional limits apply independently to
each shard. Restart also checks the VM's tensor budget before allocation.

Each rank streams its own little-endian payload using fixed-size buffers.
Rank 0 creates a fresh sibling directory and publishes a small manifest by
atomic rename only after all ranks close their shards successfully. The
manifest records the generation, global shape and rank count. Restart checks
the SHA-256 of the manifest and each rank's shard, and validates the shard's
generation, logical rank and length. An error on any rank is reported by
all participants. Rank 0 coordinates the publication and stores its own shard.

Shards are immutable after publication. Keep old generation directories
while readers may still use them. Interrupted jobs can leave unpublished
directories for offline cleanup. Use a shared filesystem with POSIX rename
and file and directory sync semantics. A restart requires the original
communicator size and row distribution. The checkpoint holds application
tensors, so a restarted solver can reconstruct its operator and inputs.
[Example](../examples/distributed_checkpoint.arda) · [POSIX rename](https://pubs.opengroup.org/onlinepubs/9799919799/functions/rename.html) · [POSIX fsync](https://pubs.opengroup.org/onlinepubs/9799919799/functions/fsync.html)

## 0.25.7 ACE-HPC plans and measurements

| Call | Result |
| --- | --- |
| `dist.getTopology(comm)` | Observed MPI rank count and shared-memory group, local CPU topology and one SpMV kernel thread per rank. |
| `dist.getPartition(shard_or_matrix)` | Local row interval and global shape or matrix column count. |
| `dist.getCommunication(comm, matrix)` | Planned Float64 halo payload and peer counts per rank, global sent payload, and NNZ balance measured as mean divided by maximum. |
| `dist.plan_spmv(comm, matrix[, limits])` | Incremental output plus halo workspace per rank and shared-memory group, collective admission, and the selected local or distributed path. |
| `dist.run_spmv(comm, matrix, vector[, limits])` | Rechecks admission and returns `x`, maximum rank kernel time and maximum rank `MPI_Wait` time. |
| `dist.profile(comm[, repeats])` | Maximum rank mean time for 0- and 4,096-byte exchanges in a ring on the current layout. The bandwidth estimate is `4096 / (full - empty)` when the difference is positive. |
| `dist.getScaling(t1, tp, ranks[, mode])` and `dist.getEfficiency(t1, tp, ranks[, mode])` | Derived timing ratios. Strong scaling reports `t1/tp` speedup and `t1/(ranks*tp)` efficiency. Weak scaling reports `ranks*t1/tp` effective speedup and `t1/tp` efficiency. |

The rank and node `limits` fields are `rank_bytes` and `node_bytes`. They
cover workspace added by this run. The rank also needs enough space in its
current VM tensor budget. Placement comes from the process launcher and
the MPI communicator. The local kernel is selected when all rows can be
evaluated from their own rank's vector shard. Planned traffic covers
user payload bytes. Measured wait time reflects the part of the halo
exchange still pending after local work. Reports contain scalar summaries.
[MPI 4.1 standard](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf)

## 0.25.8 Cluster acceptance

The CPU-only MPI build exercises the required distributed path. On the cloud host, Open MPI
and MPICH exercise the same 20 multi-process tests, including cold-process
restart, empty shards, corrupt data, failed publication, rank-local budget
failure, and local and remote SpMV plans. The Open MPI sanitizer build runs
the same suite with provider leak detection disabled.

The scaling runner keeps the grid fixed in strong mode and multiplies
its height by the rank count in weak mode. It verifies the Poisson
boundary sum and checkpoint reload, and reports halo payload, maximum rank
wait, NNZ balance, local launcher RSS and checkpoint throughput. The I/O
sample includes publication and checksum work. Restart immediately follows
write, so caches may still hold the data.

```sh
make MPI=1
python3 benchmarks/ancalagon.py cluster --scaling strong --grid 256 --ranks 4
python3 benchmarks/ancalagon.py cluster --scaling weak --grid 256 --ranks 4
sbatch examples/slurm/ancalagon.sbatch
```

Submit from a directory shared by all Slurm tasks, or set `ARDA_SHARED_WORK`
to a shared work location and keep the binary and source directory visible
on every node. Select a compatible Slurm MPI plugin with `SLURM_MPI_TYPE`.
The batch example sets `--min-nodes` for each step so an unintended
single-host launch fails the multi-node check.
Two physical nodes are required for the multi-node acceptance in 0.28.5.
The GPU accuracy, transfer, energy and thermal runs requiring physical
hardware are tracked in pre-1.0 acceptance. The independent NumPy device
test also runs on `opencl` when a GPU is available.
[Slurm example](../examples/slurm/ancalagon.sbatch) · [Slurm MPI guide](https://slurm.schedmd.com/mpi_guide.html) · [Hardware acceptance](../ROADMAP.md#physische-laptop-tests-vor-10)

### Single-host scaling results

Open MPI 5.0.7 and GCC 14.2 `-O2` ran on the cloud Xeon Platinum 8573C, with
CPU affinity restricted to two logical CPUs and oversubscription allowed.
SpMV and wait times are medians of seven samples after two warmups. Each
checkpoint and subsequent restart is one sample on the cloud overlay
filesystem. The rate denominator includes synchronization and checksums.

| Mode | Ranks | Grid | SpMV (ms) | Halo wait (ms) | Global halo bytes | Efficiency | Checkpoint / restart (MiB/s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Strong | 1 | 256 × 256 | 0.437 | 0.000 | 0 | 100% | 97.8 / 206.7 |
| Strong | 2 | 256 × 256 | 0.445 | 0.013 | 4,096 | 49.1% | 112.4 / 230.2 |
| Strong | 4 | 256 × 256 | 0.621 | 0.446 | 12,288 | 17.6% | 105.2 / 136.7 |
| Weak | 1 | 256 × 256 | 0.436 | 0.000 | 0 | 100% | 97.3 / 212.5 |
| Weak | 2 | 256 × 512 | 0.861 | 0.005 | 4,096 | 50.6% | 133.9 / 238.2 |
| Weak | 4 | 256 × 1024 | 2.602 | 1.784 | 12,288 | 16.7% | 135.3 / 169.3 |

Average NNZ count divided by the largest rank's NNZ count was at least
99.84% in these runs. With two CPUs of quota, the four-rank runs spent a
larger fraction of kernel time waiting for the halo exchange. These
results describe contention and I/O on this single host.
[Benchmark implementation](../benchmarks/ancalagon.py)
