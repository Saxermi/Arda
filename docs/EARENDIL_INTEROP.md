# Eärendil scientific interoperability

## 0.23.0 C embedding

`make` builds the executable, static archive and ELF shared library on
Linux. Hosts include [the public header](../include/arda.h). The shared
library exports the `arda_*` API under the `ARDA_1` symbol version.
`arda_abi_version()` and `arda_vm_new(ARDA_ABI_VERSION, …)` allow a host to
check ABI compatibility before constructing an interpreter. ABI 1 is a
development interface. Rebuild or verify ABI compatibility when upgrading.

```sh
cc -Iinclude examples/earendil_embed.c ./libarda.a -lm -pthread -o embed
./embed
```

`arda_eval` executes source in the VM's own global environment.
`arda_get` and `arda_set` move named values between that environment and the
host. `arda_call` invokes an Arda callable with positional arguments and
returns a rooted result. Runtime failures return `ARDA_RUNTIME` with the
Arda error code, message and line. Compiler errors return
`ARDA_COMPILE`. The VM remains usable after either kind of error. An
evaluation can perform side effects before failing.

Each live `ArdaValue` roots its value. Retain and release handles explicitly.
`arda_tensor_pin` and `arda_csr_pin` keep the backing storage live even after
the caller releases its original handle. Unpin before closing the VM.
`arda_vm_free` returns `ARDA_BUSY` while any handle or pin remains live.

Serialize all access to a given VM, including use of its handles and views.
Different VMs can run on different threads. C exports are read-only views.
An otherwise writable Arda tensor may still change from Arda between host
operations. External tensors may be copied or borrowed with a release callback.
Keep borrowed bytes aligned, immutable and valid until the callback runs.
Release callbacks must return without invoking the owning VM. External bytes count
toward the tensor budget. Strided export can use `arda_tensor_clone` to pack
the logical data before pinning.

Embedded file access requires the `ARDA_VM_FILE_IO` flag. Instruction and
managed VM memory limits can be set with `arda_vm_limits`. VM exceptions
and budget errors are caught at the host entry point. Tensor copy, clone,
borrow, and CSR copy return `ARDA_NOMEM` on allocation failure, with a
null output handle and fixed error text. The same VM remains usable and
ownership stays with the caller after a failed borrow. Configured
limits return `ARDA_LIMIT`. Other legacy allocation paths, including
paths inside evaluation and VM setup, may still terminate the process.

Module initialization runs at most once per canonical path in a VM after the
initializer starts. A module abandoned by an instruction or managed-memory
limit stays failed for the life of that VM. Unrelated evaluations and already
initialized dependencies remain available. The failed import exposes no
partial namespace through subsequent imports. To retry the module, create a
new VM and re-establish the host bindings it needs. Top-level side effects
that occurred before the abort may have already reached external state.

## 0.23.1 Python and foreign functions

Use `PYTHONPATH=python` from the checkout. The adapter uses
`ctypes` and loads `libarda.so` by default. Set `ARDA_LIBRARY` to select a
specific compatible build.

```python
import numpy as np
from arda import VM

x = np.arange(6.0)
x.flags.writeable = False
with VM() as vm, vm.from_numpy(x, copy=False) as value:
    view = value.numpy(copy=False)
    assert np.shares_memory(x, view)
    del view
```

`from_numpy` borrows aligned, native-endian, packed, read-only arrays with
external owners. Its default copies writable arrays, strided arrays,
foreign byte orders and Arda-backed inputs. The latter rule prevents
ownership cycles through pins. `copy=False` requires a borrow. Array
views keep pins alive through derived NumPy views. `numpy(copy=True)`
returns an independent writable array. Release all views before closing
the VM. NumPy itself handles native bool, UInt8, Int32, Int64, Float16,
Float32, Float64 and complex dtypes. BFloat16 export requires a registered
NumPy BFloat16 dtype.

`from_scipy` accepts finite Float64 CSR with sorted unique column indices
and no explicitly stored zeros. It copies the arrays with checked index
conversion. Arda stores `size_t` offsets and UInt32 columns. SciPy normally
uses one signed dtype for both arrays. `value.scipy()` converts the
indices and shares the read-only Float64 values where SciPy preserves the
supplied buffer. Use `value.scipy(copy=True)` for independent values.

Build with `make FFI=1` and the installed libffi development package.
Add `-lffi` when linking the FFI-enabled static archive.
Only the embedding host can register an existing function pointer with
`arda_bind_foreign`. A binding declares up to 16 Int64 or Float64
arguments and a Void, Int64 or Float64 result. Arda validates the values
before the call. Register a binding only if Arda code in that VM may
invoke it. Native functions must return normally, use their declared ABI
and remain loaded for the lifetime of any live binding. They may not
reenter the same VM or unwind through its frames. Registration and call
validation produce Arda status codes. A binding that reports native
failure must explicitly return its own documented status value.

## 0.23.2 Model tensor files

```arda
import model
import tensor as t
let index = model.inspect("weights.safetensors")
print(index["tensors"]["weight"])
let weight = model.load("weights.safetensors","weight")
print(t.shape(weight))
```

The index gives the format, metadata entry count and per-tensor shape,
dtype and payload extent. Arda checks the whole catalog before reading a
selected tensor. Loading makes one native heap tensor and checks the
runtime's tensor limit and byte budget. Keep each input file stable during
the call. Both readers support little-endian encodings.

| Format | Supported subset |
| --- | --- |
| SafeTensors | Ranks 1–8, including empty tensors. Bool, UInt8, Int32, Int64, Float16, BFloat16, Float32 and Float64. Text metadata, duplicate-key checking and contiguous payload extents. |
| GGUF v3 | Ranks 1–4 with positive extents. Int32, Int64, Float16, BFloat16, Float32 and Float64. Scalar metadata and one-level arrays with checked alignment and non-overlapping byte ranges. |

Headers are limited to 16 MiB and catalogs to 65,536 tensors. There is
also a limit of 65,536 metadata entries. GGUF dimension order is converted
to Arda's row-major shape without rearranging the payload. Block-quantized
GGUF, rank-zero SafeTensors, Pickle and tensor encodings outside the table
are unsupported. Both readers run independently of inference libraries.

The model index uses original C code. Name and extent validation each use
a sort over the catalog. The readers preserve the stored scalar bits.
The format and FFI contracts follow upstream specifications.
[GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [SafeTensors format](https://github.com/safetensors/safetensors#format) · [libffi guide](https://github.com/libffi/libffi/blob/v3.4.8/doc/libffi.texi)

## 0.23.3 MPI foundations

Build with the locally installed MPI compiler wrapper. Set `MPICC` or
`MPIEXEC` to select a matching provider. The standard Arda build
keeps `mpi.available()` for feature detection.

```sh
make MPI=1
mpirun -np 4 ./arda examples/earendil_mpi.arda
make MPI=1 MPIEXEC_FLAGS=--oversubscribe test-mpi
```

A standalone file calls `mpi.init()` explicitly and receives the world
communicator. Arda initializes with `MPI_THREAD_FUNNELED` and the interpreter's
main thread makes MPI calls. The C embedding API currently leaves session
ownership to standalone execution.

| Operation | Arda call |
| --- | --- |
| Communicator | `mpi.rank(comm)`, `mpi.size(comm)`, `mpi.split(comm,color,key)`, `mpi.close(comm)` |
| Blocking point to point | `mpi.send(comm,vector,peer[,tag])`, `mpi.recv(comm,count,peer[,tag])` |
| Nonblocking point to point | `mpi.isend(comm,vector,peer[,tag])`, `mpi.irecv(comm,count,peer[,tag])`, `mpi.wait(request)` |
| Broadcast and groups | `mpi.broadcast(comm,value,root)`, `mpi.scatter(comm,vector_or_nil,count,root)`, `mpi.gather(comm,vector,root)` |
| Reduction and barrier | `mpi.reduce(comm,value,op,root)`, `mpi.allreduce(comm,value,op)`, `mpi.barrier(comm)` |

Messages carry contiguous rank-one Float64 tensors with an exact element
count and a concrete peer and tag. Tags default to zero. Message and
collective vectors are limited by the heap tensor cap of 16 million
elements. Nonblocking sends snapshot their input. Receive results become
available at `wait`. Arda retains each outstanding request and its buffer
across GC. Wait for every request before closing its communicator or
exiting. If a script exits with live requests or an unhandled error,
Arda aborts the MPI job to release peers that may be blocked.

Split uses `nil` as the exclusion color. Group members close split
communicators collectively. Scatter takes the full packed vector on the
root and `nil` on the other ranks. Each rank supplies the same chunk size.
Gather returns rank-ordered data on the root and `nil` elsewhere.
Broadcast and reductions also accept Int64 and Float64 scalars.
Reductions support `sum`, `min` and `max`. The Int64 sum checks the full
range and reports overflow across participating ranks. It sums two signed
base-2³² parts separately so the provider's intermediate Int64 sums stay
in range. Float64 reductions use the provider's arithmetic and reduction
order.

Collective preflight requires all peers to enter a collective on the same
communicator in the same sequence. It detects differing valid signatures
and rank-local validation or budget failures before the payload operation.
All peers still need to reach the call. Programs that branch across ranks
must arrange a matching collective sequence.
[MPI 4.1 standard](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf)

## 0.23.4 Mathematical metadata

`f.getMathML()` and `mathdoc.getMathML(f)` return standalone Presentation
MathML for supported MathIR programs and selected native entries. The
markup retains source association and named assignments. A native range
loop appears as ordered updates. Unsupported formulas return `mun`.
`mathdoc.export(f,path,"mathml")` writes only the static formula and uses
the report byte limit and atomic publication.

`f.getDescriptor()` and `mathdoc.getDescriptor(f)` expose schema version 1.
The description records the source, available backend or symbol, declared
provider information, assumptions, complexity and algorithm. A host
registers a description of a foreign binding with
`arda_describe_foreign(vm,function,&descriptor)`. The call copies validated
bounded UTF-8 under `ARDA_DESCRIPTOR_VERSION`. This also supports a plugin
that the host has already loaded and bound. Provenance is declared by the
host. Provider versions and kernel internals remain `mun` when unavailable.
JSON reports include the descriptor as an additive static field. These
queries and exports do not execute the target.
[MathML Core](https://www.w3.org/TR/mathml-core/)

## 0.23 cloud acceptance

```sh
make test test-host test-python
make SANITIZE=1 test test-host
make FFI=1 test-host
make MPI=1 MPIEXEC_FLAGS=--oversubscribe test-mpi
python3 -m pip install gguf safetensors
make test-reference
make check-generated format-check
```

The same C test links both the archive and the shared library. It covers
independent VMs on two threads, error recovery, cross-VM rejection,
borrowed-buffer ownership and explicit budget failures. The Python suite
checks NumPy buffer identity, negative strides, byteswapping and SciPy
CSR results. Writer references cover model inputs produced by independent
libraries. The parser suite includes deterministic truncation and mutation
cases and checks invalid offsets, duplicate keys and unsupported encodings.

| Cloud configuration | Runtime suite | Reference suite | C static and shared host tests |
| --- | ---: | ---: | --- |
| GCC portable, GCC with libffi, GCC OpenMP, Clang, AArch64 under QEMU, GCC with Open MPI | 358 passed per build | 90 passed, 12 LAPACK-specific skips per build | Passed |
| GCC with libffi under ASan/UBSan, GCC with Open MPI under ASan/UBSan | 358 passed per build | 90 passed, 12 LAPACK-specific skips per build | Passed with leak detection |
| GCC with OpenBLAS and LAPACK | 358 passed | 102 passed | Passed |

Five Python adapter tests passed on each native non-sanitized build and
with the libffi ASan/UBSan shared library. Leak detection was disabled in
the Python process. References used NumPy 2.3.5, SciPy 1.17.0, CPU JAX,
gguf 0.19.0 and safetensors 0.8.0. The two writer references compared raw
tensor payload bytes, including signed zero. The parser suite ran a
deterministic 160-file mutation and truncation corpus.

A fresh build from a source-only snapshot passed the runtime, C host,
Python and generated-file checks. The project format check passed.

The MPI tests ran on a single x86-64 cloud host with two CPUs of
quota. Open MPI 5.0.7 ran nine functional cases with two or four ranks,
including outstanding requests under GC stress, collective disagreement,
byte budgets, exact counts, subgroup lifetime and Int64 overflow.
All four ranks in the example received the sum 10. The nine cases also
passed under ASan/UBSan. Leak detection was disabled for the multi-rank
run because an independent C program using only `MPI_Init_thread` and
`MPI_Finalize` reproduced provider allocations reported by LeakSanitizer
in Open MPI and PMIx. Leak detection stayed enabled for the host and
runtime suites that do not initialize MPI. Cluster throughput and
multi-node scaling remain part of later distributed validation.
