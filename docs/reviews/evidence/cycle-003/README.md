# Cycle 003 evidence

The fixtures and logs record baseline behavior on production revision `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. The [implementation handoff](../../cycles/003/IMPLEMENTATION_HANDOFF.md) gives the corrective acceptance criteria.

## Exact archive and configurations

The cloud executor used Debian 13.7 x86-64, GCC 14.2.0, an Intel Xeon Platinum 8573C, a two-CPU cgroup quota and an 8 GiB cgroup memory cap. The portable build used the default C11 flags, with optional backends disabled. The MPI probe used Open MPI 5.0.7 with matching Debian development headers extracted in the workspace.

```sh
revision=4b0abe58d07e3c8293bcfee7cb15c772aa253a2b
scratch=$(mktemp -d)
git archive --format=tar --prefix=arda/ "$revision" > "$scratch/arda.tar"
sha256sum "$scratch/arda.tar"
tar -xf "$scratch/arda.tar" -C "$scratch"
export SOURCE_DATE_EPOCH=$(git show -s --format=%ct "$revision")
make -C "$scratch/arda" REPRODUCIBLE=1 -j2 all
make -C "$scratch/arda" REPRODUCIBLE=1 test-install
make -C "$scratch/arda" REPRODUCIBLE=1 install PREFIX="$scratch/installed prefix"
```

Archive SHA-256 is `00782cad0d8f1d48b0e58957557e9ffaace50ae86fcca0e6ddaa90ad7ea1f314`. A second extraction and build under a path with spaces produced identical artifact bytes.

| Portable artifact | SHA-256 |
| --- | --- |
| CLI | `9cb1dfbf828fb88d44cf4f1af928f6cad2ab061cf910a1d7487a07c1c24db38e` |
| Static library | `0c5cf4bada3e5662bcf295576b5aa57cd0a2085d9cd28fedaf4e02478f5c8c1b` |
| Shared library | `65ad8671e921d8ee5c994ece22c96d41d970704c4f517f84ee72a2d1e72d584d` |

The relocated CLI, static/shared C consumers and Python adapter passed. The [dynamic export set](candidate.exports) was obtained with `nm -D --defined-only libarda.so | awk '{print $3}'` and matched the [Cycle 002 list](../cycle-002/independent-bb42a11/abi-candidate.exports).

## Targeted checks

Set `evidence` to the absolute path of this directory and `arda` to the tested executable. Run in an empty working directory. Arda prints true as `nae` and false as `law`.

| Check | Command or oracle | Evidence added |
| --- | --- | --- |
| ARCH-0001 local | `"$arda" --gc-stress "$evidence/convergence.arda"`, then repeat without stress. | Identical [outputs](convergence.log). Format indices 0–3 denote NumC, typed Float64, CSR and structured diagonal. The last two columns show the verifier verdict and residual. |
| ARCH-0001 exact arithmetic | Run `binary_oracle.arda`. Decode the little-endian UInt64 payload offset at byte 16 of `scalar.atn`, read the first binary64 and evaluate `1 - 3 * Fraction.from_float(solution)` in Python. | [Exact residual](scalar-oracle.log) is `2^-54`. |
| ARCH-0001 MPI | Build with `MPI=1 REPRODUCIBLE=1`. Run `timeout 15 mpirun --oversubscribe --bind-to none -n 2 "$mpi_binary" --gc-stress "$evidence/distributed_convergence.arda"`. | [MPI results](distributed-convergence.log) distinguish strict and achievable tolerances on one host. |
| ARCH-0002 | `"$arda" --gc-stress "$evidence/grad.arda"`. Sum the three exact integer coefficients. | [Output](grad.log) shows direct transpose `[2]` and VJP `[0]`. |
| ARCH-0004 | Run `sparse_failure.arda` and the `ownership.arda` control both with and without `--gc-stress`. | [Normal GC](sparse-failure-normal.log), [stress GC](sparse-failure-stress.log) and [control](ownership-normal.log) distinguish catch-time charges from collection during later allocations. |
| ARCH-0003 | Copy `certificate.arda` into the working directory and run `"$arda" --gc-stress certificate.arda`. Inspect the generated `unrelated.json` report. | [Output](certificate.log) shows verified receipt substitution and same-problem refusal. |
| ARCH-0005 | `"$arda" --gc-stress "$evidence/composition.arda"`. | [Output](composition.log) identifies representation boundaries for direct, planned and tracked apply. |
| Bounded file computation | `python3 "$evidence/scaled_files.py" --arda "$arda" --directory "$test_volume"`. Allow room for the fully written 384 MiB fixture. | The review reported `1.01e-13` relative error and 14,208 KiB child high-water RSS. The [publication rerun](scaled-file-rerun.log) repeats the numerical and resource check on the same build. |
| Checkpoint and CPU ML | Run `examples/activation_offload.arda` and `examples/nn_regression.arda` under stress GC. | The analytic gradient multiplies the three derivatives of `x <- sin(0.97*x+0.02)`. Agreement was within `4.44e-16`. The [CPU ML log](cpu-ml.log) reports held-out error. |
| Cloud replay | Record the workflow with the relocated portable CLI using the [transfer procedure](../results/dx-followup-002.md#repeat-the-transferred-replay). | The [reference summary](replay-cloud.json) records solution `[1,2,3]`, exact zero independent residual and reference digests. Generate a fresh bundle for the eventual laptop candidate. |

The previous validation matrix carries forward for unchanged source and configurations. Physical laptop testing, full-size file cases and final artifact qualification remain pending.

[Independent re-review evidence at 8ea98ab](independent-8ea98ab/README.md)
