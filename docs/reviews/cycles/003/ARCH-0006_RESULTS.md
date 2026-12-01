# ARCH-0006 implementation results

The fix branch starts from the published re-review at
`bd83a960c0f20415ff78e2c1e567f2e602d800b9`. The comparison executable
was built from the reviewed implementation at
`8ea98abaf06c1b7cbad92488668bb328ddce45b6` with GCC 14.2.0 on Debian
13.7 x86-64. The fix awaits independent verification.
[Acceptance criteria](RETURN_TO_IMPLEMENTATION.md)

## Retained CSR backward

The saved fixture uses the CSR column `[2,3,4]` and seed `[1,1,1]`.
The exact gradient is `[9]`. On the tested build two adjoints take 32
bytes and the compensated contraction takes 32 bytes, for a peak of 64
extra tensor bytes.

| Build and GC mode | Call with 63 extra bytes | Immediate retry with 64 | Fresh call with 64 |
| --- | --- | --- | --- |
| Reviewed portable, normal | `memory_budget`, 32 extra live bytes at catch | `memory_budget`, 64 extra live bytes at catch | `[9]` |
| Reviewed portable, stress | `memory_budget`, 32 extra live bytes at catch | `[9]` | `[9]` |
| Corrected portable and ASan/UBSan, normal and stress | `memory_budget`, 0 extra live bytes at catch | `[9]` | `[9]` |

The retained sweep now owns a single native buffer checkpoint from the
first staged adjoint to the point where gradients can be published. Its
inner CSR scratch allocation preserves that boundary. The collector
keeps the boundary alive if an error path forces collection. Unwinding
releases the unpublished buffers synchronously, including cached
adjoints and allocated scratch. The checkpoint adds no tensor workspace.
The sparse arithmetic, successful-call budget, public API and ownership
of previously published values stay as recorded in the runtime contract.

The regression derives the threshold from the measured high-water mark.
It first publishes `[18]`, then rejects a `consume:true` call one byte
below the threshold with zero added live bytes. The published gradient
and its saved alias both remain `[18]`. The immediate retry at the
threshold publishes `[9]` and confirms the tape, primal input, output and
seed are usable. A second regression covers a nonfinite CSR gradient that
forces collection during error handling.
[Runtime contract](../../../VILYA_RUNTIME.md#memory-efficient-backward-and-checkpoints)

The 49 focused Vilya, sparse and Moria cases passed on both builds
without skips. The saved CSR VJP and ownership fixtures passed their
independent oracle in all four build and GC combinations. The portable
core suite ran 444 cases with two skips. The ASan/UBSan core suite ran
444 cases with three skips and leak detection enabled. Skips covered
optional OpenCL and LLVM, and the shared frontend load in the sanitized
interpreter. Static and shared C host suites passed on both builds,
and generated-source, formatting and diff checks passed. The public C
header, linker map and dynamic export list match the reviewed build.

## Reproduction commands

Run locally from the fix checkout. Use the saved fixture against the
reviewed executable first. Use absolute paths for the evidence and
executables. Run the fixtures from a scratch directory.

```sh
root=$PWD
evidence="$root/docs/reviews/evidence/cycle-003/independent-8ea98ab"
make -j2 test test-host check-generated
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1
make -j2 SANITIZE=1 test test-host
make format-check

scratch=$(mktemp -d)
cd "$scratch"
for arda in "$root/build/blas0-lapack0-sanitize0/arda" \
            "$root/build/blas0-lapack0-sanitize1/arda"; do
    for mode in normal stress; do
        flags=()
        if [ "$mode" = stress ]; then flags=(--gc-stress); fi
        "$arda" "${flags[@]}" "$evidence/arch-0006-retained-budget.arda"
        "$arda" "${flags[@]}" "$evidence/arch-0006-fresh-cap.arda"
        "$arda" "${flags[@]}" "$evidence/csr_vjp.arda" > vjp.log
        "$arda" "${flags[@]}" "$evidence/sparse_ownership.arda" > ownership.log
        python3 "$evidence/verify_sparse.py" vjp.log ownership.log
    done
    (
        cd "$root"
        PYTHONPATH=tests:. ARDA_BIN="$arda" python3 -m unittest -v \
            test_vilya_runtime test_sparse test_moria
    )
done
```

Controlled timing and the release smoke check belong to the physical
laptop campaign. [Physical timing follow-up](../../EXTERNAL_VALIDATION.md#cycle-003-matched-accuracy-timing-on-the-laptop)
