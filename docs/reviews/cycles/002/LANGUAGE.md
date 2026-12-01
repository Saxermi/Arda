# Programming language and compiler engineering

Cycle 002, 2026-11-30. Candidate `2dedb67c3a01290f8b368f8b0b62d8f35063a555`, compared with published review baseline `8b93b21cf9b365d4d8bccff67fc79af10035fd4a`. Validation used the portable build on Debian Linux x86-64 with GCC 14.2, glibc 2.41 and Python 3.12.14. The executable reports Arda 0.27.4.

| Finding | Independent status | Evidence against the original acceptance criteria |
| --- | --- | --- |
| LANG-0001 · Host locale changes source semantics | Resolved and independently verified on the qualified portable Linux configuration | The original case reproduced on the baseline. The candidate preserved the expected list count, Int64 first element, decimal literal and display text under both locales. An extended probe matched all 217 native frontend and CLI tokens and their byte spans, types and values under `C`, `de_DE.utf8` and `fr_FR.utf8`. Six independent VMs per locale ran on three host threads. Matrix Market bytes, CSV-imported binary Float64 bits and a MathDoc JSON decimal field agreed with independent oracles. Both C linkages preserved an explicitly allocated German thread locale. |
| LANG-0002 · Negation and comparison precedence | Resolved and independently verified under DEC-001 | The original fixture raised a compile error at the chain. In a separate mixed-dialect program, word `not` complemented membership and comparisons, tight `!` preserved grouping, and `and` and `or` skipped the side-effecting operand when required. Explicitly grouped comparisons worked. Four mixed membership, equality and ordering chains failed at the same location and with the same diagnostic in CLI and native frontend checks. |
| LANG-0003 · Float64 interchange | Resolved and independently verified under DEC-002 | The machine text pair passed 2,067 exact finite-bit cases per locale against Python's independent parser and formatter. The cases included both signed zeros, subnormals, the normal boundary, adjacent values and both signs of the largest finite value. Canonical `inf`, `-inf` and `nan` and domain, type and range errors matched the contract. Static and shared C builds preserved the caller's rounding mode and existing flags under `FE_UPWARD`, `FE_DOWNWARD` and `FE_TOWARDZERO`, including on a range error. A halfway decimal parsed to its ties-to-even result; compact presentation stayed compatible. |

[Owner decisions](../../DECISION_REGISTER.md#owner-approvals-for-the-remaining-contracts) · [Stable inventory](../../STABLE_API_0.29.md) · [Current language contracts](../../../../docs/PALANTIR_RUNTIME.md) · [Original fixture comparison](../../evidence/results/language-cycle002-original.log) · [Independent oracle results](../../evidence/results/language-cycle002-verification.log) · [C linkage and fenv results](../../evidence/results/language-cycle002-host.log)

The implementation boundaries match the inventory. The lexer recognizes numeric token boundaries before invoking a C-locale conversion, with per-thread locale restored afterward. The parser separates word negation and collapses comparisons into a single non-chaining precedence tier. The explicit machine-text pair saves the floating-point environment and temporarily sets rounding to nearest. Keeping compact `str` is consistent with the approved text policy. [Numeric lexer](../../../../src/lexer.c#L28-L75) · [Isolated locale helper](../../../../src/numeric_locale.c#L9-L41) · [Comparison parsing](../../../../src/parser.c#L247-L292) · [Machine text implementation](../../../../src/native.c#L270-L359)

## Scientific source literals under directed host rounding

**Proposed LANG-0004. Medium severity, nonblocking under the tested default nearest-rounding context.** A host that changes its floating-point rounding mode can still change the value of an inexact decimal source literal. The exact decimal for `1 + 2^-53` compiled to `0x1p+0` under `FE_DOWNWARD` and `0x1.0000000000001p+0` under `FE_UPWARD`. Both revisions behaved this way. The approved machine format returned the even value under both modes, as specified. This is an inherited literal-conversion contract gap, separate from repaired locale invariance and explicit machine text.

Specify which rounding rule the language applies to source decimals. Nearest-even decoding, scoped to lexical conversion, would make literal constants independent of the embedding host without imposing a new mode on arithmetic. Allowing ambient rounding preserves present behavior and needs an explicit requirement for reproducible cross-host source. A behavior change affects embedders using directed rounding deliberately and should be approved before the language contract is frozen. Acceptance requires the chosen literal bit patterns at decimal ties and boundaries across the stated host modes, while retaining host mode and flags according to the documented policy. Include CLI, static checker and both C linkages. [Lexer conversion call](../../../../src/lexer.c#L289-L298) · [Independent C reproducer](../../evidence/reproductions/language-cycle002-host.c) · [Comparative results](../../evidence/results/language-cycle002-host.log)

## Verification scope

A focused portable language, compiler, MathDoc and developer-tool run collected 99 tests. Ninety-eight passed, with the LLVM-only AOT test skipped. The locale probes exercised the in-process editor frontend path and CLI output. Alternate libc and operating systems, LLVM code generation and hardware beyond this host remain outside this verification. [Focused test log](../../evidence/results/language-cycle002-regressions.log)

From the candidate checkout with the default CLI and both C libraries built:

```sh
export ARDA_BIN="$PWD/build/blas0-lapack0-sanitize0/arda"
PYTHONPATH=python:tools ARDA_LIBRARY="$PWD/build/blas0-lapack0-sanitize0/libarda.so" \
  python3 docs/reviews/evidence/reproductions/language-cycle002-verification.py "$ARDA_BIN"
PYTHONPATH=tests python3 -m unittest -v test_arda test_palantir_runtime test_numeric_ir \
  test_feanor_backends test_mathdoc_interop test_imladris
```

To rerun the independent C fixture with either candidate linkage:

```sh
build="$PWD/build/blas0-lapack0-sanitize0"
source=docs/reviews/evidence/reproductions/language-cycle002-host.c
scratch=$(mktemp -d)
cc -std=c11 -D_XOPEN_SOURCE=700 -Iinclude "$source" "$build/libarda.a" -lm -pthread -o "$scratch/static"
cc -std=c11 -D_XOPEN_SOURCE=700 -Iinclude "$source" -L"$build" -larda \
  -Wl,-rpath,"$build" -lm -pthread -o "$scratch/shared"
"$scratch/static"
"$scratch/shared"
```

Compile the same source against the baseline static archive and run it with `--baseline` for the baseline directed-rounding observation.
