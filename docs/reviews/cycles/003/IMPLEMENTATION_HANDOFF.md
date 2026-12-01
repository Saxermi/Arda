# Cycle 003 implementation handoff

The review baseline is PR #17's main merge commit `4b0abe58d07e3c8293bcfee7cb15c772aa253a2b`. The review branch carries the board record and fixtures. Use its pinned publication commit as the base for an isolated implementation branch, with the merge commit as the behavior and performance comparison. Read [AGENTS.md](../../../../AGENTS.md), the [release gate](../../RELEASE_GATE.md), [stable API inventory](../../STABLE_API_0.29.md), [Cycle 002 independent re-review](../002/INDEPENDENT_REREVIEW.md) and the [Cycle 003 findings](SUMMARY.md).

## ARCH-0001 · Align solver convergence with bounded residual verification

Use the saved local and single-host MPI witnesses. For scalar `A=[[3]], b=[1]` at `tol=1e-18`, CG, MINRES, GMRES and BiCGSTAB claim success for NumC, typed Float64 and CSR when the true residual is `2^-54`. LSQR and LSMR reproduce the false success through a structured diagonal operator. On two ranks, PCG on `[[4,-1],[-1,4]] x=[1,1]` claims success at `rtol=1e-18` while `dist.verify` refuses the result. Both pass at `1e-12`.

Reuse the existing bounded residual machinery. Keep recurrence estimates for iteration and tracing. Check every affected success path, including early exits and final reporting. Preserve the existing result fields and document inconclusive or unattainable stops. Preserve explicit-matrix least-squares behavior and the exclusion of structured least-squares stationarity. Charge workspace and measure any additional operator passes or MPI reductions.

Acceptance requires exact and achievable-tolerance controls across the affected methods and representations, a two-rank run with a deadline, and matched-accuracy timing and workspace for representative affected solves. Keep prior linear and spectral receipt, least-squares and MPI regressions green in the relevant configurations.

## ARCH-0002 · Correct cancellation in the supported CSR VJP

For the 3×1 CSR column `[2^100,2,-2^100]`, tracked Float64 `x=[1]` and output seed `[1,1,1]`, the VJP reports `[0]`. Exact arithmetic and direct transpose yield `[2]`.

Reuse compensated transpose accumulation where practical for fixed coefficients and the supported explicit-values path. Keep the existing public API, gradient layout and sparse storage. Charge any added workspace.

Acceptance requires the exact witness, ordinary analytic derivatives, signed-stride seed coverage, adjoint consistency, and admission and recovery around any added workspace threshold.

## ARCH-0004 · Release failed sparse outputs before exception handling

With eight tensor bytes free, a 1×1 CSR with value `1e308` times `[2]` produces a nonfinite error. NumC and tracked Float64 leave eight charged bytes at the catch handler and cause an immediate valid retry to fail under normal GC. Ordinary typed Float64 releases the output before catch and the valid product returns `[6]`.

Apply the existing unpublished-buffer cleanup rule or an equally narrow ownership mechanism. Preserve input and published-output ownership and error semantics.

Acceptance requires zero extra live tensor bytes in the catch handler and a same-budget retry yielding `[6]` without explicit collection. Exercise NumC, typed and tracked inputs under normal and stress GC with focused sanitizer coverage.

## Implementation boundary and return evidence

The requested scope is ARCH-0001, ARCH-0002 and ARCH-0004. Leave ARCH-0003, ARCH-0005, FREEZE-0001 and FREEZE-0002 available for the owner's separate decisions. Leave physical laptop qualification for the board. Run local checks only, including the targeted reproductions and relevant suites. Record skips and configuration limits.

Return the exact implementation commit, per-finding changes, reproducible commands and results, compatibility, resource and performance effects, and remaining limitations. Keep the changes easy to review by ID and ready for independent verification. [Baseline reproductions](../../evidence/cycle-003/README.md)

[Implementation results and independent re-review evidence](IMPLEMENTATION_RESULTS.md)

[Independent re-review and ARCH-0006 corrective handoff](RETURN_TO_IMPLEMENTATION.md)
