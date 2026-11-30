# Independent software quality and verification assessment

Cycle 001 · 2026-11-30 · revision `330e94ce1c850e5c01b0154a21b89b9c42383574`

## Recommendation

Hold the verification and reproducible-report gate open. The numerical references use sound methods where they apply, but `solver.verify_eigen` can certify a mathematically incorrect eigenpair and propagate that result into a verified report.

## QA-0001 — A verified eigenpair changes status when its vector is rescaled

**High · release-blocking · experimentally reproduced and mathematically demonstrated · open.**

The [documented residual](../../../../research/implemented/aule-solvers.md#0194-verification-trace-and-execution-contracts) is $\lVert Ax-\lambda x\rVert_2/(\lVert Ax\rVert_2+|\lambda|\lVert x\rVert_2)$. It is invariant under common nonzero scaling of the real or complex eigenvector. In the one-dimensional case $A=[a]$, $\lambda=2a$, and $x\ne0$, the residual is exactly $1/3$. The test evaluates the represented binary64 constants as exact rational numbers in Python. Both `x=[1]` and `x=[1e-200]` with `a=1e-200` give `1/3` in that independent calculation.

The portable build under GC stress returned residual `0.333333333333333`, verified `false`, for the unit vector and residual `0`, verified `true`, for the small vector, in all three tested formats. The formats were a legacy NumC dense matrix, a matrix-free diagonal, and native CSR. The separate specialist probe also checked the exact eigenvalue `λ=a` and observed an accepted residual of zero for the small vector. The chair independently executed the saved fixture, which checks the incorrect pair through each format and then supplies the chosen tolerance in the returned map for `mathdoc.export(require_verified:true)`. All three incorrect small-vector results reached publication. The observed report contains `verification_checked=true` and `verified=true`. See the [recorded run](../../evidence/results/qa-eigen-scale.txt) and [Arda fixture](../../evidence/reproductions/qa_eigen_scale.arda).

Run from the repository root with the standard Python library and a local build.

```sh
python3 docs/reviews/evidence/validation-scripts/qa_eigen_scale.py \
  build/blas0-lapack0-sanitize0/arda
```

The [eigen residual implementation](../../../../src/solver_verify.c#L201) sends the original vector to a double-output operator and stores residual components back in double before the norm is formed. Scale information is lost if either value underflows. Widening the subtraction cannot restore operator outputs that have already rounded to zero. The [report exporter](../../../../src/mathdoc_report.c#L174) checks the supplied observation and tolerance according to its contract. The false numerical certification originates in the verifier.

**Acceptance.** Both observed scale regimes and all three representations must reject the incorrect pair at `tol=1e-10`, with a residual within `1e-14` of `1/3`. The exact eigenpair must pass at each scale. Add complex vectors with a shared scale, both valid and incorrect pairs, and representative large scales for which the raw intermediate product would overflow but the residual is representable. Compare to rational or high-precision arithmetic. Include a pipeline check that a failed result with the caller's tolerance prevents report publication and preserves a prior valid report. Run the focused tests on portable, available BLAS/LAPACK, and sanitizer configurations. The complex and upper-range follow-up cases are proposed acceptance coverage.

**Recommendation and trade-offs.** Normalize the vector with a scale-safe factor, common to its real and imaginary components, before operator apply. Preserve the input norm as an observation. Carry a suitable common scale through denominator and residual formation so intermediate overflow or underflow cannot turn a mismatch into a verified zero. For operator formats whose result cannot be computed reliably at the required scale, return an explicit inconclusive or numerical failure. A shared scale-aware operator apply can handle more coefficient regimes and callers, with more implementation and cross-representation validation work. A conservative numerical failure prevents false certification but reduces coverage. Ordinary already-scaled cases and the public residual formula should retain their semantics. Review `solver_eigen_residual` callers before changing its internal contract.

## Existing verification and evidence limits

| Coverage examined | Evidence and remaining scope |
| --- | --- |
| Dense solving and refinement | The Mandos references independently evaluate binary output using exact input conversion and high-precision residual arithmetic. Seeded well-conditioned and Hilbert cases exercise normwise backward error and condition-scaled forward comparison. Mixed precision is compared at equivalent residual quality. |
| Sparse solving | The Mandos SPD case measures the independent binary residual at both a forced early stop and convergence. The selected symmetric case establishes the stated criterion for that case. Near-range extreme operands and cross-storage precision remain separate checks. |
| ODEs, PDEs and tensor AD | Manufactured decay and heat modes check observed order at three resolutions. A tensor gradient uses both a closed form and a centered difference. Coverage is limited to selected smooth regimes. |
| Eigen and SVD verifier | The Aulë regression has a small exact complex rotation eigenpair and valid and invalid ordinary-scale SVD triplets. The nearby scale suite targets the linear-system verifier and condition estimate. The eigenpair scaling fixture adds a separate invariant to the verification coverage. |
| Introspection and reports | Mandos checks static formula meaning with a rational evaluator, random state and side-effect sentinels, and bounded trace recovery. Imladris checks report publication against supplied observations and separately checks reproduction hashes. The cross-feature verifier-to-export check above closes a distinct gap in the tested pipeline. |

See the [Mandos numerical references](../../../../tests/reference_mandos.py), [Aulë verification regressions](../../../../tests/test_aule.py), [AMDE checks](../../../../tests/test_mandos_amde.py), and [Imladris workflows](../../../../tests/test_imladris.py). The chair's test logs record build-specific suite counts, optional dependency skips, platforms and commands. This specialist assessment relied on a focused portable execution, existing test inspection and exact symbolic or rational comparisons. Other combinations in the 1.0 scope remain unverified by this assessment.
