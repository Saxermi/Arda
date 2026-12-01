# Arda Scientific and Technical Review Board

The board reviews Arda's language, numerical methods, implementation and usability against its scientific mission and published release requirements. The owner commissions each cycle and makes all release and design decisions. The board may inspect and validate the project and write in this directory. It has no implementation authority. [Review charter](REVIEW_CHARTER.md)

## Records

| File | Use |
| --- | --- |
| [Cycle 003 independent re-review](cycles/003/INDEPENDENT_REREVIEW.md) | HOLD at `8ea98ab`, ARCH-0006 reproduction and remaining 1.0 gates |
| [Cycle 003 post-merge review](cycles/003/SUMMARY.md) | Architecture, maintainability and 1.0 recommendation at the PR #17 merge |
| [Cycle 002 independent re-review](cycles/002/INDEPENDENT_REREVIEW.md) | Merge clearance for `bb42a11`, per-finding evidence and remaining 1.0 gates |
| [Cycle 002](cycles/002/SUMMARY.md) | Independent verification of the Cycle 001 fix branch, 22 verdicts and return to implementation |
| [Cycle 001](cycles/001/SUMMARY.md) | Pinned revision, specialist reports, findings and disposition for the first review |
| [Findings registry](FINDINGS_REGISTRY.md) and [structured source](findings.json) | Permanent identifiers and auditable issue history |
| [Decision register](DECISION_REGISTER.md) | Consequential proposals, alternatives and owner decisions |
| [Completeness](COMPLETENESS_MATRIX.md), [integration](INTEGRATION_MATRIX.md) and [validation](VALIDATION_MATRIX.md) | Feature scope, interactions and strength of evidence |
| [Implementation handover](IMPLEMENTATION_HANDOVER.md) | Dependency-ordered recommendations and verification conditions |
| [Release gate](RELEASE_GATE.md) and [external validation](EXTERNAL_VALIDATION.md) | Release decision criteria, environment gaps and proposed procedures |
| [`evidence/`](evidence/) | Local commands, fixtures, analytical references and retained results |

## Running a review cycle

1. Pin the repository revision and record the environment. Read `AGENTS.md`, the previous cycle and the active release requirements. Check for a clean scientific baseline and previous finding and decision identifiers.
2. Commission separate initial passes for language/compiler engineering, numerical mathematics, runtime reliability, HPC/resources, verification, developer experience and language coherence. Compare their findings after the independent passes. Record disagreements and have the coherence specialist evaluate dependencies and conflicts.
3. Run bounded local validation. Record commands, build configurations, inputs, reference methods, tolerances, output and limitations. Observe the repository's local-only policy. Retain review fixtures here and keep large build outputs and datasets outside the record.
4. Update `findings.json` as the authoritative source, preserve historical entries and run `python3 docs/reviews/evidence/validation-scripts/render_registry.py` from the repository root. A permanent ID survives title, scope and status changes. For duplicates, split findings or merged findings, retain relationships and IDs.
5. Review the matrices, publish the decision proposals and a prioritized handover, and make a GO, CONDITIONAL GO or NO-GO recommendation. End the review after presenting the results. The owner provides any approved implementation plan separately.
6. In a subsequent numbered cycle, inspect the actual implementation diff and rerun the original acceptance checks and relevant regressions. Change an issue to independently verified only with linked evidence. Reopen regressions and preserve approved, rejected, deferred and independently verified history. Obtain a fresh independent review before 1.0.

## Registry conventions

Finding prefixes identify the primary discipline, including `LANG`, `NUM`, `SAFE`, `HPC`, `QA`, `DX`, `COH`, `GAP`, `ARCH` and `API`. Categories explain the nature of the defect or proposal. Severity measures impact, confidence describes the weight of evidence, complexity estimates implementation effort, and release-blocking status measures the effect on Arda's 1.0 commitment. These properties are recorded independently. Evidence describes whether the result was experimentally reproduced, mathematically demonstrated, established from source, supported by references, or remains a hypothesis or recommendation.

Initial statuses include Open, Requires further investigation, Awaiting owner decision and Cannot currently be verified. Record later states as Approved for implementation, Implementation in progress, Awaiting independent verification, Partially resolved, Resolved and independently verified, Regression detected, Reopened, Deferred with justification, Rejected with justification or Duplicate. Owner decisions and implementation events require an actual record. A planned regression test is tracked as a proposed check until its result is available.

[Cycle 001 implementation handoff](IMPLEMENTATION_STATUS.md) · [0.29 stable API inventory draft](STABLE_API_0.29.md)
