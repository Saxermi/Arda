# Design decision register

The table preserves the proposals made in Cycle 001. Current owner dispositions follow the table. The IDs persist across future cycles. Proposals can be approved, rejected or deferred with a date, scope and reason. The cycle reports are the technical evidence. [Findings registry](FINDINGS_REGISTRY.md)

| ID | Current design and risk | Board proposal and alternatives | Effects, migration and timing |
| --- | --- | --- | --- |
| DEC-001 · Logical operators | `not` and `!` are tight aliases. Unparenthesized membership and equality negations can silently do the wrong computation from a reader's perspective. Comparisons can chain into a runtime type failure. LANG-0002 | Give word `not` Boolean precedence and keep symbolic `!` tight. Reject chains with an explanatory diagnostic unless choosing full short-circuit, single-evaluation chain semantics now. Keeping tight aliases with explicit parentheses is viable and preserves old evaluation order. | Requires parsing, formatter and documentation parity. Parentheses preserve affected pre-1.0 programs. Decide before grammar freeze because a later precedence change silently shifts behavior. |
| DEC-002 · Numeric text | Lexer uses native locale parsing. Display uses compact Float64 text and may lose knowledge of the value and type. LANG-0001/3 | Correct lexical invariance unconditionally. Keep compact human display and publish a separate machine-text contract with shortest-round-trip or 17-digit Float64 and a typed parse path. Alternatively make the default canonical and update every golden/text consumer. | A separate path reduces migration, while a canonical default avoids accidental copying of lossy results. Specify signed zero, locale, decimal grammar and nonfinite values before freezing text and external formats. |
| DEC-003 · Spectral and least-squares reports | Local-relative spectral metric degenerates near zero. Iterative stopping reasons and exported verification can conflate different measurements. NUM-0002/3, QA-0001, COH-0002 | Correct false success first. Keep existing measurements as labeled historical metrics and add normwise spectral backward error where the norm or a defensible bound is available. Use an additive verified measurement record containing criterion, units, threshold, residual origin, backend and applicability. A manual adapter or versioned replacement are viable. | Extra operator norm work or global reductions have real cost. Distinguish an estimate, recomputed residual and independent external check. Map old fields explicitly without reinterpreting them. Decide before freezing the result and report format. |
| DEC-004 · Scientific array inputs | NumC and typed Float64, views and mapped arrays have different eligibility for mathematically equivalent calls. Distribution also has explicit ownership and global index constraints. COH-0001, HPC-0002/3, SAFE-0004 | Use shared capability-aware read access for the agreed stable Float64 surface. Keep documented result types and honor budgets. Add typed generic MPI CSR or define a bounded explicit ingress. An explicit adapter per unsupported layout or new coherent operator frontend are alternatives. | Reduces boxing and unnecessary copies. Signed strides, storage extraction, AD and MPI lifetime need deliberate rules. A universal type promise would overreach. Decide before whitelisting stable entry points and add an adapter migration map. |
| DEC-005 · Recoverable runtime behavior | Managed limit can retain earlier reachability. Control-flow stop during import poisons the cache. C handle allocation failures can terminate the host. SAFE-0001–4 | Correct false limit and recoverable C status failures. Prefer explicit retry/invalidate for resource-aborted module initialization with defined object state and side effects. An explicitly documented new-VM requirement is viable with a fully tested persistent session contract. Automatic retry should require an enforceable side-effect model. | Define safe points, status codes, ownership and release guarantees. Runtime compatibility is easier to establish before callers depend on incidental partial state. Decide module replay and any ABI narrowing before freeze. |
| DEC-006 · Distribution and project paths | Source-tree tools and embedding work. Copied executable omits advertised tools. Relative data reads follow the caller path. DX-0001/3 | Provide a relocatable version-matched tools and ABI distribution. Keep direct script working-directory behavior and add/document an explicit project run location for scientific programs. Separate named runtime/tool artifacts and project-relative defaults both remain viable. | Moving the implicit data root can redirect outputs and requires migration. A full prefix improves discoverability with packaging maintenance. Require clean archive, relocation and version checks before announcing stable installation. |
| DEC-007 · Build and scientific run provenance | Input receipts record hashes with limited runtime identity. Eager provider and interruptible scheduling reports carry misleading or incomplete metadata. DX-0004, HPC-0001/4 | Keep input receipts and add a versioned replay record identifying release, executable/build, actual or unknown provider/workers, precision, backend options, rank configuration and checked tolerances. Separate artifact or optional versioned record are viable. | Unknown avoids false provider claims. Old receipts keep their scope. R2 replay acceptance needs another qualified system. Freeze only the stable schema and label exploratory telemetry. |
| DEC-008 · Stable numerical range | Inverse FFT's unstated exponent behavior permits intermediate overflow with representable inverse output. NUM-0004 | Prefer finite exponent-aware staged scaling and exact test controls, including subnormals. Alternatively publish an explicit validated range and diagnose unsupported values. | Scaling alters the rounding envelope. A range limit narrows advertised scope. Compare error and throughput and decide before freezing numerical guarantees. |
| DEC-009 · Stable distributed and optional scope | A stable basic MPI Vector/CSR and SPD solver with physical multi-node evidence is a stated 1.0 condition. Several advanced acceleration and ML paths are experimental. COH-0002, HPC-0003, EXT-04 | Keep the existing MPI gate and schedule a verified two-node run. If an allocation genuinely cannot be obtained, explicitly choose whether to hold 1.0 or change the contract with basic MPI clearly downgraded or deferred. Advanced GPU, broad JIT and large model features can retain current experimental scope. | A scope change affects user expectations and stable API inventory. Publish the choice and rationale prior to freeze. Single-host evidence does not meet physical deployment acceptance. |

The coherence pass found dependent design choices across DEC-003, DEC-004 and DEC-007. Shared reporting can standardize the meaning of measurements while retaining representation-specific metadata. Verification fixes and bounded ownership should lead those designs. The board found no substantiated need to add general complex solvers, sparse direct LU or universal distributed AD to 1.0. The review did not identify a material specialist disagreement over the NO-GO recommendation. Algorithm choices and owner scope choices remain open. [Cross-specialist assessment](cycles/001/COHERENCE.md)

## Owner dispositions after Cycle 001

Recorded 2026-11-30. Cycle 001 findings and measurements retain their original dispositions and evidence.

| ID | Owner decision |
| --- | --- |
| DEC-001 | Give word `not` Boolean precedence, retain tight symbolic `!`, and reject comparison chains with an explanatory diagnostic. |
| DEC-002, DEC-003, DEC-004, DEC-007 | Hold public contract additions until the owner has reviewed the stable API inventory. Correctness repairs within the current contracts can proceed. |
| DEC-005 | A VM whose module initialization was aborted by a resource limit requires a new VM to retry that module. |
| DEC-006 | Keep direct script behavior and implement an explicit project run directory. Distribution compatibility remains subject to independent review. |
| DEC-009 | Defer physical multi-node qualification because no cluster is available for this release. The deferred qualification is nonblocking for 1.0. Claims about optional MPI are limited to the configurations actually tested. Multi-node support and scaling remain unqualified. |

## Owner approvals for the remaining contracts

Recorded 2026-11-30. These approvals replace the earlier hold on public contract additions.

| ID | Approved scope |
| --- | --- |
| DEC-002 | Keep compact display and add explicit locale-independent Float64 machine formatting and typed parsing. Round-trip finite values including negative zero. Give infinities and NaN canonical spellings. NaN payloads are outside the text guarantee. |
| DEC-003 | Keep legacy residual fields and criteria. Add opt-in normwise spectral checks where the operator scale can be established. Add a common MathDoc verification receipt with criterion, units, tolerance and how the residual was obtained. Require explicit absolute criteria for zero right-hand sides and residual verification independent of the stopping estimate for verified export. |
| DEC-004 | Start with read-only Float64 inputs for `linop.apply`, `linop.apply_transpose` and `sparse.matvec`. Document supported layouts and workspace bounds. Preserve output types and existing list callers. Add packed Int64 indices and Float64 values to MPI CSR ingress within tested configurations. Structured least-squares stationarity stays outside the stable guarantee until it can be verified. |
| DEC-005 | Scope the 1.0 C ABI allocation recovery guarantee to tensor copy, clone, borrow and CSR copy, subject to independent verification. General recovery during VM creation and evaluation is deferred. The approved fresh-VM import policy still applies. |
| DEC-007 | Keep existing input receipts and add a versioned replay record. Record executable/build identity, backend, precision, ranks and checked tolerances. Distinguish configured from observed workers. Use `mun` for an unobservable eager CBLAS team and explain serial execution in interruptible IR plans. |

### Later language iteration

Revisit whether the Elvish return keyword `nan` is clear enough in scientific
code, where NaN denotes a floating-point value. The owner deferred this
discussion to a later iteration. The `nan` and `return` spellings remain valid.

## Owner approvals for Cycle 002

The owner approved these decisions on 1 December 2026.

| Decision | Approved behavior |
| --- | --- |
| DEC-010 · NUM-0004 | Keep signed IEEE infinity for overflow at final normalization of a binary64 inverse FFT. Both binary64 APIs apply this policy. |
| DEC-011 · LANG-0004 | Decode decimal source Float64 literals using nearest-even. Restore the embedding thread's floating-point environment after the conversion. |
| DEC-012 · DX-0001 and EXT-05 | Defer native Linux ARM64 qualification because no ARM64 test system is available. It is nonblocking for 1.0. Platform claims are limited to qualified configurations. Ubuntu x86-64 installation qualification and the independent replay requirement still apply. |

The owner scheduled the independent DX-0004 replay under DEC-007 for
the consolidated physical laptop acceptance after independent review and
merge. The replay remains a 1.0 release requirement.
[Physical replay procedure](EXTERNAL_VALIDATION.md#cross-machine-replay-in-the-physical-acceptance-campaign)

[Inverse FFT contract](../../research/implemented/transforms-and-kernels.md#radix-2-fft-and-ifft) · [Literal contract](../PALANTIR_RUNTIME.md#float64-source-literals) · [External validation](EXTERNAL_VALIDATION.md)


## Scoped 1.0 release

**DEC-013.** The maintainer elected to proceed with the tested scope for
1.0 and defer the following items because the required storage capacity
and independent review and participant time are unavailable for the
release window.

| Item deferred from 1.0 acceptance | Publication scope |
| --- | --- |
| 80 GB file reduction and 100 GB fused ACE reduction | Publish the 20 GiB reduction and 2 GiB ACE measurements at their tested sizes. |
| Real-data streaming comparison and full-size tiled file GEMM | Publish the synthetic workload results and the measured configuration limits. |
| Six independent usability pilots | Report maintainer and implementation workflow results. Independent participant validation remains open. |
| Remaining independent corrective checks and fresh independent readiness review | Record the maintainer's release decision as a release-specific exception to the charter. Unverified findings remain open for independent follow-up. |
| Additional physical systems, native platforms and multi-node MPI outside the tested scope | Report the completed cloud-to-physical-host replay and single-host MPI measurements. Qualification of additional configurations remains deferred. |

This decision changes the pre-release disposition of these items.
The [release gate](RELEASE_GATE.md) retains the final version, archive,
artifact, installation and ABI checks before publication.

## Arda 1.0 API and release name

**DEC-014.** The maintainer approved the documented stable API scope for
Arda 1.0. The compatibility commitment applies to the supported
combinations in the inventory, including C ABI 1 and the reviewed ELF
export allowlist. Experimental tiers and deferred configurations keep
their documented status under DEC-013.

The public release name is **Arda 1.0.0**. **Valinor** remains the
development codename of the 0.29 milestone in the roadmap.
[Stable API inventory](STABLE_API_0.29.md) · [Release gate](RELEASE_GATE.md)
