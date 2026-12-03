---
name: asctile-verify-operator
description: Use when a complete AscTile design brief and operator.py + CONFIG.json candidate exist and must be judged — generating the independent per-run driver/oracle, validating verification itself, running the requested compile/runtime/correctness/measurement sequence on the selected simulator or NPU backend, applying the route checklist, classifying independent outcome axes and scoped results, and owning the final Deliver report. Final stage of the Design → Implement → Verify pipeline. Not for writing or patching candidate kernels or configuration; invalid verification must never trigger implementation changes.
compatibility: Requires the installed pyasc package (`from asc.experimental import asctile`) and the CANN/runtime capabilities selected by the brief. Host backend, tensor residency, device profile, and execution backend are independent brief/execution choices. The Ascend950PR_9599 simulator is the currently validated execution profile, not a universal activation gate; the NPU procedure is provisional until accepted. Plain Python only — no pytest, no conftest.py, no pyasc checkout.
---

# AscTile: Verify Operator

## Overview

Verify consumes a complete design brief and an unmodified `operator.py + CONFIG.json`
candidate. It generates an independent per-run driver and oracle from its canonical recipe,
checks every semantic output against the brief's reference, executes only the selected
backend, applies the route checklist, classifies each variant on independent axes, and owns
Deliver. Verify never edits candidate code/configuration or the brief. Local candidate defects
return to Implement; structural or brief-contract defects return to Design for a complete
brief reissue, after which Implement synchronizes the candidate.

Implement smoke is diagnostic only. Authoritative Verify uses newly generated run-local
sources and evidence, never the smoke driver, a candidate self-report, or candidate-created
measurements. Verify authors RESULT separately from driver execution and publishes it through
the canonical STATE transaction.

## Entry Preconditions

Require all of the following before judging the candidate:

- the original task and a complete, feasible brief with concrete semantics, variants,
  tensors, output mapping, mutability/aliasing, zero-extent and other boundary behavior,
  deterministic inputs, independent reference, per-output comparison/determinism rules,
  requested execution, verification scope, and measurement terms;
- the self-contained `operator.py + CONFIG.json` candidate with the exact keyword-only
  `launch` boundary, no sibling candidate imports, and no runtime dependencies beyond the
  installed environment selected by the brief;
- the user's configured installed-package/CANN/backend environment and the isolated
  execution/profiling capabilities required by the selected backend;
- Implement's candidate-ready or other canonical STATE handoff and matching content hashes.
  Smoke evidence may guide reproduction but never substitutes for independent evidence.

An absent/incomplete brief returns to Design; an absent candidate returns to Implement. Do not
fill semantic gaps by inferring intent from candidate code. An unavailable backend is an
environment capability outcome, not `out_of_scope`, a candidate defect, or permission to fall
back.

## STATE entry and ownership

Before verification, classification, retry, delivery, or repair, load
[the canonical STATE contract](references/state.md), shipped as
`skills/asctile-verify-operator/references/state.md`. Reconcile pending publication,
current-result/report integrity, overlays, and orphaned records exactly as specified there.
`STATE.json` is the only routing authority; Verify does not give top-level RESULT or report
files independent routing votes and does not duplicate their precedence rules here.

Verify owns the canonical driver/oracle recipe, independent run evidence, authoritative
RESULT/current_result publication, STATE/report repair, and Verify-authored report bodies
under `runs/reports/`. It never repairs `operator.py`, `CONFIG.json`, or `brief.md`; typed
Implement/Design repair and all successor writes follow the canonical staged transaction.

## Route and backend references

Load exactly the brief's route row, the
[canonical driver/oracle recipe](references/harness.md), and the reference for the selected
execution backend: [simulator](references/simulator.md) or
[provisional NPU](references/npu.md). These are direct reads; do not inspect another route's
checklist. Never substitute simulator evidence for an NPU request or NPU evidence for a
simulator request.

| Route | Route references | Backend references |
|---|---|---|
| `vector` | [references/vector.md](references/vector.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md` |
| `cube` | [references/cube.md](references/cube.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md` |
| `cube_vector` | [references/cube.md](references/cube.md) + [references/cube-vector.md](references/cube-vector.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md`; do not load the full `vector.md` playbook |

Backend references supply installed preflight, launch synchronization, memory/residency,
output-capture, and metric mechanics. They do not create a candidate driver, candidate variant
selector, candidate RESULT/STATE write, universal sample count, or second routing procedure.

## Backend selection matrix

Apply this matrix before generating an authoritative run. Availability means the actual
installed runtime, selected device profile, host integration, and required metric capability
pass preflight. Validated means the backend/profile procedure has accepted evidence for the
requested kind of result; availability alone is not validation.

| Request and actual capability | Selection and permitted outcome |
|---|---|
| **Explicit choice: simulator or NPU** | Select only that backend. If it is unavailable, publish `environment_failed` **without fallback**, preserve the exact resume state, and emit no substituted result or ticks. |
| No explicit choice; exactly one validated backend is available | select that backend and retain its explicit execution identity. An available-but-unvalidated backend does not satisfy this row. |
| Both validated backends available; correctness scope | Default to simulator. An explicit NPU request still takes precedence. |
| Both backends available; performance scope | Default to NPU only when the NPU protocol is validated. Otherwise select simulator with an explicit **simulator-relative limitation**, never an NPU or hardware-performance claim. |
| NPU is available but unvalidated | Permit only an explicitly marked `validation_only` run. It is **not a supported PASS** and does not establish backend support. Authoritative performance requires protocol acceptance; a limited validation-only outcome instead requires separate user consent and remains `scope=validation_only`, never `scope=performance`. |
| No validated runtime is available | Use only a pre-authorized compile-only limited outcome when compilation itself is available; otherwise publish `environment_failed`. An unvalidated NPU validation run does not silently satisfy correctness or performance delivery. |

Record the requested and effective backend, profile/architecture, host backend, tensor
residency, device ID, availability, validation status, and limitation in run evidence and
`STATE.execution`. The backend fixed in `STATE.execution` never changes within a run, retry,
comparison, or future A/B/Tune ledger. Simulator and NPU evidence and metrics are never mixed,
converted, or aggregated. Cross-backend performance comparison is forbidden.

On the current evaluation host, NPU acceptance is `not_run`; an unavailable or unexecuted NPU
is never PASS. This host fact does not deactivate generic Design or create a product-scope
refusal.

## Procedure

Perform these gates **in order**. A failed verification-validity gate cannot generate an
implementation backtrack.

### 1. Verification validity precedes backtracking

Generate the immutable run-local `verify_driver.py` and `verify_oracle.py` from
[references/harness.md](references/harness.md). Establish the oracle from the original request
and machine-readable Design brief, not from candidate output, printed `PASS`, smoke evidence,
implementation intermediates, or a baseline. Check:

- exact math/reference, every semantic output and alias, input dtypes/shapes/layouts,
  deterministic generator/seed/operand draw order, per-output and per-variant evaluation
  precision/evaluation order/intermediate and final casts, comparison method, NaN/Inf and
  signed-zero policy, tolerances, and determinism;
- true logical boundaries, zero extents versus nonempty empty-domain identities, every mutable
  output guard, initial snapshots/restores, zero-launch no-access behavior, and every declared
  variant including tails and special cases. For each declared `new_output`, the generated driver
  owns allocation and 64-byte-per-side guards and passes the payload in `inputs`; guard settings
  and evidence remain Verify-owned and outside candidate CONFIG/bookkeeping;
- verifier environment, exact driver CLI, separate submission/variant processes, cache state,
  outer/effective environment records, toolchain identity, selected backend procedure, and
  metric scope;
- candidate artifact layout, effective configuration merge, unique module import, arbitrary
  CWD independence, and whether the run-local driver actually computes the brief's oracle and
  captures evidence rather than printing labels.

If **Verify's** reference, generated driver, oracle, environment, backend procedure, or
evidence is wrong or incomplete, mark only that verification attempt invalid, discard its
verdict and measurements, and correct or rerun verification. A noncanonical Verify
driver/oracle is `verify_retry` with no code change. If the brief contradicts the original
request, return that contract defect to Design without touching the candidate. Once independent
verification is valid, candidate route substitution, an illegal artifact/launch/output/config
contract, candidate-owned authoritative measurement, or candidate tampering is
`invalid_submission` and returns the corresponding local/host defect to Implement.

### 2. Audit structure and configuration generically

Apply only the loaded route checklist to the mechanisms selected by the brief. Read kernel and
host source, compare actual launch and loop structure with `CONFIG.json` and run evidence, and
prove coverage, legal residency, memory capacity, real extents, mutation semantics, and numeric
outputs. Do not require a prior operator example, a historical fixed template, a fixed epilogue,
or a specific operator name. A numerically passing output does not erase route substitution,
out-of-bounds access, hidden mutation, or configuration disagreement.

The candidate has exactly one keyword-only call boundary:

```python
def launch(
    *,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    variant: str,
) -> Mapping[str, Any]:
    ...
```

`config` is the driver's full effective mapping and `inputs` includes driver-supplied
`new_output` targets in addition to named runtime inputs. The return contains exactly every
declared semantic output, including auxiliary and in-place mutations. The candidate must fill
and return the identical supplied new-output tensors; a candidate-owned replacement or new
allocation is `invalid_submission`. Existing in-place/accumulated inputs are restored, not
replaced. Zero-launch outputs retain their exact declared empty driver-supplied storage.
Multi-kernel, multi-launch, multi-output, in-place/accumulate, and zero-launch implementations
use this same contract. Every JIT launch is inside `launch`; a direct launch elsewhere,
protocol-facing candidate entrypoint, candidate-owned authoritative measurement, or RESULT/STATE
write is `invalid_submission`. The candidate has no sibling candidate imports and no
task/brief/run/report bookkeeping. Audit also forbids `asctile.set_platform`, environment
mutation (including `os.environ` writes), and backend/profile selection inside `operator.py`.
The driver rechecks the effective backend/profile after every launch before accepting evidence.

### 3. Run the canonical protocol per variant

Follow [references/harness.md](references/harness.md) and only the selected backend reference:

1. For each submission/variant, create fresh immutable run sources and invoke the exact CLI in
   a separate process with the deterministic environment gate. Use intentional dry-run only
   for the fresh-cache compile-only invocation. Require real compilation and active-profile
   memory checks where applicable, with unchanged full storage for every mutable output.
   Candidate-caused compilation failure is `compile=failed`; a Verify-generated driver failure
   is invalid verification, not a candidate compile defect.
2. In each required runtime process, establish the requested backend/profile, host backend,
   tensor residency, and environment facts independently. The **Verify-generated driver**
   generates the inputs and independent reference, allocates every declared `new_output` with
   64-byte-per-side dtype-derived guards, and passes each payload in `inputs` under its output
   name. It invokes `launch`, synchronizes/captures, rechecks effective backend/profile after
   every launch, reads simulator ticks or the NPU profiler itself, and writes hash-bound evidence.
   Candidate self-PASS, candidate-reported ticks, profiler values, or timing files are never
   authority.
3. Before every warmup and every measured launch, restore every mutable tensor from the
   driver's declared initial snapshot outside the measured interval. The oracle always computes
   single-launch semantics from that original state. After interval completion and before
   restoration, capture and check the warmup and every measured output, dtype, shape, and guard.
   Zero-launch cases require no task or tensor storage access and have measurement
   `not_applicable`.
4. Only after correctness passes, collect measurement under the brief's explicit metric/scope,
   warmup/sample/repeat/process/cache/synchronization/noise/retry rules. Multi-launch metrics
   never silently select the first kernel. Keep compile, execution, correctness, measurement,
   and comparison separate. Correctness remains `pass` when measurement is unavailable, failed,
   or inconclusive.
5. Preserve every invocation and failure. Do not silently retry, edit tolerances, repair source,
   average deviations away, discard inconvenient samples, or report a metric for an incorrect
   variant. Repeat artifact-contract runs from an arbitrary CWD outside task/submission/run
   roots. Never execute a smoke driver as the authoritative run driver.

### 4. Attribute execution and measurement failures independently

Use the first validly established failure and preserve its raw evidence:

| Condition | Independent axes and route |
|---|---|
| Candidate-caused launch failure on warmup or a measured launch | `execution=failed`; correctness is `not_checked` if no output exists or `fail` for a demonstrated wrong output. If no valid metric exists, measurement is `not_applicable`. Route the candidate defect to Implement; **never reclassify** it as `measurement=failed` or `measurement=inconclusive`. |
| Launch completes but an incorrect measured output or guard is observed | `execution=pass`, `correctness=fail`, no performance result, and no measurement noise rationale. Preserve that repetition and route the candidate defect. |
| Verify-owned tick/profiler collector or aggregation procedure fails | `measurement=failed` when launch/output correctness was independently established; otherwise do not invent correctness. Invalid Verify procedure → `verify_retry`, not Implement. |
| Required measurement capability is absent after correctness was established | `measurement=unavailable`, retain `correctness=pass`, and apply the scoped retry/exhaustion matrix. A backend unavailable before authoritative execution instead follows `environment_failed`. |
| Valid samples fail the brief's noise/dispersion/reproducibility rule, including host contention | `measurement=inconclusive`, retain `correctness=pass`; this is **not a candidate defect**. Retry only measurement under the task contract with exact resume state. |

A candidate-caused launch failure is never hidden by later candidate-printed PASS or ticks.
Conversely, a valid candidate with noisy measurement is not sent to Implement merely for being
slow or noisy.

### 5. Outcome axes and scoped delivery

Authoritative RESULT/evidence uses exactly these axis values, with no `run_failed` or combined
correctness/performance status:

| Axis | Allowed values |
|---|---|
| `submission` | `valid`, `invalid_submission`, `not_checked` |
| `compile` | `not_run`, `pass`, `failed`, `not_applicable` |
| `execution` | `not_run`, `pass`, `failed`, `unavailable`, `not_applicable` |
| `correctness` | `not_checked`, `pass`, `fail`, `not_applicable` |
| `measurement` | `not_requested`, `measured`, `inconclusive`, `unavailable`, `failed`, `not_applicable` |
| `comparison` | `not_requested`, `not_applicable`, `accept`, `reject`, `inconclusive` |

Patch 2 comparison is informational and cannot produce a promotion verdict;
`accept|reject` belongs only to the later Tune comparison mode. A contract/backend mismatch can
make evidence incomparable and `comparison=inconclusive`; it never licenses cross-backend
conversion or promotion.

Apply this scoped matrix after all required variants are classified:

| Requested/authorized scope | Evidence required for delivery | Non-comparable or unsuccessful measurement | Terminal result |
|---|---|---|---|
| `scope=compile_only` | `compile=pass` for every required specialization; execution may be `not_run`, `not_applicable`, or `unavailable` only when the pre-authorized limitation says so; `correctness=not_applicable` and normally `measurement=not_applicable`. | No runtime oracle or metric is invented. | Compile-only delivery has no runtime correctness claim. A candidate compile failure is not delivered. |
| `scope=correctness` | Valid submission, required compile/execution pass, and `correctness=pass` for every required variant/output/guard. Measurement may be `not_requested` or `not_applicable`; no measurement is required. | A previously requested performance measurement may remain `inconclusive`, `unavailable`, or `failed` only in the explicitly permitted fallback row below. | Correctness-only delivery does not require measurement and makes no performance claim. |
| `scope=performance` | Correctness pass plus `measurement=measured` and comparable evidence for **every required variant and metric scope**, with identical applicable execution/verification contracts. A zero-launch `not_applicable` variant must be explicitly outside the required performance set. | While task retries remain: `verify_retry`, exact `resume_state.operation=measurement`, unchanged candidate and unchanged brief revision. After policy exhaustion: mandatory performance → `stopped`; only when the original task permits correctness-only delivery → `delivered/scope=correctness` with an explicit performance limitation. | `delivered/scope=performance` without comparable measurement is forbidden. `measured` but incomparable evidence is also forbidden. No unavailable, failed, inconclusive, not_requested, or not_applicable value satisfies a required performance measurement. |
| `scope=validation_only` | Explicitly marked available-but-unvalidated NPU validation evidence and separate user consent for this limited outcome. | Record the actual validation limitation; never infer support from a successful-looking sample. | Never a supported PASS, never authoritative performance, and never a substitute for protocol acceptance. |

Correctness `pass` survives measurement noise, unavailability, collector failure, or
inconclusiveness. A retry does not change the brief or candidate. **Invalid verification never
reaches scoped delivery**: when a Verify-owned driver/oracle/collector/aggregation defect makes
the procedure invalid, correct the verification procedure and rerun under `verify_retry`; do not
exhaust that invalid attempt into stopped or correctness-limited delivery. Only a validly executed
measurement operation failure with independently valid correctness evidence uses the exhaustion
matrix. After the task-specific retry policy, do not silently downgrade mandatory performance to
correctness: only the original task's explicit correctness-only permission allows that limited
delivery. A slower correct result remains correct and is not automatically rerouted as a local
defect.

### 6. Classify and publish through canonical STATE

Before a defect handoff, read `local_strikes`, `structural_reissues`, and
`uncertain_reductions` from STATE and apply its cap and reset rules. A Verify `local_defect`
with the same `failure_signature` for the last handed-off candidate counts as one unsuccessful
local change before Implement's next hypothesis; record it exactly once and do not double-count
a strike Implement already recorded for that change. Neither brief nor RESULT/report bodies are
counter authorities.

| Verify condition | STATE status / next | Producer record |
|---|---|---|
| Local or `invalid_submission` host/configuration defect | `needs_implement` / `implement` | Immutable `local_defect` report, `next_owner=implement` |
| Structural or brief-contract defect | `needs_design` / `design` | `structural_evidence` or `contract_defect`, `next_owner=design` |
| Verify-owned oracle/driver/procedure invalid, or uncertain reduction required | `verify_retry` / `verify` | `uncertain_triage`, `next_owner=verify`, with the precise reason; no code change |
| Retryable measurement inconclusive/unavailable/failed with correct output | `verify_retry` / `verify` | Exact measurement `resume_state`; correctness pass and identities unchanged |
| Required environment/backend unavailable | `environment_failed` / `verify` | Exact `resume_state`; no substituted candidate result |
| Counter/no-progress/mandatory-measurement policy exhausted | `stopped` / `null` | Terminal Verify RESULT as applicable and supersession receipts |
| Requested scoped outcome accepted | `delivered` / `null` | Authoritative RESULT and `current_result` in the same transaction |

Every defect body includes `id`, task/variant, brief revision/hash, code/config or submission
hashes, exact command/environment/cache, minimal case, first error and log, actual config,
expected-versus-observed evidence, attempted hypotheses, and `failure_signature` for a local
defect. Design reissues a complete brief for structural/contract defects; Implement then
synchronizes `operator.py` and `CONFIG.json` before fresh Verify. When evidence came from
Implement, its `next_owner=verify` entry remains active until Verify atomically publishes the
classified successor overlay and report receipt; there is no direct Implement→Design shortcut.

## Deliver

Verify owns immutable authoritative `runs/<run_id>/RESULT.md`, its run evidence, the
`STATE.current_result` pointer, and the byte-identical top-level convenience RESULT. Verify may
create verification-owned drivers, oracles, reports, and run evidence, but never modifies
`request.md`, `brief.md`, `operator.py`, or `CONFIG.json`. The driver writes run evidence only;
**Verify authors RESULT separately** after validating the complete run. A Verify-owned integrity
failure discovered after delivery enters `quarantined` with Verify ownership under canonical
STATE; silent `delivered` → `delivered` replacement is forbidden.

Every authoritative RESULT carries `task_id`, brief revision/hash, submission ID and separate
code/config hashes, execution/environment/verification fingerprints, requested scope, and all
six independent outcome axes. STATE alone carries counters and routing metadata; RESULT has no
precedence or independent routing role.

Include in Deliver:

- task id, brief identity, route/structure, submission identity, selected/requested backend and
  validation status, exact commands, and log locations;
- per-variant scope and outcome axes, validity/route findings, every semantic output, launch
  sequence, mutation, zero-extent, and no-op branch;
- outer/effective environment records, versions/platform/architecture, host backend, tensor
  residency, device ID, compiler/linker identity, and cache directory/cache-warm state;
- actual per-variant effective configuration and active-profile memory consumption/capacities;
- independent reference/evaluation precision/casts/tolerances, special-value/determinism rules,
  per-output dtype/shape/error and all mutable-output guard results;
- for requested measurement, every raw simulator tick or NPU `ProfilingTask`, actual metric
  selectors and aggregation, warmup/measured correctness results, synchronization facts,
  snapshot/restore evidence, repeat/noise disposition, and comparability limitation;
- immutable run manifest paths binding brief/code/config/submission hashes, execution, variant,
  process/run ID, generated source hashes, and captured outputs. Generated source hashes remain
  run-integrity evidence and do not enter the verification fingerprint;
- concerns, whole-launch or named-task metric scope, environment deviations, and any local or
  structural defect/backtrack. Preserve failed and inconclusive outcomes rather than hiding
  them.

Simulator ticks are not hardware latency and the interval includes the complete synchronized
launcher path, not proven compute-only cycles. NPU task time is its explicitly selected device
metric, not automatically whole-application wall time. Never convert between them or compute
speedup from failed/incomparable evidence. Verify delivers evidence and classification; it does
not modify implementation to obtain a better report or perform Tune promotion in Patch 2.

## Lifecycle pointer

The producer transitions above are the complete Verify-owned portion of the lifecycle. For
multi-report reduction, exact resume/restoration, terminal/quarantine precedence, reopen,
counters, orphan handling, and staged recovery, use only
[references/state.md](references/state.md); this SKILL intentionally has no second persistent
handoff procedure.

## Hard Boundaries

- No candidate kernel/configuration/brief edits, no pytest/conftest/checkout dependency, no
  package installation, and no CANN modification.
- Correctness is judged against Design's exact reference and the Verify-owned independent
  oracle, not candidate or smoke self-report.
- Verification validity comes before any backtrack; invalid verification changes no code.
- Explicit backend selection is never substituted; unavailable NPU and NPU `not_run` are never
  PASS, and unvalidated NPU evidence is validation-only.
- Structural backtrack means full Design brief reissue plus Implement-owned
  `operator.py + CONFIG.json` synchronization, followed by fresh verification.
