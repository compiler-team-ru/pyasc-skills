---
name: asctile-verify-operator
description: Use when a complete temporary AscTile brief and source-only operator.py candidate require independent executable verification and scoped correctness or measurement classification. A fresh Verify child returns suite evidence for the controlling parent's AC/tool audit and publication after a supported full-suite PASS. Verify-child never publishes, patches candidate kernels, or treats invalid verification as an implementation defect.
compatibility: Requires the installed pyasc package (`from asc.experimental import asctile`) and the CANN/runtime capabilities selected by the brief. Host backend, tensor residency, device profile, and execution backend are independent brief/execution choices. Plain Python only — no pytest, no conftest.py, no pyasc checkout.
---

# AscTile: Verify Operator

## Overview

The controlling parent dispatches Design, Implement, and Verify as **separate fresh child
sessions**. The parent authors no brief, candidate, test, or evidence artifact. A fresh Verify-child
consumes the original request without Implement reasoning, the complete temporary
`<session-temp>/pyasc/<run-id>/brief.md`, the working
`<session-temp>/pyasc/<run-id>/operator.py`, and the selected execution contract. It derives
acceptance from the request and brief rather than candidate explanations, smoke claims, candidate
output, or implementation intermediates.

Verify-child alone creates or reviews/adopts
`<session-temp>/pyasc/<run-id>/test_operator.py`. Implement-child must not create, edit, read, or
run `test_operator.py`. Verify-child never edits `brief.md` or `operator.py`; candidate repair
belongs to a fresh Implement child and structural repair belongs to a fresh Design child.
Verify-child returns the suite, raw process results, and declared AC evidence to the parent but
never publishes. The parent performs the mechanical AC audit and tool-based route/source and
child-write audits, then alone performs publication.

The session-temp workspace contains exactly three files: `brief.md`, `operator.py`, and
`test_operator.py`. Before dispatching Design, the parent generates `run-id` as UUID4 hex with
`uuid.uuid4().hex` and uses collision-checked exclusive creation of the run directory. A collision
requires a fresh UUID4 and another exclusive-create attempt; an existing run directory is never
reused. Cache, smoke, profiler, capture, and evaluation output use sibling temp locations.
`<user-output>` is an explicitly selected user destination or the current user-session CWD. Session
temp is never inside `<user-output>`; `<user-output>` is never inside session temp. Use harness
session temp or a disjoint directory under `/tmp`; do not use `<CWD>/.tmp` when the CWD is
`<user-output>`.

Only the parent adds `operator.py` to `<user-output>` after a supported full-suite PASS and the
required AC and tool audits. Every outcome that does not reach a successful `os.replace` leaves
existing user files unchanged; post-replace errors follow the actual-hash rule below. Unrelated
files are never removed. A separate explicit user request and destination are required before
`brief.md`, `test_operator.py`, or any written evaluation material leaves session temp.

## Entry preconditions

Require all of the following before judging the candidate:

- original semantics and a complete feasible brief with tensors, variants, output mapping,
  mutation/aliasing, boundaries, deterministic inputs, independent reference, comparison rules,
  requested execution, scope, any explicit measurement contract, complete AC→variants/scopes and
  permitted-N/A declarations, and both `compile_only_fallback` and
  `correctness_only_after_unsatisfied_measurement` as `permitted|forbidden` (omission defaults each
  to `forbidden`);
- one self-contained source-only `operator.py` with the exact keyword-only boundary, no sibling
  candidate imports, and no runtime dependencies beyond the selected installed environment;
- the user's installed-package/CANN/backend environment and capabilities required by the selected
  execution;
- no missing user-only semantic decision. Missing semantics return a targeted question through the
  parent to a fresh Design child without candidate execution or publication.

An unavailable selected backend is `NOT_RUN`, not a candidate defect and not permission for
fallback. An incomplete brief is a Design contract issue. Invalid Verify never becomes evidence
for an Implement edit.

## Route and backend references

Load exactly the brief's route row, the
[independent test recipe](references/harness.md), and the reference for the selected backend:
[simulator](references/simulator.md) or [provisional NPU](references/npu.md). Never substitute
simulator evidence for an NPU request or NPU evidence for a simulator request.

| Route | Route references | Backend references |
|---|---|---|
| `vector` | [references/vector.md](references/vector.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md` |
| `cube` | [references/cube.md](references/cube.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md` |
| `cube_vector` | [references/cube.md](references/cube.md) + [references/cube-vector.md](references/cube-vector.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md`; **conditional exception:** load [references/vector.md](references/vector.md) **only when** a selected Vector phase uses a mechanism **not covered** by `cube-vector.md`; record the uncovered mechanism and reason. Do not load the full `vector.md` playbook by default. |

Backend references supply installed preflight, synchronization, residency, output-capture, and
metric mechanics. The independent test recipe owns the candidate boundary, process protocol,
oracle, terminal markers, and measurement timeline.

## Backend selection matrix

Availability means the actual installed runtime, selected device profile, host integration, and
required metric capability pass preflight. Validated means the backend/profile procedure has
accepted evidence for the requested kind of result; availability alone is not validation.

| Request and actual capability | Selection and permitted outcome |
|---|---|
| **Explicit choice: simulator or NPU** | Select only the requested backend with no fallback. An unavailable requested backend produces exit 3/`NOT_RUN` and no substituted result or ticks. |
| No explicit choice; exactly one validated backend is available | Select the validated backend and retain the explicit execution identity. An available-but-unvalidated backend does not satisfy this row. |
| Both validated backends available; correctness scope | Default to simulator. An explicit NPU request still takes precedence. |
| Both validated backends available; performance scope | Default to NPU only when the NPU protocol is validated. Otherwise select simulator with an explicit **simulator-relative limitation**, never an NPU or hardware-performance claim. |
| NPU available but unvalidated | Permit only an explicitly consented validation-only run with exit 5/`VALIDATION_ONLY`. Validation-only evidence is not a supported PASS and does not establish backend support. |
| No explicit backend choice and no validated runtime available | Only when compilation is available and the brief already declares `compile_only_fallback: permitted`, use the explicit compile-only limited outcome; otherwise produce exit 3/`NOT_RUN`. This fallback is never permitted after candidate, test, or measurement failure. |

Explicit compile-only delivery requires real nonempty JIT compilation, the parent's route/source
audit, and an explicit destination. A zero-launch no-op is never run as a compile specialization.
If every requested compile-only variant is zero-launch, return existing `NOT_RUN`/exit 3 with the
ordinary textual reason `no_jit_specialization`; never create a dummy launch or compilation PASS.
When correctness is requested, zero-launch correctness remains executable correctness evidence:
AC-EMPTY must pass, while only its measurement is `not_applicable`; compile-only does not establish
that correctness result.

Print requested/effective backend, profile/architecture, host backend, tensor residency, device ID,
availability, validation status, and limitations to stdout. Simulator and NPU evidence and metrics
are never mixed, converted, aggregated, or compared. NPU `not_run` is never PASS. NPU acceptance is
version- and evidence-scoped: it holds only for an installed package version and device profile with
recorded accepted NPU evidence. No such evidence is recorded for the installed package version the
skill references carry provenance from, so NPU acceptance is `not_run` for that version on every
device profile and starts at `not_run` again on any other version or host until an actual NPU run
supplies accepted evidence. Controlled Python models are not simulator/NPU acceptance.

## Procedure

Perform the gates in order. Verification validity precedes backtracking.

### 1. Establish independent verification before candidate inspection

A fresh Verify-child writes one stable plain-Python `test_operator.py` before reading candidate
internals. The oracle-before-candidate rule derives deterministic inputs, fixed known-answer
controls, negative comparator controls, and the task-specific independent oracle from the original
request and brief. Embed the full `BRIEF_SHA256`, `REQUESTED_BACKEND`, every required variant/scope,
and the complete declared AC→variants/scopes and permitted-N/A mapping. Runtime uses the brief only
for the stale-byte check and never parses Markdown as serialized data.

Review every oracle case against the brief independently. Check exact math, every semantic output
and alias, shape/dtype/layout, input draw order, evaluation precision/order/casts, comparison and
tolerances, NaN/Inf/signed-zero policy, determinism, true boundaries, empty-domain identities,
mutable initialization, guards, zero-launch behavior, and every declared AC. A candidate value,
printed verdict, smoke result, or implementation helper never supplies expected output.

For a valid local candidate repair, brief and test remain byte-identical. A fresh Verify-child must
review and explicitly **adopt** the existing test before reading repaired candidate internals. This
review covers deterministic inputs, the independent oracle, comparator and negative controls, and
the embedded declared AC mapping against the current brief. If the child cannot adopt the test, it
returns without candidate reading; the next fresh Verify-child starts without the old test as an
input and independently authors a new suite. Review/adoption never permits an expected value to be
changed to match a candidate.

Any test, brief, or requested-scope change after candidate reading, any invalid Verify, and any
ownership/boundary breach requires a **new suite**, not an in-place continuation. Invalid
verification requires no implementation change and leaves candidate and brief bytes unchanged. A
brief contradiction returns through the parent to a fresh Design child without candidate edits. A
measurement-only retry under the brief's explicit retry policy, with candidate, test, and brief
byte-identical, does not create a new suite.

### 2. Prepare the parent-side source and route tool audit

Apply only the loaded route checklist to mechanisms selected by the brief. Verify-child prepares the
suite evidence, but the parent uses tools to read kernel and host source, compare actual launch and
loop structure with the brief, and prove coverage, legal residency, memory capacity, true extents,
mutation semantics, and numeric outputs. The parent does not finish the route/source audit before
all required variants pass. A numeric PASS does not erase route substitution, out-of-bounds access,
hidden mutation, or disagreement with the brief.

The candidate has exactly one keyword-only call boundary:

```python
from collections.abc import Mapping
from typing import Any


def launch(
    *,
    inputs: Mapping[str, Any],
    variant: str,
) -> Mapping[str, Any]:
    ...
```

`inputs` includes brief-named runtime values and Verify-supplied `new_output` targets. The return
contains exactly every declared semantic output, including auxiliary and in-place mutations. Every
returned `new_output` is the identical supplied object. Existing in-place/accumulated inputs retain
the supplied storage. Zero-launch outputs retain exact declared empty storage.

Every JIT launch is inside `launch`. The candidate contains no sibling candidate imports,
protocol-facing entrypoint, candidate-owned authoritative measurement, environment mutation,
backend/profile selection, or `asctile.set_platform`. All final implementation values are source
constants, literal tables, or runtime derivations in `operator.py`.

After every required variant passes, the parent performs and finishes the route/source tool audit.
The parent records `audited_operator_sha256` and `audited_test_sha256` from the bytes its tools
actually read; these must equal `tested_operator_sha256` and `tested_test_sha256` respectively. Any
source or test hash mismatch invalidates the suite instead of selecting whichever bytes happen to
be present. Verify-child returns the suite and never converts its own PASS markers into publication.

### 3. Execute the canonical protocol per variant

Follow [references/harness.md](references/harness.md) and only the selected backend reference:

1. Invoke each required variant in a separate process with the exact isolated CLI, external cache,
   arbitrary CWD, and environment scrub. The external caller (Verify-child directly or its
   explicitly activated machine producer) sets and enforces a per-variant timeout. Preserve raw
   exit or signal/timeout status, raw stdout, and raw stderr.
   Targeted diagnostics never substitute for the full suite.
2. Run known-answer and negative comparator controls before candidate import. Compute candidate
   SHA256 before import and after candidate activity. Hash `test_operator.py` before every process
   and include `tested_test_sha256` in every controlled terminal marker. The first supported PASS
   marker fixes `tested_operator_sha256` and `tested_test_sha256`; every later supported PASS
   marker/run and the parent's route/source audit must match both tested hashes. Any test edit after
   candidate reading or any variant result requires a new suite. No mixed-suite publication is
   permitted.
3. Generate independent input/reference data, allocate every declared `new_output` with
   64-byte-per-side dtype-derived guards, snapshot mutable storage, and restore every mutable tensor
   before every launch outside any measured interval. The harness owns the controls applied here:
   per-launch `new_output` poison, storage-grouped restore, the launch guard and recording adapter,
   the unknown-variant control, and the named `--launch-dependence-control` diagnostic.
4. Invoke only `launch(inputs=inputs, variant=variant)`, synchronize with the selected backend,
   capture every output and guard, and run complete checks before restoration. Candidate output and
   candidate-reported metrics never supply a verdict.
5. Collect measurement only when explicitly requested and only after correctness passes. Check
   warmup and every measured output before using any sample. Multi-launch metrics never silently
   select the first kernel.
6. For every required `(AC, variant)`, print exactly one
   `AC_RESULT id=<AC-*> variant=<token> state=<passed|failed|not_run|not_applicable>` on test-owned
   Python stdout before the terminal marker. `not_applicable` requires an exact prior brief permission for that pair;
   `failed` and `not_run` never satisfy required coverage. Do not add AC fields to terminal markers.
7. Require exit 0 plus an exact supported-scope `VERIFY_VARIANT_PASS` marker for every variant. The
   terminal marker is the last test-owned Python stdout line but need not be the last raw simulator
   stdout line; preserve later runtime trailers as non-authoritative diagnostics. A missing or
   mismatched marker in a normally completed test procedure is invalid Verify, while external
   abnormal termination follows bounded triage. An additional candidate-printed or unsupported
   marker cannot create PASS. Verify-child returns the complete suite to the parent without
   publishing.

### 4. Attribute execution and measurement independently

Use the first validly established failure and preserve raw output:

| Condition | Classification and route |
|---|---|
| Caught candidate import/compile/launch exception | Candidate failure with exit 1 when the verifier is valid. Catch candidate `BaseException` only at the candidate boundary. Correctness is unchecked without output or failed with demonstrated wrong output. Never relabel a caught candidate launch exception as measurement noise. |
| Launch completes but output, mapping, representation, mutation, or guard is wrong | Candidate failure with exit 1; no performance result. Preserve the failing repetition. |
| Test-owned test, driver, oracle, command, capture, or source-binding exception/procedure failure | `INVALID_VERIFY` with exit 2; no implementation backtrack and no publication. The invalid suite requires a new suite. |
| Required backend or environment capability is absent before authoritative execution | `NOT_RUN` with exit 3; no fallback and no publication. |
| External crash, signal, per-variant timeout, or backend limitation | Start with uncertain classification and perform bounded triage without candidate edits. If authoritative execution did not complete for the external cause, return existing `NOT_RUN`/exit 3 with summary `authoritative execution did not complete`; no candidate repair, fallback, or publication. Never fabricate a test-owned marker or rewrite raw process status. |
| Normally completed test procedure lacks a required marker or has an exit/marker mismatch | `INVALID_VERIFY`/exit 2. This generic missing-marker rule does not classify an external crash, signal, or timeout. |
| Verify-owned metric collector fails after independent correctness | Measurement failed; retain correctness PASS when independently established. A noncanonical collector procedure is invalid verification. |
| Required measurement capability is absent after correctness | Measurement unavailable; correctness remains independent. Apply the requested-scope rules rather than changing candidate code. |
| Valid samples fail the brief's noise/dispersion/reproducibility rule | Measurement inconclusive, not a candidate defect. Preserve correctness and every raw sample. |

Correctness never depends on measurement. No performance measurement occurs without an explicit
request. Simulator ticks are not hardware latency, and NPU task time is not automatically
whole-application wall time. Candidate `os._exit(0)` and candidate-printed markers never create
PASS; abnormal termination receives triage rather than an automatic candidate-repair route.

### 5. Apply terminal scope rules

| Requested/authorized scope | Supported completion | Unsuccessful measurement or limited evidence |
|---|---|---|
| `compile_only` | Every required nonempty compile-only specialization really compiles and exits 0 with `VERIFY_VARIANT_PASS scope=compile_only`; the parent completes the source audit and an explicit destination is required for delivery. No runtime correctness claim. | Caught candidate compile exception is exit 1. Unavailable required compilation is exit 3. Zero-launch is not a compile specialization; all-zero is `NOT_RUN`/exit 3 with `no_jit_specialization`. |
| `correctness` | Every required variant passes compile/execution/correctness and the parent's route/source audit at one tested hash. Measurement is not required. | Candidate failure, invalid Verify, and unavailable/external incomplete execution use existing exits 1, 2, and 3 respectively. |
| `performance` | Correctness PASS plus measured, comparable evidence for every required variant and exact metric scope, followed by exit-0 performance markers and the parent's audits. | Exit 4/`MEASUREMENT_UNSATISFIED` never publishes directly. Without prior `correctness_only_after_unsatisfied_measurement: permitted`, mandatory performance cannot downgrade to correctness. |
| `validation_only` | Explicit limited evidence uses exit 5/`VALIDATION_ONLY`; never a supported PASS. | Never authoritative performance, never ordinary publication, and never protocol acceptance. |

Only an otherwise successful suite reaches the parent's AC coverage audit. The parent mechanically
extracts declared AC tokens from the brief, reads its AC→required variants/scopes and permitted-N/A
mapping, and requires `brief_AC == embedded_declared == reported_AC`. Every required `(AC, variant)`
must have `passed` or exact prior brief permission for `not_applicable`; missing, extra, mismatched,
unauthorized, `failed`, or `not_run` coverage cannot publish. Such a mismatch in an otherwise
successful suite is invalid Verify with existing exit 2. Coverage never overwrites or repairs a
previously established failure. AC N/A is not measurement N/A, and zero-launch AC-EMPTY correctness
must be `passed`.

When the brief declares `correctness_only_after_unsatisfied_measurement: permitted` before execution,
publication after unsatisfied performance requires a separate fresh full correctness-scope suite
with exit 0 and exact `VERIFY_VARIANT_PASS scope=correctness` markers for every variant, followed by
the parent's AC and route/source audits at one tested hash. The field defaults to `forbidden`; exit
4 never publishes directly and never triggers candidate repair.

### 6. Backtrack through the parent without weakening the oracle

| Verify condition | Next owner and permitted change |
|---|---|
| Valid local candidate or route-substitution defect | Parent dispatches a fresh Implement child to change only temp `operator.py`; brief and test remain byte-identical. A fresh Verify-child then reviews/adopts the existing test's inputs, oracle, comparator/controls, and AC mapping before candidate reading. If adoption fails, that child returns before candidate reading and the next fresh Verify-child starts without the old test to author a new suite. |
| Structural or brief-contract defect | Parent dispatches a fresh Design child to reissue the complete brief and a fresh Implement child to synchronize temp `operator.py`; the changed brief requires a new suite, never rebinding the old one. |
| Test/scope change after candidate reading | End the old suite. A fresh Verify-child independently authors a new suite before candidate reading; no candidate repair is inferred from the change. |
| Invalid Verify | Candidate and brief bytes remain unchanged. The invalid suite cannot be patched, adopted, or resumed; the parent requires a new suite. The next fresh Verify-child starts without the old test as an input and independently authors a new test before reading candidate internals. |
| External crash/signal/timeout/backend limitation or other uncertain classification | Verify-child performs bounded triage or one validity recheck without speculative candidate edits. External authoritative noncompletion returns existing `NOT_RUN`/exit 3; it is not automatic candidate repair. |
| Ownership/boundary breach | End the suite, preserve raw evidence, and require a new suite. No local-repair or adoption shortcut legitimizes the breach. |
| Retryable measurement limitation | Verify-child repeats only the measurement operation under the brief's explicit retry policy with byte-identical candidate, test, and brief. This measurement-only retry does not create a new suite and preserves independently established correctness. |
| Session-local cap exhausted | Stop edits and return the reason plus raw output to the parent as an ordinary response. |

Session-local limits are at most two failed same-signature local hypotheses, two structural
reissues, and two uncertain reductions. No persistent counter, status, resume, recovery, or
handoff artifact is created.

## Parent-side AC audit and publication

This section is the single complete publication protocol; README contains only a summary and link.
Verify-child returns artifacts/results and never publishes. The controlling parent authors no brief,
candidate, test, or evidence artifact: it uses child-produced bytes and results, performs mechanical
AC and tool audits, and makes only the authorized atomic user-output write.

Before dispatching children, the parent records whether `<user-output>/operator.py` exists and, if
so, reads its SHA256 and `S_IMODE` mode as the unchanged-destination baseline without modifying it.
Publication then requires all of the following:

1. Every required variant exited 0 with an exact supported-scope PASS marker and one
   `tested_operator_sha256` plus one `tested_test_sha256`.
2. The parent's mechanical AC audit establishes `brief_AC == embedded_declared == reported_AC` and
   every required `(AC, variant)` is `passed` or exactly pre-permitted `not_applicable`. This audit
   runs only for an otherwise successful suite and never hides an earlier failure.
3. After all variants passed, the parent's tool-based route/source audit finished and recorded the
   hashes its tools read; `audited_operator_sha256` equals `tested_operator_sha256` and
   `audited_test_sha256` equals `tested_test_sha256`.
4. The destination is `<user-output>/operator.py`; any existing destination has separate explicit
   overwrite permission, and compile-only delivery has an explicit destination. Immediately before
   publication, an initially absent destination remains absent and an authorized existing
   destination retains its baseline bytes and mode. The parent's audit of child tool calls/results
   also establishes the absence of child writes anywhere in `<user-output>`. Any destination change
   or child write blocks publication.
5. Immediately before publication, the parent rechecks temp `operator.py` against
   `tested_operator_sha256` and `test_operator.py` against `tested_test_sha256`. Any mismatch
   invalidates the whole suite and requires a new suite; no mixed-suite publication is permitted.
6. The parent exclusively creates hidden sibling temp `.operator.py.<random>.tmp` on the destination
   filesystem, writes all tested source bytes, closes `.operator.py.<random>.tmp`, and compares the
   SHA256 of `.operator.py.<random>.tmp` with `tested_operator_sha256`.
7. Exclusive `mkstemp` normally yields 0600, which is not the final mode. Before `os.replace`, set
   the temp mode for a new destination exactly to `0o666 & ~umask`. For an authorized existing
   destination, set the temp mode exactly to `S_IMODE` of that unchanged destination, for example
   `stat.S_IMODE(os.stat(destination).st_mode)`. Apply the selected mode to the sibling temp before
   replacement.
8. Use one atomic `os.replace` to publish only `operator.py` to `<user-output>`; the source for
   `os.replace` is `.operator.py.<random>.tmp`. After replacement, hash the actual destination and
   require it to equal `tested_operator_sha256`, not merely the current temp source hash.

Every error before a successful `os.replace`, including copy/write/hash/mode-setting or a failed
replacement, removes the sibling temp when present and preserves the destination byte-identical.
Once `os.replace` has succeeded, any post-replace verification or reporting error instead reports
the actual destination SHA256 and the error; never roll back or promise preservation/restoration of
the old destination. Create no auxiliary publication, status, recovery, or receipt record. Under the
explicit audit extension only, the existing machine manifest records the destination hash as
specified in [profiles.md](references/profiles.md); this is not a new receipt.

Candidate failure, targeted question, `INVALID_VERIFY`, `NOT_RUN`, `VALIDATION_ONLY`, mandatory
`MEASUREMENT_UNSATISFIED`, missing overwrite permission, changed destination, detected child write,
and every unsupported scope never publish. `VALIDATION_ONLY` in that list is a validation-only
variant or suite outcome. The satisfied `--launch-dependence-control` diagnostic is different: its
marker is non-authoritative, is not a variant outcome, and does not change the variant outcome.
The ordinary parent response states the scoped outcome,
exact commands, raw process results, tested hash, backend/validation limitations, and any
publication error, including actual post-replace destination hash when applicable. No additional
user file is created by default.

## Explicit extensions

Only an explicit user choice of `audit` or `performance_comparison`, together with an explicitly
selected `<evidence-dir>` outside default user output, permits loading
[profiles.md](references/profiles.md). Ordinary requests never load `profiles.md` and create no
extension evidence. Extension output never changes the executable verdict, tested-hash binding,
or publication gate.

## Hard boundaries

- No candidate or brief edits, no pytest/conftest/checkout dependency, no package installation,
  and no CANN modification.
- Correctness uses the request/brief-derived independent oracle, never candidate or smoke
  self-report.
- Verification validity comes before any backtrack; invalid verification changes no candidate
  code.
- Explicit backend selection is never substituted; unavailable NPU and NPU `not_run` are never
  PASS, and unvalidated NPU evidence is validation-only.
- Final PASS requires every variant, complete declared AC coverage, and the parent's completed
  route/source tool audit at one `tested_operator_sha256` and one `tested_test_sha256`.
- Only a supported full-suite PASS plus the parent's AC and tool audits can start parent-side
  publication. Verify-child never publishes, and only `operator.py` is published by default.
