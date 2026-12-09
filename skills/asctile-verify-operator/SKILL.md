---
name: asctile-verify-operator
description: Use when a complete temporary AscTile brief and source-only operator.py candidate require independent executable verification, route/source audit, scoped correctness or measurement classification, and publication only after a supported full-suite PASS. Final stage of the Design → Implement → Verify pipeline. Never patch candidate kernels or treat invalid verification as an implementation defect.
compatibility: Requires the installed pyasc package (`from asc.experimental import asctile`) and the CANN/runtime capabilities selected by the brief. Host backend, tensor residency, device profile, and execution backend are independent brief/execution choices. Plain Python only — no pytest, no conftest.py, no pyasc checkout.
---

# AscTile: Verify Operator

## Overview

Verify consumes the original request without Implement reasoning, the complete temporary
`<session-temp>/pyasc/<run-id>/brief.md`, the working
`<session-temp>/pyasc/<run-id>/operator.py`, and the selected execution contract. A fresh Verify
context derives acceptance from the request and brief rather than candidate explanations, smoke
claims, candidate output, or implementation intermediates.

Verify alone writes `<session-temp>/pyasc/<run-id>/test_operator.py`. Implement never writes or
edits `test_operator.py`. Verify never edits `brief.md` or `operator.py`; candidate repair belongs
to Implement and structural repair belongs to Design.

The session-temp workspace contains exactly three files: `brief.md`, `operator.py`, and
`test_operator.py`. Cache, smoke, profiler, capture, and evaluation output use sibling temp
locations. `<user-output>` is an explicitly selected user destination or the current user-session
CWD. Session temp is never inside `<user-output>`; `<user-output>` is never inside session temp. Use
harness session temp or a disjoint directory under `/tmp`; do not use `<CWD>/.tmp` when the CWD is
`<user-output>`.

Only `operator.py` is added to `<user-output>` after a supported full-suite PASS. Every other
outcome leaves existing user files unchanged and unrelated files are never removed. A separate
explicit user request and destination are required before `brief.md`, `test_operator.py`, or any
written evaluation material leaves session temp.

## Entry preconditions

Require all of the following before judging the candidate:

- original semantics and a complete feasible brief with tensors, variants, output mapping,
  mutation/aliasing, boundaries, deterministic inputs, independent reference, comparison rules,
  requested execution, scope, and any explicit measurement contract;
- one self-contained source-only `operator.py` with the exact keyword-only boundary, no sibling
  candidate imports, and no runtime dependencies beyond the selected installed environment;
- the user's installed-package/CANN/backend environment and capabilities required by the selected
  execution;
- no missing user-only semantic decision. Missing semantics return a targeted question to Design
  without candidate execution or publication.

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
| No validated runtime available | Use only a pre-authorized compile-only limited outcome when compilation is available; otherwise produce exit 3/`NOT_RUN`. |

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

Verify alone writes one stable plain-Python `test_operator.py` before reading candidate internals.
The oracle-before-candidate rule derives deterministic inputs, fixed known-answer controls,
negative comparator controls, and the task-specific independent oracle from the original request
and brief. Embed the full `BRIEF_SHA256` and `REQUESTED_BACKEND`; runtime uses the brief only for
the stale-byte check and never parses Markdown as serialized data.

Review every oracle case against the brief independently. Check exact math, every semantic output
and alias, shape/dtype/layout, input draw order, evaluation precision/order/casts, comparison and
tolerances, NaN/Inf/signed-zero policy, determinism, true boundaries, empty-domain identities,
mutable initialization, guards, and zero-launch behavior. A candidate value, printed verdict, smoke
result, or implementation helper never supplies expected output.

Invalid verification requires no implementation change and leaves candidate bytes unchanged and
brief bytes unchanged. Correct only the Verify-owned test, command, environment, or measurement
procedure before a fresh run. A brief contradiction returns to Design without candidate edits.

### 2. Prepare the generic source and route audit

Apply only the loaded route checklist to mechanisms selected by the brief. Prepare to read kernel
and host source, compare actual launch and loop structure with the brief, and prove coverage, legal
residency, memory capacity, true extents, mutation semantics, and numeric outputs. Do not finish the
route/source audit before all required variants pass. A numeric PASS does not erase route
substitution, out-of-bounds access, hidden mutation, or disagreement with the brief.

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

After every required variant passes, perform and finish the route/source audit. Record
`audited_operator_sha256` and `audited_test_sha256` from the bytes the audit actually reads; these
must equal `tested_operator_sha256` and `tested_test_sha256` respectively. Any source or test hash
mismatch invalidates the suite instead of selecting whichever bytes happen to be present.

### 3. Execute the canonical protocol per variant

Follow [references/harness.md](references/harness.md) and only the selected backend reference:

1. Invoke each required variant in a separate process with the exact isolated CLI, external cache,
   arbitrary CWD, and environment scrub. Preserve raw exit, raw stdout, and raw stderr. Targeted
   diagnostics never substitute for the full suite.
2. Run known-answer and negative comparator controls before candidate import. Compute candidate
   SHA256 before import and after candidate activity. Hash `test_operator.py` before every process
   and include `tested_test_sha256` in every controlled terminal marker. The first supported PASS
   marker fixes `tested_operator_sha256` and `tested_test_sha256`; every later supported PASS
   marker/run and the route/source audit must match both tested hashes. Any test edit after any
   variant result invalidates the whole suite and requires a fresh full suite. No mixed-suite
   publication is permitted.
3. Generate independent input/reference data, allocate every declared `new_output` with
   64-byte-per-side dtype-derived guards, snapshot mutable storage, and restore every mutable tensor
   before every launch outside any measured interval.
4. Invoke only `launch(inputs=inputs, variant=variant)`, synchronize with the selected backend,
   capture every output and guard, and run complete checks before restoration. Candidate output and
   candidate-reported metrics never supply a verdict.
5. Collect measurement only when explicitly requested and only after correctness passes. Check
   warmup and every measured output before using any sample. Multi-launch metrics never silently
   select the first kernel.
6. Require exit 0 plus an exact supported-scope `VERIFY_VARIANT_PASS` marker for every variant.
   Only after all variants pass, run and finish the route/source audit; record the source and test
   hashes read by the audit and require the same `tested_operator_sha256` and
   `tested_test_sha256`. A missing, mismatched, additional candidate-printed, or unsupported marker
   cannot create PASS.

### 4. Attribute execution and measurement independently

Use the first validly established failure and preserve raw output:

| Condition | Classification and route |
|---|---|
| Candidate import/compile/launch failure | Candidate failure with exit 1 when the verifier is valid. Correctness is unchecked without output or failed with demonstrated wrong output. Never relabel candidate launch failure as measurement noise. |
| Launch completes but output, mapping, representation, mutation, or guard is wrong | Candidate failure with exit 1; no performance result. Preserve the failing repetition. |
| Verify-owned test, oracle, command, capture, or source-binding procedure fails | `INVALID_VERIFY` with exit 2; no implementation backtrack and no publication. |
| Required backend or environment capability is absent before authoritative execution | `NOT_RUN` with exit 3; no fallback and no publication. |
| Verify-owned metric collector fails after independent correctness | Measurement failed; retain correctness PASS when independently established. A noncanonical collector procedure is invalid verification. |
| Required measurement capability is absent after correctness | Measurement unavailable; correctness remains independent. Apply the requested-scope rules rather than changing candidate code. |
| Valid samples fail the brief's noise/dispersion/reproducibility rule | Measurement inconclusive, not a candidate defect. Preserve correctness and every raw sample. |

Correctness never depends on measurement. No performance measurement occurs without an explicit
request. Simulator ticks are not hardware latency, and NPU task time is not automatically
whole-application wall time.

### 5. Apply terminal scope rules

| Requested/authorized scope | Supported completion | Unsuccessful measurement or limited evidence |
|---|---|---|
| `compile_only` | Every required compile-only specialization exits 0 with `VERIFY_VARIANT_PASS scope=compile_only`; no runtime correctness claim. | Candidate compile failure is exit 1. Unavailable required compilation is exit 3. |
| `correctness` | Every required variant passes compile/execution/correctness and the route/source audit at one tested hash. Measurement is not required. | Candidate failure, invalid Verify, and unavailable environment use exits 1, 2, and 3 respectively. |
| `performance` | Correctness PASS plus measured, comparable evidence for every required variant and exact metric scope, followed by exit-0 performance markers. | Exit 4/`MEASUREMENT_UNSATISFIED` never publishes directly. Mandatory performance cannot silently downgrade to correctness. |
| `validation_only` | Explicit limited evidence uses exit 5/`VALIDATION_ONLY`; never a supported PASS. | Never authoritative performance, never ordinary publication, and never protocol acceptance. |

When the brief pre-allows correctness-only delivery after unsatisfied performance, publication
requires a separate fresh full correctness-scope suite with exit 0 and exact
`VERIFY_VARIANT_PASS scope=correctness` markers for every variant, followed by the route/source
audit at one tested hash. Exit 4 never publishes.

### 6. Backtrack in the ordinary session

| Verify condition | Next owner and permitted change |
|---|---|
| Local candidate or route-substitution defect | Implement changes only temp `operator.py`; fresh full Verify follows. |
| Structural or brief-contract defect | Design reissues the complete brief in full; Implement synchronizes temp `operator.py`; Verify rebinds the test. |
| Invalid Verify | Verify changes only the test, command, environment, or measurement procedure; candidate bytes unchanged and brief bytes unchanged. |
| Uncertain classification | Verify performs one bounded reduction or validity recheck without speculative candidate edits. |
| Retryable measurement limitation | Verify repeats only the measurement operation under the brief's explicit retry policy with unchanged candidate and brief. |
| Session-local cap exhausted | Stop edits and return the reason plus raw output as an ordinary response. |

Session-local limits are at most two failed same-signature local hypotheses, two structural
reissues, and two uncertain reductions. No persistent counter, status, resume, recovery, or
handoff artifact is created.

## Publication

Publication requires all of the following in one controlling Verify session:

1. Every required variant exited 0 with an exact supported-scope PASS marker and one
   `tested_operator_sha256` plus one `tested_test_sha256`.
2. After all variants passed, the route/source audit finished and recorded the hashes it read;
   `audited_operator_sha256` equals `tested_operator_sha256` and `audited_test_sha256` equals
   `tested_test_sha256`.
3. The destination is `<user-output>/operator.py`, and any existing destination has separate
   explicit overwrite permission.
4. Immediately before publication, recheck temp `operator.py` against
   `tested_operator_sha256` and `test_operator.py` against `tested_test_sha256`. Any mismatch
   invalidates the whole suite and requires fresh full Verify; no mixed-suite publication is
   permitted.
5. Exclusively create hidden sibling temp `.operator.py.<random>.tmp` on the destination
   filesystem, write all tested source bytes, close `.operator.py.<random>.tmp`, and compare the
   SHA256 of `.operator.py.<random>.tmp` with `tested_operator_sha256`.
6. Exclusive `mkstemp` normally yields 0600. Before `os.replace`, respect umask when setting an
   appropriate normal mode for a new file, or preserve the authorized existing destination mode.
7. Use atomic `os.replace` to publish only `operator.py` to `<user-output>`; the source for
   `os.replace` is `.operator.py.<random>.tmp`. Destination bytes must match
   `tested_operator_sha256`, not merely the current temp source.

On any copy/write/hash/rename or mode-setting error, remove the temp file and preserve the
destination byte-identical. Create no auxiliary publication, status, or recovery record. Candidate failure,
targeted question, `INVALID_VERIFY`, `NOT_RUN`, `VALIDATION_ONLY`, mandatory
`MEASUREMENT_UNSATISFIED`, missing overwrite permission, and every unsupported scope never publish.

The ordinary user response states the scoped outcome, exact commands, raw process results, tested
hash, backend/validation limitations, and any publication error. No additional user file is
created by default.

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
- Final PASS requires every variant and the completed route/source audit at one
  `tested_operator_sha256` and one `tested_test_sha256`.
- Only a supported full-suite PASS can start publication, and only `operator.py` is published by
  default.
