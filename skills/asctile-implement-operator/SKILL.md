---
name: asctile-implement-operator
description: Use when a complete AscTile design brief exists and an operator.py + CONFIG.json candidate must be produced — choosing exact tiling/grid/options, implementing kernels/helpers and the single launch boundary, and iterating on early compile/smoke defects before Verify judges it. Middle stage of the Design → Implement → Verify pipeline. Not for incomplete briefs, final correctness/performance verdicts, or structural redesign.
compatibility: Requires the installed pyasc package (`from asc.experimental import asctile`) and the CANN/runtime capabilities selected by the brief. Host backend and tensor residency follow the brief rather than a universal Torch or device-tensor requirement. Plain Python only — no pytest, no conftest.py, no pyasc checkout.
---

# AscTile: Implement Operator

## Overview

Implement consumes one **complete, feasible design brief** and owns the candidate
`operator.py + CONFIG.json`. The module contains the selected kernels/helpers and one
operator-facing `launch` boundary. It contains no protocol-facing `main`, driver, oracle,
input generator, measurement loop, or reporting protocol. Those executable details belong
to the per-run driver generated from Verify's canonical recipe.

Implement hands Verify a compile/smoke-tested candidate, not a final correctness or
performance verdict. Verify owns acceptance and Deliver; Design owns structural choices.

## Entry Preconditions

Proceed only when the original task and a complete brief are available, including:

- exact semantics, every scalar/tensor's shape/dtype/layout/broadcast rule, all semantic
  outputs, mutation/aliasing, variants, and GM boundary and empty/no-op rules;
- route, phase graph, per-tensor dataflow/residency, launch grouping, parallelism/grid
  source, tile-family constraints, and which values are `ConstExpr` or runtime scalars;
- boundary/tail strategy family, explicit feasibility basis, independent reference and
  per-output comparison/tolerances, requested execution, and measurement terms;
- stable Implement-owned numerical items and any required early compile probes. Final
  values and probe outcomes may be open; structural fields may not be hollow.

A missing, contradictory, or infeasible structural field goes back to
`asctile-design-operator`; do not guess or emit a partial candidate. Publish an immutable
`contract_defect` report under `runs/reports/<report_id>/report.json` with the failed
field/reason and current brief/submission hashes, then produce STATE `needs_design/design`
through the canonical transaction. The user's configured installed-package environment
must be available for the required capability checks.

## STATE entry and ownership

Before any candidate work, resume, defect repair, or handoff, load
[the canonical STATE contract](../asctile-verify-operator/references/state.md). Reconcile
its pending transaction and act only when its derived owner is Implement or its typed
repair owner is Implement. `STATE.json` alone routes; Implement does not interpret a
terminal RESULT, defect file, quarantine file, or report scan independently and does not
keep a local reopen/environment precedence copy.

Implement owns `operator.py`, `CONFIG.json`, non-authoritative smoke evidence under
`runs/smoke/`, and its immutable report bodies under `runs/reports/`. It never writes an
authoritative or draft RESULT. All candidate, report, counter, and STATE changes use the
canonical staged publication. `operator.py` itself has no RESULT.md or STATE.json reads or
writes and no candidate-ready side effects.

## Route → References

For implementation choices, load only the brief's route row. When running smoke, also load
[Verify's canonical driver recipe](../asctile-verify-operator/references/harness.md); it is
a shared execution recipe, not an Implement-owned harness or another kernel reference.
Read route files directly, one level below this skill, and do not browse another route.

| Route | Load for kernel/host implementation | Do not load |
|---|---|---|
| `vector` | [references/vector.md](references/vector.md) | `cube.md`, `cube-vector.md` |
| `cube` | [references/cube.md](references/cube.md) | `vector.md`, `cube-vector.md` |
| `cube_vector` | Initial/default: [references/cube.md](references/cube.md) + [references/cube-vector.md](references/cube-vector.md) | `vector.md` by default; **conditional exception:** load [references/vector.md](references/vector.md) **only when** the brief's Vector phase uses a mechanism **not covered** by `cube-vector.md`; record the uncovered mechanism and reason. Do not browse other references. |

An unknown route is an incomplete-brief defect, not permission to load every reference.
The route describes actual pipes and may span multiple kernels/phases; it is not an
operator-name or template registry.

## Canonical candidate contract

### `operator.py`

The candidate is one self-contained module with no sibling candidate imports. It may
contain one or more `@asctile.jit` kernels and local helpers. Every JIT launch occurs only
inside `launch`; **No direct JIT launch** is permitted in module initialization, another
helper, a test block, or a driver callback. The exact public boundary is:

```python
from collections.abc import Mapping
from typing import Any


def launch(
    *,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    variant: str,
) -> Mapping[str, Any]:
    ...
```

- `inputs` contains runtime tensors/scalars plus driver-supplied `new_output` targets under the
  names declared by the brief. The Verify-generated driver owns their guarded allocation.
- `config` is the **full effective** configuration for `variant`, computed by the driver;
  it is not a partial override and `launch` does not repeat the file merge.
- The returned mapping contains **all semantic outputs** under their brief output names.
  `launch` fills and returns each supplied `new_output` tensor under the same name and must not
  allocate a replacement. Mutated, accumulated, and in-place tensors are the existing supplied
  tensors, restored rather than replaced by the driver; returning only a new tensor while hiding
  a mutation is invalid.
- Multi-kernel, multi-launch, multi-output, in-place/accumulate, and zero-launch no-op
  implementations use this same signature. A zero-launch branch returns the mathematically
  required outputs before deriving a positive grid or accessing tensor storage. An empty
  no-op is not forced through a dummy kernel.
- `launch` validates the variant/configuration and performs tiling/grid selection, launch
  ordering, and every kernel call required by the phase graph. It never performs allocation for
  a declared `new_output`: the driver supplies that output and its guards, and candidate-owned
  replacement storage is a contract defect. A zero-launch output is still the exact declared
  empty supplied storage. Host-only helpers may prepare values but may not launch around this
  boundary.

There is no mandatory `main`, standard script guard, candidate CLI, task/brief/report
constant, embedded absolute path, or task/run bookkeeping in this module. In particular,
bookkeeping is excluded from operator code and cannot affect `code_sha256`. Driver source,
oracle source, run IDs, timestamps, PIDs, roots, cache paths, logs, and STATE/RESULT text
are likewise bookkeeping, not operator semantics. Candidate code must not call
`asctile.set_platform`, mutate environment variables (including `os.environ`), or select a
backend/profile; the driver owns and rechecks those execution facts.

### `CONFIG.json`

`CONFIG.json` records Implement-owned values in the exact `values.shared` and
`values.variants` envelope defined by the canonical driver recipe. Put genuinely common
values in `shared` and per-variant replacements in `variants`; every brief variant has an
entry, including variants that legitimately share a compiled specialization. The driver,
not the candidate, deep-copies `shared` and applies the variant's top-level replacements to
obtain the full effective mapping passed to `launch`.

The file contains numerical/mechanism choices and their necessary structure only: tiles,
loop/unroll values, grid derivation parameters, JIT options, cache policies, boundary
choices, and per-variant values. It contains no `tuning_surface` in Patch 2 and no task
status, brief prose, report/counter, run, protocol, driver, guard/sentinel, or RESULT/STATE
  bookkeeping. Guard configuration and evidence are Verify-owned, not Implement configuration.

`code_sha256` hashes the exact `operator.py` bytes and `config_sha256` independently hashes
the exact `CONFIG.json` bytes. Submission identity follows the canonical STATE formula and
includes the brief hash; changing code changes code/submission identity, changing values
changes only config/submission identity, and changing external bookkeeping changes none of
`code_sha256`, `config_sha256`, or `submission.id`.

## Procedure

Work in this order.

1. **Choose and record the exact configuration.** Stay inside the brief's structure and
   tile constraints. Derive per-variant tile values, loop/unroll counts, launch bounds/grid
   and options from actual shapes, dtypes, queried active-profile resources, and the
   selected boundary strategy. Keep runtime extents runtime and branch empty/no-op cases
   before positive launch calculations. Record every selected value in `CONFIG.json` and
   the effective configuration in smoke evidence. Never bake a queried core count into
   kernel indexing: use `asctile.block_num()` / `asctile.block_idx()` and prove logical
   coverage without overlap, gaps, empty out-of-range tiles, or accesses outside true
   extents.
2. **Write `operator.py`.** Implement the brief's phase graph with local kernels/helpers
   and the exact launch boundary above. Fill each driver-supplied `new_output` target and mutate
   existing in-place/accumulated inputs exactly as declared; never substitute candidate-owned
   output storage. Return every semantic output under its declared name and preserve
   multi-kernel ordering and in-place initial value semantics. Keep all JIT launches inside
   `launch`; do not add a protocol entrypoint, sibling candidate module, authoritative
   measurement, or reporting code.
3. **Compile early, then smoke.** Execute required early compile probes, then generate a
   fresh driver and independent oracle from Verify's one canonical recipe into each
   immutable `runs/smoke/<run_id>/`. Use the exact driver CLI and deterministic environment
   gate, with a separate process for each submission/variant and the cache/process model
   required by the brief and backend recipe. Smoke and Verify use the same recipe but never
   the same mutable run directory or driver instance. Smoke writes run evidence only; it
   creates no authoritative verdict or RESULT. Fix local errors by changing one hypothesis
   at a time and rerunning the smallest failing case.
4. **Hand off or backtrack.** Preserve exact commands, outer/effective environment records,
   cache state, full per-variant effective configurations, memory/smoke output,
   driver/oracle hashes, code/config/submission hashes, and unresolved defects. Do not tune
   against ticks or declare success from smoke output. Use the producer transitions below;
   **Verify authors RESULT separately** after independent authoritative verification.

## Environment handling

Use the user's actual configured environment. Do not require a fresh or isolated
environment, install packages, or modify CANN. Execution backend, device profile,
compilation architecture, host backend, and tensor residency are separate facts. Use the
installed-qualified imports and deterministic environment gate in Verify's canonical
recipe; `torch_npu` is probed only when the selected installed host/NPU integration needs
it and is not universally required.

On a failed required capability, record the exact missing dependency or wrong configuration
and produce STATE `environment_failed/verify` with the exact `resume_state` required by the
canonical contract. Emit no new result/ticks and wait for explicit remediation; Implement
does not perform Verify's preflight retry or restore the overlay itself. Re-evaluate
environment identity and baseline comparability after drift.

## Backtracking, defect report and no-progress stop

- **Local defect:** wrong tile/grid/offset/option, compile error, UB overflow, boundary
  predication, output mapping, mutation initialization, or guard violation that can be
  fixed without changing the brief. Implement may fix it and rerun the affected case.
- **Structural evidence:** no legal configuration can satisfy the brief's route, phase
  graph, residency, fusion, output, mutation, or boundary structure. Stop editing and
  return evidence to Verify for classification; only after Verify classifies structural
  does Design reissue the complete brief. Implement then synchronizes `operator.py` and
  `CONFIG.json` to that reissued brief. Verify never makes those edits.
- **Invalid verification:** a wrong Verify-owned driver, oracle, environment, or procedure
  produces no implementation change. Wait for a valid Verify result.

Every immutable defect/evidence report contains `id`, its active `kind`, task/variant,
brief revision/hash, code/config or submission hashes, exact command/environment/cache,
minimal reproducer, first failing error and preserved log, actual configuration, changes
already tried with outcomes, stable `failure_signature` for a local/no-progress defect,
and the proposed next owner. Read and update authoritative counters only in STATE.
`uncertain` goes to Verify for triage, not directly to speculative redesign.

A local defect is resolved only by a resolution receipt in the successor transaction;
the immutable defect body remains unchanged. The candidate handoff uses current hashes,
and an unrelated coexisting report is not silently resolved.

**No-progress handoff:** when the canonical STATE counter rule requires a stop, stop
changing the candidate and publish `ready_for_verify/verify` with
`kind=no_progress_stop,next_owner=verify`. This is not a `candidate_ready` assertion and
Implement does not publish the terminal stop itself. Also stop before any change that
would alter the frozen contract or brief. Do not convert thrashing into silent retuning.

## Output

The ordinary output is `operator.py + CONFIG.json`, immutable non-authoritative smoke
evidence, and one of these producer transitions through the canonical STATE transaction:

| Implement condition | STATE status / next | Active report |
|---|---|---|
| Candidate is ready for independent verification | `ready_for_verify` / `verify` | `candidate_ready` / `verify` |
| Structural evidence needs classification | `ready_for_verify` / `verify` | `structural_evidence` / `verify` |
| Local no-progress policy is exhausted | `ready_for_verify` / `verify` | `no_progress_stop` / `verify` |
| Brief itself is absent or invalid before structural work | `needs_design` / `design` | `contract_defect` / `design` |

Include task/brief identity, separate code/config/submission hashes, commands, actual
configuration and evidence paths in the handoff. Final correctness, outcome
classification, reproducibility, ticks, authoritative RESULT, and Deliver belong to
Verify. Implement never edits a Verify report and never creates a draft top-level RESULT.
