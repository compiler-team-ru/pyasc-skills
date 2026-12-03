# pyasc-skills

A standalone three-skill project for creating new AscTile operators through a generic
`Design → Implement → Verify` pipeline driven by operator semantics and installed
capabilities.

The user supplies the operator semantics, shapes, dtypes, mutation and correctness
requirements. The agent owns capability queries, structural dataflow, residency, tiling,
implementation and independent verification. No knowledge of Cube/Vector, MLIR, IR or
generated AscendC is required. There is no operator-name registry, template allowlist, or
special validation request that permits an otherwise ordinary new operator.

`Ascend950PR_9599` / C310 is the **currently validated device profile**, in the validated
simulator environment. It is not a product-scope, activation, or route boundary. Another
installed profile receives an explicit environment/capability limitation until validated;
it does not make a new-operator request `out_of_scope`. Device profile, compilation
architecture, execution backend, host backend and tensor residency are separate execution
facts.

## Skills and pipeline

| Skill | Stage | Responsibility |
|---|---|---|
| `asctile-design-operator` | Design | Turn a semantically complete request into a complete capability-driven brief, ask a targeted user question, or report installed-evidence infeasibility |
| `asctile-implement-operator` | Implement | Produce `operator.py + CONFIG.json`, with kernels/helpers and the single `launch` boundary, plus non-authoritative compile/smoke evidence |
| `asctile-verify-operator` | Verify | Generate the independent per-run driver/oracle, validate compile/execution/correctness and requested measurement, classify evidence, and own Deliver |

Deliver is Verify's accepted scoped result, not a fourth skill. There is no orchestrator.
Implement smoke is diagnostic only; it does not deliver a candidate or supply an
authoritative measurement.

### Capability-driven Design

Design starts with exact semantics, queries the installed pyasc operations and active-profile
capabilities, enumerates legal `vector | cube | cube_vector` structures, and synthesizes a
complete phase graph, residency, output mapping, tile-family constraints and independent
correctness contract. `cube_vector` covers any structure using both pipes, including
multi-kernel and Cube→Vector→Cube phase graphs.

A missing worked example is not infeasibility. Design emits `complete` for a legal new
operator, asks a plain-language question when user semantics are missing, and reserves
`infeasible` for a demonstrated installed API/platform contradiction. Uncertain mechanisms
receive an early compile-probe plan; Design itself neither compiles nor chooses final
tile/grid values.

The brief's machine-readable contract covers multi-output, in-place/accumulate, zero-launch
no-op, exact integer/bool, per-task precision, NaN/Inf, determinism and zero extents.
Performance terms are optional, task-specific and provenance-labelled; correctness never
depends on measurement.

## Quick start

1. Use a supported Linux AArch64 or x86_64 target from the selected wheel manifest and a
   matching CPython/glibc environment. A dedicated venv is recommended, not required.
2. Install the package without co-installing `pyasc` and `pyasc-dev`:

   ```bash
   python -m pip install --pre pyasc-dev
   ```

   The package dependencies are `pybind11==2.10.3`, `numpy<2`, and `typing_extensions`.
   Kernel execution also needs a C++17 compiler (for example `g++`) and matching Python
   development headers.
3. For the currently validated simulator profile, configure CANN and its simulator library:

   ```bash
   source <CANN_INSTALL>/set_env.sh
   export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/simulator/Ascend950PR_9599/lib:${LD_LIBRARY_PATH:-}"
   ```

4. Expose the three directories under `skills/` to your agent harness, using the harness's
   normal skills-loading mechanism. If no such mechanism is available, point the agent at
   the repository root and let it read those skills directly.
5. Ask for a new operator in plain language (for example, `out = a + b` with fp16 tensors).
   The agent creates `request.md`, `brief.md`, `operator.py`, `CONFIG.json`, and `STATE.json`
   through the pipeline. Verify publishes immutable run evidence and an authoritative RESULT;
   the top-level `RESULT.md` is only its optional convenience copy.

**Do not run Python from a task workdir without `-I`.** A candidate `operator.py` can otherwise
shadow Python's standard-library `operator` module. Use the canonical `python -I` invocation and
an arbitrary CWD outside task, submission, and run directories.

The pipeline uses the user's configured environment. It does not install packages or modify
CANN by itself. If a prerequisite is missing, it records `environment_failed` without a
substituted backend or a new candidate result. After explicit remediation, Verify re-runs
preflight and resumes the exact route recorded by canonical STATE.

## Candidate artifact and exact launch boundary

A submission is exactly **`operator.py + CONFIG.json`** plus its brief/content identity.
`operator.py` is one self-contained module with one or more `@asctile.jit` kernels/helpers,
no sibling candidate imports, and exactly this public keyword-only boundary:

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

`inputs` contains the brief-named runtime tensors/scalars plus driver-supplied output targets
under every declared `new_output` name. The Verify-generated driver allocates each such output
with **64 bytes per side** of guards, deriving guard elements from its actual dtype. The
candidate fills and returns the identical supplied tensor; candidate-owned replacement or
new-output allocation is a contract defect. Existing in-place/accumulated inputs are restored,
not replaced, and zero-launch outputs retain exact declared empty storage. Guard configuration
and evidence remain Verify-owned and never enter candidate CONFIG/bookkeeping. `config` is the
full effective mapping for the selected variant. The return mapping contains **all** semantic
outputs, including auxiliary, mutated and in-place outputs. Every JIT launch is inside `launch`;
multi-kernel, multi-launch, multi-output, mutation and zero-launch implementations use the same
boundary.

The candidate has no protocol-facing `main`, standard script guard, candidate CLI, input
generator, oracle, measurement loop, RESULT/STATE access, or task/run/report/cache
bookkeeping. Candidate-printed PASS, ticks, profiler files and timing labels are never
authoritative.

`CONFIG.json` uses the `values.shared` and `values.variants` envelope. The driver deep-copies
`shared`, then applies the selected variant's top-level replacements without recursive merge
or list concatenation. Every brief variant has an override object, possibly empty. Patch 2
has no `tuning_surface` field.

## Verify-owned driver and exact CLI

Verify owns the [canonical driver/oracle recipe](skills/asctile-verify-operator/references/harness.md).
For each process invocation, a fresh immutable `verify_driver.py` and `verify_oracle.py` are
generated from that recipe into the invocation's run directory. Implement uses the same
recipe only for non-authoritative smoke under `runs/smoke/`; it does not own a canonical
harness or reuse a smoke driver for authoritative Verify.

The canonical driver CLI is exactly:

```bash
python -I <run_dir>/verify_driver.py \
  --brief /absolute/path/brief.md \
  --submission-root /absolute/path/to/submission \
  --output /absolute/path/to/run_dir \
  --mode smoke|verify \
  --backend simulator|npu \
  --variant <brief-variant-name>
```

Each submission/variant runs in a separate process. The driver imports the candidate under a
unique submission-derived module name, invokes only `launch`, independently generates inputs
and reference outputs, captures every output and guard, reads simulator ticks or NPU profiler
records itself, and writes hash-bound run evidence only. Verify authors RESULT separately.
The deterministic environment scrub, intentional dry-run exception, arbitrary-CWD rule and
cache/process requirements are part of the canonical recipe; no explicit backend is silently
replaced.

## STATE, RESULT, and immutable artifacts

```text
<task-workdir>/
  request.md
  brief.md
  operator.py
  CONFIG.json
  STATE.json
  RESULT.md                         # optional Verify-authored convenience copy
  runs/
    reports/<report_id>/report.json # immutable report body
    publications/<tx_id>/           # immutable full staged successor
    archive/<tx_id>-incumbent/      # full pre-publication byte copies
    smoke/<run_id>/                 # non-authoritative Implement smoke evidence
    <run_id>/RESULT.md              # immutable authoritative Verify result
```

The [canonical STATE contract](skills/asctile-verify-operator/references/state.md) is the only
normative lifecycle and publication procedure. `STATE.json` is the sole routing authority;
RESULT, brief prose, report filenames and directory enumeration have no independent routing
vote. `STATE.current_result` points to an immutable authoritative run RESULT and binds its
SHA256, scope, correctness and measurement values. Its scope token is exactly
`compile_only`, `correctness`, `performance`, or `validation_only`, with the outcome rules
defined only in that canonical reference.

Top-level `RESULT.md`, when present, is Verify's byte-identical convenience copy of
`current_result.path`. It has no routing authority. Implement never writes an authoritative
or draft RESULT. Verify never edits `operator.py`, `CONFIG.json`, or `brief.md`.

Submission identity is derived from the brief/code/config content hashes; the absolute
`submission.root` locates execution but is not an identity input. A new task starts at revision
0 with `submission:null` until its first candidate. Every successor, including the first, uses
staged pending publication; final revision is pending+1=previous+2. The first Design successor
may contain only brief/final STATE, and its archive manifest explicitly records an absent
incumbent. Otherwise every applicable successor artifact is staged, the old incumbent is
archived before destructive writes, and final STATE is committed last. Reconciling a known
pending transaction completes only missing/mismatched copies and never repeats an accepted
measurement. Unknown or corrupt authoritative content fails closed to the typed repair owner;
normal no-brief/pre-candidate nullability is not corruption, and unknown unreferenced orphans
remain inert.

## Backend selection and comparability

Human-facing documentation calls the backends **simulator** and **NPU**.
`asctile.Backend.Model` and `asctile.Backend.NPU` are installed API enum names, not separate
human-facing backend names. Availability and validation are distinct. The current evaluation
host has **NPU acceptance `not_run`**: no NPU kernel, output, profiler result, PASS or hardware
performance is claimed.

Verify applies this selection matrix before an authoritative run:

| Request and actual capability | Selection and permitted outcome |
|---|---|
| Explicit simulator or NPU | Select only that backend. If unavailable, publish `environment_failed` without fallback and preserve exact resume state. |
| No explicit choice; exactly one validated backend available | Select that backend and retain its explicit execution identity. An available-but-unvalidated backend does not satisfy this row. |
| Both validated; correctness scope | Default to simulator unless NPU was explicitly requested. |
| Both available; performance scope | Default to NPU only when its procedure is validated. Otherwise use simulator with an explicit simulator-relative limitation, never an NPU/hardware-performance claim. |
| NPU available but unvalidated | Only an explicitly marked `validation_only` run is possible. A limited `scope=validation_only` outcome additionally requires separate user consent; neither is a supported PASS or authoritative performance. |
| No validated runtime available | Only a pre-authorized compile-only limited outcome is possible when compilation works; otherwise `environment_failed`. |

Simulator ticks and NPU task-time records are never mixed, converted, compared, or aggregated.
A simulator tick interval is simulator-relative whole-launch evidence, not hardware latency.
NPU task time is the explicitly selected device metric, not automatically application wall
time. Cross-backend performance comparison is forbidden.

Comparability is content-derived. Brief/submission/execution identities, the environment
fingerprint and verification fingerprint must establish the same applicable task, metric
scope and execution/verification contract. Generated driver/oracle source hashes remain
run-integrity evidence and do not redefine comparability. No protocol identifier or revision
field supplies a comparison shortcut. Cross-generation performance comparison additionally
requires the full-equivalence rules in the evaluation workspace's `MIGRATION.md`.

## Targeted reference loading

References are loaded by need, not by browsing the whole repository:

- Design and Implement load the canonical STATE contract through the explicit cross-skill
  pointer `skills/asctile-verify-operator/references/state.md`.
- Implement loads
  `skills/asctile-verify-operator/references/harness.md` only when materializing smoke, plus
  its selected route reference set.
- Verify loads its canonical STATE and harness references, only the selected route checklist,
  and only the selected backend reference.
- A selected route reference may name a conditional additional mechanism reference. In
  particular, mixed-route Implement guidance may require `vector.md` for a Vector mechanism
  not covered by `cube-vector.md`; that targeted read is allowed and is not browse-all.

These pointers share contracts without transferring artifact ownership.

## Historical V9 evidence and current fixtures

V9 is frozen historical evidence at
`/home/artyomka/repos/work/test_skills/mvp/mvp-publication-v9`, indexed by its preserved
`acceptance-results.md`. Its three published templates were delivered on the recorded
`Ascend950PR_9599` simulator environment, and a second model reproduced those narrow template
runs. It also contains arbitrary-CWD, selector, wrong-output, environment and materialized
state fixtures. Those results do **not** prove generic operator acceptance, current STATE
publication, real crash atomicity, generalized semantics, or NPU support. V9 bytes, historical
protocol strings, logs and hashes are not rewritten; old workdirs are not silently migrated.

Patch-2 evaluation evidence is rooted at
`/home/artyomka/repos/work/test_skills/mvp/generic-pipeline-patch2`. Its `evidence-index.md`
links the preserved Task-1…Task-7 records and their evidence levels. Task-8 navigation and the
current clean-room/crash/backend results are in
[`acceptance-results.md`](/home/artyomka/repos/work/test_skills/mvp/generic-pipeline-patch2/acceptance-results.md),
including its clarification-boundary addenda and links to the final review records. In particular:

- `artifact-cases.md` / `artifact-green-results.md` record generic artifact and simulator
  correctness fixtures, not requested performance or NPU acceptance.
- `verify-cases.md` and `backend-cases.md` retain their explicit controller status; pending or
  not-run rows are not PASS.
- `route-boundary-cases.md` binds installed queries, directed real nested-Cube compile/runtime
  checks and the controlled simulator observation to their exact scope.
- `MIGRATION.md` defines archival and explicit revalidation for historical workdirs.

### Limitations that must remain distinct

- **Simulator tile=1 correctness observation:** for the recorded fp16 grid-stride UB-add
  source on `Ascend950PR_9599` simulator, `tile=1` with `grid>1` left output sentinels
  unwritten. The grid=1 workaround and tile=2 multi-block controls were exact. Fresh Task-6
  reduction reproduced the observation but found a different unwritten count for N=3/grid=3.
  This is a controlled correctness observation bound to its source/profile/backend, not a
  global law, an NPU fact, or automatic proof of a candidate defect.
- **Measurement noise:** the separate historical three-element grid=1 workaround produced
  correct, bit-identical outputs but its two-process tick medians failed that historical
  task's reproducibility rule. That is a measurement-only limitation, not the unwritten-output
  correctness observation above. In the current contract, valid noise preserves an
  independently established `correctness=pass` and follows the scoped retry/exhaustion rules.
- **NPU:** current-host acceptance is `not_run`, never PASS. Simulator evidence cannot fill an
  NPU result.
- **Generality and residual acceptance:** narrow V9 templates and directed Patch-2 fixtures are
  evidence only for their recorded cases. Task 8 has completed the recorded diverse clean-room,
  real crash and backend acceptance; `acceptance-results.md` distinguishes fresh, controlled and
  not-run evidence. NPU execution remains `not_run`, and performance-scope behavior still lacks
  fresh-agent coverage; neither limitation is converted into PASS.

## Future Tune boundary

Patch 2 contains only Design, Implement and Verify. A separate future Tune implementation is
limited to `skills/asctile-tune-operator/SKILL.md` and
`skills/asctile-tune-operator/references/strategy.md`; no additional Tune route references
are introduced here. Its lifecycle is an explicit **`delivered→tuning→delivered`** episode,
not a stage inserted before ordinary Patch-2 delivery. Verify remains the measurement and
comparison-verdict authority; Tune supplies hypotheses and never self-measures or promotes
without Verify. Patch 2 comparison itself is informational and cannot promote a candidate.
