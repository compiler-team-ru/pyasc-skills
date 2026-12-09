# pyasc-skills

A standalone three-skill project for creating new AscTile operators through a generic
`Design → Implement → Verify` pipeline driven by operator semantics and installed capabilities.

The user supplies operator semantics, shapes, dtypes, mutation rules, correctness requirements,
and any requested execution scope. The agent owns capability queries, structural dataflow,
residency, tiling, implementation, and independent verification. No knowledge of Cube/Vector,
MLIR, IR, or generated AscendC is required. No operator-name registry, template allowlist, or
special validation request permits an otherwise ordinary new operator.

`Ascend950PR_9599` / C310 is the **currently validated device profile** in the validated simulator
environment, not a product-scope, activation, or route boundary. Another installed profile receives
an explicit environment/capability limitation until validated. Device profile, compilation
architecture, execution backend, host backend, and tensor residency are separate execution facts.

## Skills and temp-only pipeline

| Skill | Stage | Responsibility |
|---|---|---|
| `asctile-design-operator` | Design | A fresh Design child produces a complete human Markdown brief in session temp, asks a targeted question, or returns installed-evidence infeasibility |
| `asctile-implement-operator` | Implement | A fresh Implement child produces only a source-only working `operator.py` in session temp plus disposable non-authoritative diagnostics; it never creates, edits, reads, or runs the test |
| `asctile-verify-operator` | Verify | A fresh Verify child independently derives or reviews/adopts and runs `test_operator.py`, then returns the scoped suite without publishing |

The controlling parent dispatches Design, Implement, and Verify as **separate fresh child
sessions** and authors no brief, candidate, test, or evidence artifact. Children return their
artifacts and results to the parent. The parent performs the mechanical AC audit and tool-based
route/source and child-write audits, then alone publishes a supported candidate after PASS and all
audits. Verify-child never publishes. The single complete publication protocol is in
[Verify: Parent-side AC audit and publication](skills/asctile-verify-operator/SKILL.md#parent-side-ac-audit-and-publication).

Deliver is the parent's accepted scoped result, not a fourth skill. No orchestrator or Tune skill is
part of Patch 3. Implement diagnostics never deliver a candidate or supply an authoritative
measurement. See [Design](skills/asctile-design-operator/SKILL.md),
[Implement](skills/asctile-implement-operator/SKILL.md), and
[Verify](skills/asctile-verify-operator/SKILL.md).

### Session workspace and sole user deliverable

The ordinary session-temp workspace contains exactly three files:

```text
<session-temp>/pyasc/<run-id>/
  brief.md
  operator.py
  test_operator.py

<session-temp>/cache/<run-id>/
<session-temp>/smoke/<run-id>/
<session-temp>/profiler/<run-id>/
<session-temp>/capture/<run-id>/
<session-temp>/evaluation/<run-id>/

<user-output>/
  operator.py
```

`brief.md` is Design-owned, working `operator.py` is Implement-owned, and `test_operator.py` is
Verify-owned. Cache, smoke, profiler, capture, and evaluation output use sibling temp locations,
never additional files in the three-file workspace. Before dispatching Design, the parent generates
`run-id` as UUID4 hex with `uuid.uuid4().hex` and uses collision-checked exclusive creation of the
run directory. A collision requires a fresh UUID4 and another exclusive-create attempt; never reuse
an existing run directory. The parent creates no workspace file.

`<user-output>` is an explicitly selected user destination or the current user-session CWD. Session
temp is never inside `<user-output>`; `<user-output>` is never inside session temp. Use harness
session temp or a disjoint directory under `/tmp`; do not use `<CWD>/.tmp` when the CWD is
`<user-output>`.

Only the parent adds `operator.py` to `<user-output>` after a supported full-suite PASS, complete AC
coverage, and passing tool audits. Candidate failure,
a targeted question, `INVALID_VERIFY`, `NOT_RUN`, `VALIDATION_ONLY`, mandatory
`MEASUREMENT_UNSATISFIED`, missing overwrite permission, and every unsupported scope leave existing
user files unchanged. `VALIDATION_ONLY` in that list is a validation-only variant or suite outcome.
The satisfied named `--launch-dependence-control` diagnostic is different: its marker is
non-authoritative, is not a variant outcome, and does not change the variant outcome. Unrelated
user files are never removed or modified. No default auxiliary output, persistent counter, handoff
record, or recovery protocol is created.

The three workspace files are session-scoped. Temp cleanup may delete `brief.md`, `operator.py`, and
`test_operator.py`; none of these workspace copies is durable evidence. Saving either `brief.md` or
`test_operator.py` requires a separate explicit request and an explicit destination.

Session-local backtracking returns through the parent to the applicable fresh child session. Limits
are at most two failed same-signature local hypotheses, two structural reissues, and two uncertain
reductions. Exhaustion stops edits and returns the reason plus raw output as an ordinary response.

## Quick start

1. Use a supported Linux AArch64 or x86_64 target from the selected wheel compatibility list and
   a matching CPython/glibc environment. A dedicated venv is recommended, not required.
2. Install exactly one of the `pyasc` and `pyasc-dev` distributions; never install both into the
   same environment:

   ```bash
   python -m pip install --pre pyasc-dev
   ```

   Package dependencies are `pybind11==2.10.3`, `numpy<2`, and `typing_extensions`. Kernel
   execution also needs a C++17 compiler and matching Python development headers. A host backend
   such as Torch is not a universal dependency: install it only when the operator brief selects that
   host backend, and install `torch_npu` only when the selected NPU integration requires it.

   Install into the interpreter's own environment, not only into the per-user site-packages
   directory. Every pipeline process that imports the candidate runs with `python -I -B`, which
   ignores the per-user site, so a user-site-only installation is invisible to Implement's probes
   and to Verify.
3. For the currently validated simulator profile, configure CANN and the simulator library:

   ```bash
   source <CANN_INSTALL>/set_env.sh
   export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/simulator/Ascend950PR_9599/lib:${LD_LIBRARY_PATH:-}"
   ```

4. Expose the three directories under `skills/` through the agent harness's normal skills-loading
   mechanism. Without such a mechanism, point the agent at the repository root for direct reads.
5. Ask for a new operator in plain language. The parent dispatches fresh Design, Implement, and
   Verify children to create the temporary brief, source-only candidate, and independent test
   respectively. Only a parent-audited supported candidate reaches user output.

The pipeline uses the user's configured environment and does not install packages or modify CANN.
A missing prerequisite produces `NOT_RUN`/exit 3 when authoritative execution cannot run. Explicit
remediation requires fresh preflight and a fresh full Verify without backend substitution.

## Source-only candidate and exact launch boundary

A candidate is one self-contained `operator.py` module with one or more `@asctile.jit`
kernels/helpers, no sibling candidate imports, and exactly the following public boundary:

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

`variant` is required even for one variant. An unknown variant raises `ValueError` before JIT
launch and tensor access. All final tiles, unroll choices, JIT options, launch values, and
per-variant values live only in `operator.py` as source constants, literal tables, or runtime
derivations. The candidate never reads external configuration, external files, the brief, the test,
or environment variables. Brief-named runtime tensors and scalars reach the candidate only through
the `inputs` mapping described next and the required `variant` argument.

`inputs` contains brief-named runtime tensors/scalars plus Verify-supplied output targets under
every declared `new_output` name. The test allocates each mutable output with **64 bytes per side**
of guards, deriving guard elements from the actual dtype. The candidate fills and returns the
identical supplied tensor; candidate-owned replacement or new-output allocation is a contract
defect. Existing in-place/accumulated inputs retain supplied storage and are restored by the test.
Zero-launch outputs retain exact declared empty storage. The return mapping contains **exactly the
declared semantic output set, with no missing or extra keys**, including auxiliary, mutated, and
in-place outputs. Every JIT launch is inside
`launch`; multi-kernel, multi-launch, multi-output, mutation, and zero-launch implementations use
the same boundary.

The candidate has no protocol-facing entrypoint, candidate CLI, input generator, oracle,
measurement loop, backend/profile selection, environment mutation, or bookkeeping. Candidate
self-PASS, ticks, profiler output, and timing labels are never authoritative. A module or `launch`
docstring states purpose, accepted variant names, input/output names with shapes and dtypes, the
aliasing and mutation rules for inputs and outputs, a minimal call example, the supplied-output
expectation, and known limitations such as unsupported dtypes, shapes, layouts, or special-value
behavior, so the public call needs no temp brief or test. The minimal call example uses `importlib`
under a non-shadowing module name and never relies on `import operator`.

When the default `<user-output>` is the current user-session CWD, the delivered filename can shadow
Python's standard-library `operator` module. Unrelated scripts from that directory must use
`python -I` or `python -P`, or keep the delivered file in a dedicated directory and import it under
a non-`operator` module name. Pipeline candidate import remains the unique hash-derived
`pyasc_submission_<sha256(operator.py)[:16]>` name.

## Independent Verify and canonical command

Verify owns the [independent test recipe](skills/asctile-verify-operator/references/harness.md).
A fresh Verify-child writes or reviews/adopts one stable plain-Python test before reading candidate
internals. The original request
and human brief determine deterministic inputs, fixed known-answer controls, negative comparator
controls, and the independent oracle. `BRIEF_SHA256` binds the complete brief bytes;
`REQUESTED_BACKEND` binds the selected backend. Runtime performs only the stale-byte check and
never parses Markdown as serialized data.

The brief declares each AC's required variants/scopes and any permitted AC N/A pairs. The test embeds
that declared mapping and emits exactly
`AC_RESULT id=<AC-*> variant=<token> state=<passed|failed|not_run|not_applicable>` for each required
`(AC, variant)`. For an otherwise successful suite, the parent mechanically extracts the brief's
declared AC tokens and requires `brief_AC == embedded_declared == reported_AC`; every required pair
must be `passed` or have exact prior brief N/A permission. Coverage never overwrites an earlier
failure. AC N/A is distinct from measurement N/A, and zero-launch AC-EMPTY correctness must pass.
The complete audit rule is in [Verify](skills/asctile-verify-operator/SKILL.md).

A valid local candidate repair keeps brief and test byte-identical. A fresh Verify-child reviews and
adopts the existing test's inputs, oracle, comparator/controls, and AC mapping before reading the
repaired candidate. If adoption fails, it returns before candidate reading and the next fresh
Verify-child starts without the old test to author a new suite. Any test, brief, or scope change
after candidate reading, invalid Verify, or boundary breach also requires a new suite. Only a
brief-authorized measurement-only retry with byte-identical candidate, test, and brief stays in the
same suite.

Each variant runs in a separate process from an arbitrary CWD with an external cache. Candidate
import uses a unique hash-derived module name, never Python's standard-library `operator` module.
Candidate stdout/stderr are captured at fd 1/2 and restored in `finally`; candidate output is never
a verdict. The external caller (Verify-child directly or its explicitly activated machine producer)
sets and enforces a per-variant timeout. Preserve raw exit or signal/timeout status, raw stdout, and
raw stderr for every process.

The canonical per-variant command template is (replace angle-bracket placeholders with normalized
identities):

```bash
env \
  -u ASCTILE_INTERPRET \
  -u PYASC_TEST_AUTOTUNE \
  -u PYASC_PRINT_IR \
  -u PYASC_PRINT_AUTOTUNE \
  -u PYASC_DUMP_PATH \
  -u ASCENDC_DUMP \
  -u PYASC_DRY_RUN \
  -u PYTHONPATH \
  PYASC_CACHE_DIR="/absolute/session-temp/cache/run-id" \
  python -I -B /absolute/session-temp/pyasc/run-id/test_operator.py \
    --operator /absolute/session-temp/pyasc/run-id/operator.py \
    --brief /absolute/session-temp/pyasc/run-id/brief.md \
    --backend <REQUESTED_BACKEND> \
    --variant tail
```

All of `--operator`, `--brief`, `--backend`, and `--variant` are required. The backend must match
`REQUESTED_BACKEND`. Intentional `PYASC_DRY_RUN=1` is permitted for exactly two invocations:
explicit `--compile-only`, which is incompatible with `--measure`, and the named
`--launch-dependence-control`, a separate diagnostic run after the correctness suite that is
mutually exclusive with `--measure` and `--compile-only`. `--measure` requires a complete explicit
performance contract in the brief. Targeted diagnostics never substitute for all required variants
and the route/source audit.

### Terminal exits and scopes

| Exit | Test-owned marker | Meaning and publication rule |
|---:|---|---|
| 0 | `VERIFY_VARIANT_PASS` | Supported requested-scope PASS only; all variants, complete AC coverage, and parent audits are required before publication |
| 1 | `VERIFY_CANDIDATE_FAIL` | Valid candidate/contract failure; no publication |
| 2 | `INVALID_VERIFY` | Invalid test/oracle/command/stale brief/procedure; no candidate backtrack or publication |
| 3 | `NOT_RUN` | `authoritative execution did not complete`: required backend/environment was unavailable or bounded triage established an external crash/signal/timeout/backend limitation; no fallback, automatic candidate repair, or publication |
| 4 | `MEASUREMENT_UNSATISFIED` | Requested measurement is unavailable, failed, or inconclusive; exit 4 never publishes |
| 5 | `VALIDATION_ONLY` | Explicit limited evidence only; never supported PASS. As a variant result it never publishes; the satisfied named `--launch-dependence-control` is instead a non-authoritative diagnostic that does not change the variant outcome |

Every terminal marker carries variant, backend,
`scope=correctness|compile_only|performance|validation_only`, brief hash, operator hash, and
`tested_test_sha256`. It is the last test-owned Python stdout line, but need not be the last raw
simulator stdout line: later runtime trailers are preserved as non-authoritative diagnostics. For a
normally completed test procedure, missing or mismatched markers are invalid verification, including
exit 0 without an exact supported PASS marker. External crash, signal, or timeout first receives
bounded triage, not automatic candidate repair or generic normal-completion invalidity. Compile-only
establishes no runtime correctness claim. Correctness never depends on measurement. Validation-only
is never supported PASS.

After measurement exit 4, correctness-only delivery requires prior brief
`correctness_only_after_unsatisfied_measurement: permitted` and a separate fresh full
correctness-scope suite with exit 0 and exact `VERIFY_VARIANT_PASS scope=correctness` markers for
every variant, followed by the parent's AC and route/source audits at one tested hash. The field
defaults to `forbidden`; mandatory performance then cannot downgrade to correctness.

## Tested-hash binding and atomic publication

The first supported PASS marker fixes `tested_operator_sha256`; all other variants and the parent's
route/source audit must match `tested_operator_sha256`. Any within-suite source mismatch invalidates
the whole suite and requires a new suite. Immediately before publication, the parent rechecks
temporary `operator.py` against `tested_operator_sha256`.

Hash `test_operator.py` before every process. The first supported PASS also fixes
`tested_test_sha256`; every later supported-PASS marker/run and the parent's route/source audit must
use byte-identical `test_operator.py` at `tested_test_sha256`. Any test edit after candidate reading
or any variant result requires a new suite; no mixed-suite publication is permitted. Immediately
before publication, the parent rechecks `test_operator.py` against `tested_test_sha256` as well.

Only the parent publishes, after supported full-suite PASS, complete AC coverage, and passing
route/source and child-write tool audits at the same tested source/test hashes. The parent confirms
that the destination is unchanged since its pre-child baseline and that no child wrote to user
output; an existing destination also requires separate explicit overwrite permission. Publication
uses one atomic sibling-temp replacement, with exact new/existing file modes and distinct
pre/post-replace error rules. Verify-child never publishes.

The full mode expressions, destination checks, and error semantics are owned solely by
[Verify: Parent-side AC audit and publication](skills/asctile-verify-operator/SKILL.md#parent-side-ac-audit-and-publication).
No auxiliary publication record or receipt is created. A hard crash between sibling write and atomic
replacement is outside the Patch-3 recovery claim.

## Backend selection and metric boundaries

Human-facing documentation calls the backends **simulator** and **NPU**.
`asctile.Backend.Model` and `asctile.Backend.NPU` are installed API enum names. Availability and
validation are distinct.

- An explicit simulator or NPU request selects only the requested backend. An unavailable explicit
  backend produces `NOT_RUN`/exit 3 without fallback, substituted evidence, or publication.
- Without an explicit choice, select only an actually available and validated backend. With both
  validated backends available, correctness defaults to simulator. Performance defaults to NPU only
  after NPU procedure acceptance; otherwise use simulator with an explicit simulator-relative
  limitation.
- Available-but-unvalidated NPU permits only separately consented validation-only evidence with
  `VALIDATION_ONLY`/exit 5. Such evidence is not supported correctness, performance, or backend
  acceptance.
- With no explicit backend choice and no validated runtime, compile-only fallback requires available
  compilation and prior `compile_only_fallback: permitted`; it never follows candidate, test, or
  measurement failure. Explicit compile-only delivery needs real nonempty compilation, the parent's
  source audit, and an explicit destination. Zero-launch is not a compile specialization: all-zero
  compile-only requests produce `NOT_RUN`/exit 3 with textual reason `no_jit_specialization`.
- Simulator ticks are simulator-relative whole-launch evidence, never hardware latency. NPU task
  time is the selected device metric, not automatically application wall time. Simulator and NPU
  samples, scopes, and statistics are never mixed, converted, aggregated, or compared.
- Multi-kernel measurement never silently selects the first kernel. Explicit source-derived task
  selectors and the brief's exact metric scope are required for any named task set.
- NPU acceptance is version- and evidence-scoped: it holds only for an installed package version and
  device profile with recorded accepted NPU evidence. No such evidence is recorded for the installed
  package version the skill references carry provenance from, so NPU acceptance is `not_run` for
  that version on every device profile, never PASS, and any other version or host starts at
  `not_run` again until an actual NPU run supplies accepted evidence. Simulator evidence cannot
  establish an NPU kernel result, numerical correctness, profiler result, or hardware performance.

## Explicit extensions

Only an explicit user choice of `audit` or `performance_comparison`, together with an explicitly
selected `<evidence-dir>` outside default user output, permits loading
[the explicit-extension contract](skills/asctile-verify-operator/references/profiles.md). Ordinary
requests never load that contract and create no extension evidence. Ordinary words and legacy
filenames activate nothing. Extension evidence never changes the executable verdict, tested-hash
binding, routing, or publication gate.

A single requested measurement without comparison or durable evidence uses `--measure` and the
session transcript only. Audit and performance-comparison capabilities remain separately activated
and separately destination-bound.

## Historical Patch-2 evidence and migration

Patch 2 used a persistent multi-artifact task directory, external candidate values, generated
per-run verification sources, and a separate routing lifecycle. Those old artifact protocols are
historical only. Patch 3 neither loads nor automatically migrates the old protocols, and Patch-2
clean-room, crash, backend, or publication PASS results never become Patch-3 PASS.

Preserved V9 and Patch-2 workdirs, logs, hashes, and evidence remain unchanged and prove only the
recorded old cases. Continuing an old task requires an explicit new Patch-3 temp workspace, a human
brief containing the semantics, source-only candidate values, the exact two-argument boundary, and
fresh independent Verify. No legacy adapter or mass migration is provided.

The preserved simulator `tile=1,grid>1` observation remains bound to the recorded fp16 grid-stride
UB-add source, `Ascend950PR_9599`, and simulator environment. The grid=1 workaround and tile=2
multi-block controls were exact only for that recorded structure. A later historical reduction
found a different unwritten-count pattern. Neither observation is a global law, an NPU fact, an
automatic candidate defect, or new Patch-3 backend acceptance. Measurement noise remains separate
from correctness.

Static contract checks and controlled generic-Python fixtures are not real simulator/NPU operator
acceptance or executable extension acceptance. Fresh acceptance must state actual scope, commands,
process results, tested hash, backend limitations, and any not-run boundary without inferring PASS
from historical evidence.

## Deferred Tune boundary

Patch 3 contains only Design, Implement, and Verify. The pre-Patch-3 Tune plan is incompatible
as-is and is neither edited nor implemented by Patch 3. Tune remains a deferred rebase boundary,
not an implemented or accepted capability.

Any future Tune rebase must use a whitelist of source literal locations/constants and whole temp
challengers with `brief.md + operator.py + test_operator.py`. Values-only literal edits belong to
Tune; surface/derivation/code changes belong to Implement; semantics, route, constraints, and
performance-contract changes belong to Design. Verify retains the correctness and comparison
verdict. No challenger promotion occurs without the applicable fresh independent evidence.
