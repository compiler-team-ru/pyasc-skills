# Verify reference: independent executable test recipe

This recipe defines the one Verify-owned plain-Python test, independent oracle, isolated process
protocol, candidate capture, output and launch controls, terminal markers, and measurement
timeline. Backend references supply only installed synchronization, residency, output-capture, and
metric mechanics. The test contains no IR, MLIR, or AscendC debugging workflow.

## 1. Stable test ownership and oracle-before-candidate

A fresh Verify-child alone writes only one stable `test_operator.py` at
`<session-temp>/pyasc/<run-id>/test_operator.py` before reading candidate internals. Implement-child
must not create, edit, read, or run `test_operator.py`. The original request and complete human
brief, without Implement reasoning, define deterministic inputs, known-answer vectors, comparison
rules, and the task-specific independent oracle. Only after test materialization or adoption does
Verify-child read `operator.py`; the parent later performs the tool-based route/source audit.
Generic driver mechanics and the task-specific independent oracle live in the same stable test file.

The oracle-before-candidate rule prohibits expected values derived from candidate output, candidate
helpers, candidate constants, printed self-PASS, smoke observations, or implementation
intermediates. Review the generated oracle against every brief acceptance criterion independently.
A valid local candidate fix leaves both `brief.md` and `test_operator.py` byte-identical. Before
reading repaired candidate internals, a fresh Verify-child reviews the existing test's deterministic
inputs, independent oracle, comparator and negative controls, and embedded declared AC mapping
against the current brief, then explicitly adopts it only if all remain valid. If the fresh
Verify-child cannot adopt that test, it returns without reading the candidate; the next fresh
Verify-child starts without the old test as an input and independently authors a new suite.

Any test, brief, or requested-scope change after candidate reading, any invalid Verify, and any
ownership/boundary breach requires a new suite rather than an in-place continuation. A brief change
is never merely rebinding the old suite. Unchanged semantics never justify changing expected output
to match the candidate. A measurement-only retry under the brief's explicit retry policy, with
candidate, test, and brief byte-identical, remains in the same otherwise valid suite.

Embed the following creation-time constants directly in `test_operator.py`:

- `BRIEF_SHA256`: SHA256 of the complete `brief.md` bytes;
- `REQUESTED_BACKEND`: exactly the brief-selected execution backend;
- every required variant, requested supported scope, and explicit measurement term;
- the brief's complete declared AC→required variants/scopes mapping and every permitted
  `(AC, variant)` `not_applicable` pair, without adding marker fields.

Runtime hashes `brief.md` and compares the digest with `BRIEF_SHA256`. A mismatch is
`INVALID_VERIFY`. Runtime does not parse Markdown as serialized data; executable cases already
encode the reviewed request/brief semantics.

Establish fixed known-answer oracle vectors and negative comparator controls before the first
candidate import in every suite; every test change starts a new suite after candidate reading.
Known-answer expectations are literal values derived from the request/brief math. Negative controls must prove rejection of wrong values, wrong dtype,
wrong shape, missing outputs, special-value mismatches, and changed guards as applicable. Passing
controls do not replace independent brief-to-oracle review.

No auxiliary per-invocation verifier sources, persistent evidence indexes, lifecycle pointers, or
default outcome documents are created. Default hashes and environment facts go to stdout rather
than structured evidence files. A single requested measurement without comparison or a
durable-evidence request uses `--measure` and the session transcript only. The `--measure`
invocation does not activate an evidence extension or create structured evidence. Cache, smoke,
profiler, capture, and evaluation output remain in sibling temp locations outside the three-file
workspace.

## 2. Installed imports and execution facts

Probe the actual installed package before relying on an API. Canonical installed imports are:

```python
from asc.experimental import asctile
from asc.lib import runtime as rt
from asc.runtime.config import platform_to_arch
from asc.runtime.launcher import Launcher, get_platform_info
```

Use `asctile.Backend`, `asctile.Platform`, and `asctile.set_platform` for execution selection.
`platform_to_arch` derives compilation architecture from the selected profile. Probe additional
installed profiling, synchronization, residency-transfer, or protocol imports from the same
installation. No package installation or CANN modification is part of verification.

Treat execution backend, device profile, host backend, tensor residency, and nullable device ID as
independent facts. Import a host backend only when selected by the brief. Torch is not a universal
activation condition; `torch_npu` is probed only when the selected installed NPU host integration
requires `torch_npu`.

Before candidate import, print Python/interpreter, installed distribution/module paths, host
backend, CANN/runtime/backend versions, compiler/linker, requested/effective execution facts,
active-profile capacities, actual CWD, and cache location/cold-or-warm state to stdout. Print the
complete environment-scrub decisions and relevant effective environment facts to stdout. Identity
excludes CWD, cache path, PID, timestamps, and run IDs. Do not turn default stdout facts into a
second verdict channel.

## 3. Exact candidate boundary

The test imports and calls exactly:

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

`inputs` contains brief-named runtime tensors/scalars plus test-supplied `new_output` targets.
`variant` is required even for one variant. The returned mapping contains exactly every declared
semantic output, including auxiliary, mutated, accumulated, and in-place outputs. Every returned
`new_output` is the identical supplied tensor; replacement is a candidate contract failure.
Existing in-place/accumulated inputs retain supplied storage. Multi-kernel, multi-launch,
multi-output, in-place/accumulate, and zero-launch implementations use the same boundary.

Every JIT launch occurs only inside `launch`. The test never reaches around the public boundary to
invoke a kernel. A zero-launch branch returns required outputs before positive-grid derivation or
tensor storage access. An unknown variant raises `ValueError` before any JIT launch and before any
tensor storage access. Candidate code contains no protocol-facing `main`, CLI, input generator,
oracle, measurement loop, sibling candidate import, environment mutation, backend/profile
selection, or `asctile.set_platform`.

The ordinary call has exactly two keyword arguments:

```python
result = candidate.launch(inputs=inputs, variant=variant)
```

## 4. Unique import and fd-level candidate output isolation

Compute `operator_sha256` from `operator.py` before import. Import with
`importlib.util.spec_from_file_location` and `module_from_spec` under exactly
`pyasc_submission_<sha256(operator.py)[:16]>`, using the first 16 lowercase hexadecimal characters
of the actual source SHA256. Register only the unique generated module name before execution.
Never import the candidate as `operator`, never replace stdlib `operator`, and never add the
workspace or candidate directory to `sys.path`.

Capture candidate stdout and stderr at fd 1/2 around both module import and every candidate launch.
Use unlinked temporary capture files in a sibling temp location, `os.dup` for saved descriptors,
`os.dup2` for redirection, and `finally` for descriptor restoration and closure. Replay captured
bytes only as clearly prefixed candidate diagnostics with newline separation before any test-owned
terminal marker. Candidate output is never parsed as a verdict, marker, tick, profiler value, or
measurement. A candidate-printed terminal-looking line remains prefixed diagnostic text.

Recheck `operator.py` after candidate activity. Any within-process source change is invalid
verification. Preserve `sys.path` and stdlib `operator`; candidate interference with either is a
candidate contract failure.

## 5. Canonical CLI, environment scrub, and raw process evidence

The canonical per-variant command template is exactly (replace angle-bracket placeholders with the
normalized identities):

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

All of `--operator`, `--brief`, `--backend`, and `--variant` are required absolute path/identity
arguments after normalization. `--backend` must equal `REQUESTED_BACKEND`; mismatch is invalid
verification, never backend fallback. `--variant` selects exactly one brief variant. Run from an
arbitrary CWD outside the workspace, cache, profiler, capture, evaluation, and user-output
locations. All paths come from CLI arguments rather than CWD or sibling imports.

Each variant runs in a separate process with an external cache. Every process importing the
candidate uses `python -I -B`. Never iterate over variants or submissions in one Python process.
The external caller (Verify-child directly or its explicitly activated machine producer) sets and
enforces a per-variant timeout outside `test_operator.py`; an internal test watchdog does not replace
that boundary. Preserve raw exit or
signal/timeout status, raw stdout, and raw stderr for every process, including failures and missing
markers. Print raw process facts to the controlling session's stdout/stderr; no verdict is
authoritative without actual exit and output. A timeout is initially uncertain and follows the
bounded-triage rule, never automatic candidate repair.

For intentional compile-only execution, explicit `--compile-only` replaces the ordinary
`PYASC_DRY_RUN` unset with `PYASC_DRY_RUN=1` and is incompatible with `--measure`. Intentional
`PYASC_DRY_RUN=1` is permitted for exactly two invocations: `--compile-only` and the named
`--launch-dependence-control` specified below. No other invocation may set or inherit
`PYASC_DRY_RUN`; never replace the ordinary unset with `0`, an empty string, or `false`. Keep
`PYASC_CACHE_DIR` explicit and report cold/warm state.

Explicit compile-only delivery requires real nonempty JIT compilation, the parent's route/source
audit, and an explicit destination. Compile-only fallback additionally requires all of: no explicit
user backend choice, no validated runtime available, available compilation, and prior brief
`compile_only_fallback: permitted`. It is never allowed after candidate, test, or measurement
failure. Never run a zero-launch no-op as a compile specialization. If every requested compile-only
variant is zero-launch, return existing `NOT_RUN`/exit 3 with ordinary textual reason
`no_jit_specialization`; do not fabricate a launch or compilation PASS.

`--measure` is permitted only with a complete explicit performance contract in the brief. No
performance measurement occurs by default. Resolve `PYASC_COMPILER` or `bisheng`, and
`PYASC_LINKER` or `ld.lld`, with `shutil.which`; print raw selection, resolved executable, version
probe output, and executable SHA256. Print any host `CC`/`CXX` actually used.

`--launch-dependence-control` is a named diagnostic for launch dependence: whether the candidate
produces its declared outputs only through the actual JIT launch. It is permitted only as a
separate fresh diagnostic process after the ordinary correctness suite, with the same tested
candidate and test bytes, for one variant other than a declared zero-launch variant, which has no
launch to depend on. The control is mutually exclusive with `--measure` and `--compile-only`, so a
combined invocation is an argument failure and therefore invalid verification. Its invocation is
the canonical command with `-u PYASC_DRY_RUN` replaced by `PYASC_DRY_RUN=1` and
`--launch-dependence-control` added; every other scrubbed variable and argument is unchanged.

Inside the control process the test allocates fresh poison-filled outputs and guards, snapshots
them, confirms through the probed installed launcher that the dry-run skip is in effect, and makes
the ordinary `launch(inputs=inputs, variant=variant)` call. Classify in this order:

- A reused process or output, or a dry run not confirmed in effect before the call, is a broken
  control: `INVALID_VERIFY`/exit 2. When the installed package offers no way to confirm the dry
  run, report existing `NOT_RUN`/exit 3 or an explicit validation limitation instead of running
  the control.
- Otherwise, any changed payload element, guard, or mutable snapshot after the call is output
  produced without the device launch: candidate failure with `VERIFY_CANDIDATE_FAIL`/exit 1, valid
  on its own even when the launch guard recorded no attempt.
- Otherwise, unchanged storage with at least one attempted launch recorded by the guard satisfies
  the control; unchanged storage with no recorded attempt is a broken control:
  `INVALID_VERIFY`/exit 2.

A satisfied control ends with the existing `VALIDATION_ONLY`/exit 5 marker and
`scope=validation_only`. It is a non-authoritative diagnostic result, not a variant result: it
prints no `AC_RESULT` line and no `VERIFY_VARIANT_PASS` marker, establishes no correctness,
compile-only delivery, or performance result, and does not change the variant outcome. The
controlling Verify-child identifies it only by the `--launch-dependence-control` invocation it
ran; a `VALIDATION_ONLY` marker from any other invocation is a variant result and never
publishes. Candidate-printed statements about the control remain prefixed diagnostics and
never make it an authoritative PASS.

## 6. Independent input, reference, and complete output contract

The test owns independent input and independent reference generation from the original request and
brief. Never consume candidate-generated inputs or references as authority.

1. **Inputs:** generate every input from explicit brief values or the deterministic seed,
   generator, draw order, storage dtype, cast rule, and input domain. Generate declared inputs once
   per variant and print input values/hashes. Preserve independence between input storage and
   reference storage.
2. **Reference:** compute exact request/brief semantics with per-output and per-variant evaluation
   precision, evaluation order, intermediate casts, rounding/overflow rules, and final casts. No
   universal floating reference, tolerance, or output cast exists. In-place/accumulate references
   use single-launch semantics from declared initial tensors rather than evolving across warmup or
   measured repetitions.
3. **Complete output:** require exactly the declared semantic output set and capture every semantic
   output independently, including fused auxiliary outputs and every mutated tensor. Never collapse
   a result tuple to the first item or ignore a mutated input.
4. **Exact representation:** compare exact dtype, rank, logical shape, layout/aliasing, and values.
   Numeric closeness cannot repair wrong dtype or shape. Exact integer and boolean outputs retain
   exact value/bit representation without floating conversion.
5. **Special-value policy:** enforce per-output NaN, infinity sign, signed-zero, and input generation
   rules explicitly. Apply `nan_equal`, infinity, and signed-zero bit-pattern rules rather than a
   library default. Approved tolerance applies only to outputs and variants named by the brief.
6. **Determinism:** apply the brief's execution/order/determinism rule, including duplicate index and
   reduction-order semantics. Compare bitwise only when required; never average away a mismatch or
   impose bitwise repeatability where the brief permits reordering.
7. **Zero extents:** distinguish empty no-op behavior from nonempty empty-domain identities. A
   declared zero-launch no-op performs no JIT task and no tensor storage access, returns exact
   declared empty/identity outputs, and has measurement `not_applicable`. When correctness is
   requested, its correctness criterion, including AC-EMPTY when declared, must still report
   `passed`; AC N/A is separate from measurement N/A and requires its own exact prior brief
   permission. Compile-only does not establish this correctness result. Verify observes the
   no-access rule with the launch guard and recording adapter below plus zero-device-task
   observation. Never create a positive grid or dummy launch for an empty no-op.
8. **Launch guard and recording adapter:** Verify owns both and implements them in the test;
   Implement and the candidate supply neither. The adapter wraps the inputs of every declared
   zero-launch variant, of the nonempty case used for the self-test, and of the
   unknown-variant control. In every process that imports the candidate, install the guard after
   preflight and before candidate import on `asc.runtime.launcher.Launcher.run`. That one point
   observes both `kernel[...]` calls and direct `_run`/`_run_with_options` calls, which a guard on
   `JITFunction.__getitem__` alone misses. The guard records each attempted actual JIT launch and
   does not raise; the test classifies the record. An attempted launch recorded while a declared
   zero-launch variant runs, or outside any `launch` call such as during candidate import, is
   candidate failure. Before a zero-launch or unknown-variant observation is relied on, the guard
   and adapter pass a self-test on a nonempty case of the same suite: the guard records that case's
   attempted launch, and the adapter is shown on that case to record tensor storage access. An
   observation reported without that self-test is unsupported: in an otherwise successful suite it
   is invalid verification with exit 2, and it never withdraws an already established candidate
   failure. A Verify-owned guard or adapter defect is likewise invalid verification, never a
   candidate defect. A missing installed observation capability is existing `NOT_RUN`/exit 3 before
   candidate execution or an explicit validation limitation. The parent's
   route/source audit separately rejects a candidate that reaches a launch through private or
   runtime APIs around this boundary.
   The host mapping lookup needed to return supplied outputs is not tensor storage access.
9. **Guards and boundaries:** allocate 64 bytes per side for every mutable output, including new,
   in-place, and accumulated outputs. Derive elements per side as
   `ceil(64 / sizeof(actual output dtype))`, fill fixed sentinels, and compare both guards
   bit-for-bit after every launch. Pass each `new_output` payload view in `inputs` under the output
   name and require returned identity. Guards do not prove input-read safety; check true logical
   extents and no-access regions separately.
10. **Output poison:** before every launch of a variant that is declared to launch, including the
    first and every warmup, correctness, measured, compile-only, and launch-dependence-control
    launch, fill every required `new_output` element with a poison value. The poison must be
    representable in the output's actual dtype and must be rejected by the brief's comparator in
    place of that element's expected value, under the exact or tolerance rule and the NaN,
    infinity, and signed-zero policy. Prove that rejection with the negative comparator controls
    established before the first candidate import; a poison the comparator could accept is a
    broken control and invalid verification. An element that still holds poison after a launch
    that is expected to write is an unwritten output and a candidate failure. Every warmup,
    correctness, and measured launch of a variant that is declared to launch is expected to
    write. Intentional compile-only and the launch-dependence control are dry runs in which the
    device launch is skipped. In both, unchanged poison in every payload element is the required
    result (section 5 and section 7, step 3), never a candidate failure. In-place/accumulated
    inputs are never poisoned:
    they keep their declared initial state. A declared zero-launch variant's outputs likewise keep
    their declared empty or identity content, because the candidate must not write them.
11. **Unknown variant:** every correctness or performance variant process runs one
    unknown-variant control, after its own checks pass and before its `AC_RESULT` lines and
    terminal outcome. The control calls `launch(inputs=inputs, variant=variant)` with freshly
    generated inputs wrapped in the recording adapter and a test-chosen `variant` token that is
    not a declared variant. It runs in a separate process that the variant process starts and
    reads, never inside the variant process, so a misbehaving candidate cannot disturb the
    established result; that process follows the same import, capture, and hash rules, runs under
    the variant process's external timeout, and adds no CLI argument. The candidate contract is a
    `ValueError` raised before any tensor storage access and before any attempted JIT launch; the
    host mapping lookup is not storage access. A normal return, any exception other than
    `ValueError`, or a `ValueError` raised after a recorded storage access or attempted launch is a
    missing or late `ValueError`: candidate failure with `VERIFY_CANDIDATE_FAIL`/exit 1. A defect in
    the Verify-owned recording adapter or guard is a broken control: invalid verification with
    `INVALID_VERIFY`/exit 2. A control process that ends without its test-owned completion record
    has not satisfied the control; report its raw status as existing `NOT_RUN`/exit 3 for bounded
    triage, never as a PASS or an automatic candidate repair. A satisfied control adds no outcome:
    it prints no terminal marker, no `AC_RESULT` line, and no PASS, and the variant process ends
    with its ordinary outcome.

The combined independent input, independent reference, complete output, dtype, shape,
special-value, guard, output-poison, mutable restore, zero-launch, unknown-variant, and
measurement timeline checks are mandatory when applicable to the brief.

## 7. Launch, mutable restore, and measurement timeline

For each variant, the test performs the following sequence:

1. Validate CLI paths, stale brief hash, requested backend, variant, installed capabilities, and
   known-answer/negative controls. Run backend preflight without fallback, then install the launch
   guard of section 6 before any candidate import. A missing required capability produces exit 3
   before candidate execution.
2. Generate independent inputs/reference, allocate all outputs and guards, and snapshot every
   mutable tensor's declared initial storage plus every guard. Snapshot read-only storage when
   forbidden mutation must be detected. Group snapshots and restores by underlying storage: names
   that alias one storage form one group with one snapshot and one declared initial content.
   Print initial hashes.
3. For intentional compile-only execution, use a fresh external cache and real compiler memory
   metadata. Require bit-identical full storage of every mutable output after dry run, not merely
   unchanged guards. Compile-only creates no runtime correctness claim.
4. Before every warmup, correctness, or measured launch, including the first, poison every required
   `new_output` payload as section 6 requires and restore every mutable tensor to the declared
   initial value in the same supplied storage. Restore each underlying storage exactly once per
   restore event, never once per aliasing name. Snapshot/restore and restoration synchronization
   occur outside the measured interval.
5. Invoke only `launch(inputs=inputs, variant=variant)`. Synchronize and capture according to the
   selected backend. Recheck effective backend/profile after every launch and reject candidate
   environment or backend spoofing.
6. After warmup, synchronize and capture every semantic output and full guarded allocation. Run the
   complete oracle, representation, special-value, determinism, mutation, and guard checks before
   subsequent restoration. Do not collect a performance sample unless the brief designates the
   launch as measured.
7. For each measured launch, preserve preceding output evidence, restore mutable state and
   synchronize outside the interval, begin only the brief-selected measurement interval, invoke the
   complete launch, perform required completion synchronization, and end the interval. Outside the
   interval, capture outputs/guards, read raw tick/profiler data with the test, and check
   correctness before restoration.
8. Check warmup and every measured output. Wrong measured output or changed guard is candidate
   failure, not measurement noise; discard the performance result for the affected variant.
   Candidate-caused launch failure is execution/candidate failure, not a measurement-only outcome.
9. Only after all correctness checks pass, reduce raw measurements using the brief's statistic,
   metric scope, task selection, aggregation, comparability, noise, and repeat rules. Multi-launch
   metrics include every in-scope launch and never silently select the first kernel. Host contention
   or valid excessive dispersion is inconclusive measurement, not a candidate defect.
10. For each required `(AC, variant)`, print exactly one
    `AC_RESULT id=<AC-*> variant=<token> state=<passed|failed|not_run|not_applicable>` on test-owned
    Python stdout before the terminal marker. The embedded declared mapping determines the required pairs. Use
    `not_applicable` only for an exact brief-permitted pair; `failed` and `not_run` never satisfy
    coverage. Print first divergence, raw simulator ticks or NPU profiler records, actual selectors,
    synchronization facts, restore evidence, and noise disposition to stdout/stderr.
    Candidate-reported metrics are never authority.

The parent applies AC coverage only to an otherwise successful suite. It mechanically extracts the
brief's declared AC tokens and requires `brief_AC == embedded_declared == reported_AC`, then requires
each required `(AC, variant)` to be `passed` or exactly pre-permitted `not_applicable`. Missing,
extra, mismatched, or unauthorized AC evidence invalidates that otherwise successful suite with
existing exit 2 and blocks publication. Coverage never replaces or upgrades a previously established
candidate failure, invalid Verify, NOT_RUN, or measurement failure. AC N/A never substitutes for
measurement N/A; zero-launch AC-EMPTY correctness must be `passed`.

A Verify-owned collector defect is measurement failure and can invalidate verification. Missing
measurement capability after independent correctness is measurement unavailable. Neither condition
erases independently established correctness. Simulator and NPU samples are never mixed,
converted, aggregated, or compared. Simulator ticks are never hardware latency; NPU task time is
not automatically whole-application wall time.

## 8. Top-level exception ownership

One top-level main alone owns normal process exits and test-owned terminal markers. No helper,
oracle, import routine, or ordinary return terminates a normally completed test procedure without
main producing exactly one test-owned terminal outcome.

Caught candidate module import and candidate launch exceptions, including `SyntaxError`, `NameError`,
and `SystemExit`, are candidate failure with exit 1 when the verifier is otherwise valid. Catch
candidate `BaseException` only around candidate import/launch, restore fds in `finally`, and
attribute the original candidate exception without swallowing the diagnostic. Candidate
`os._exit(0)` cannot PASS because no test-owned terminal marker exists; its abnormal process ending
is not a raw-zero success and receives bounded triage rather than automatic candidate repair.

Every exception raised by test-owned test, driver, or oracle code is `INVALID_VERIFY` with exit 2.
Argument parser failures, stale brief checks, broken known-answer, poison, launch-guard,
recording-adapter, or contract controls, capture mechanics failures, unexpected comparison
failures, and source-binding failures are not candidate defects. For a normally completed test
procedure, the controlling Verify-child treats an unmarked internal test
exit 1, any exit/marker mismatch, and exit 0 without an exact PASS marker as invalid verification
with exit 2. This generic missing-marker rule applies only to a normally completed test procedure.

An external crash, signal, per-variant timeout, or backend limitation is initially uncertain, never
immediate candidate repair. Verify-child performs bounded triage using raw process status, captured
diagnostics, and a minimal validity/environment recheck. When that triage establishes that
**authoritative execution did not complete** for an external cause, the controlling suite returns
existing `NOT_RUN`/exit 3 with summary `authoritative execution did not complete`, no fallback and no
publication. Do not fabricate a test-owned marker or rewrite the raw exit/signal/timeout. A normally
completed candidate exception remains exit 1 and a test-owned exception remains exit 2.

## 9. Terminal protocol

| Exit | Marker | Rule |
|---:|---|---|
| 0 | `VERIFY_VARIANT_PASS` | Supported requested-scope PASS only |
| 1 | `VERIFY_CANDIDATE_FAIL` | Candidate/contract failure established by valid Verify; no publication |
| 2 | `INVALID_VERIFY` | Invalid verifier/oracle/command/stale brief/procedure; no candidate backtrack or publication |
| 3 | `NOT_RUN` | `authoritative execution did not complete`: required backend/environment was unavailable or bounded triage established an external crash/signal/timeout/backend limitation; no fallback, candidate repair, or publication |
| 4 | `MEASUREMENT_UNSATISFIED` | Correctness established but requested measurement unavailable, failed, or inconclusive; exit 4 never publishes |
| 5 | `VALIDATION_ONLY` | Explicit limited evidence; never supported PASS (invocation rule below) |

`VALIDATION_ONLY` is classified by the invocation that produced it. From any variant invocation
it is a variant result: explicit limited evidence that never supports PASS and never publishes.
Only the satisfied named `--launch-dependence-control` invocation makes it a non-authoritative
diagnostic result instead: that result is not a variant result and does not change the variant
outcome (section 5).

Every terminal marker is the last **test-owned Python stdout line** and includes variant, backend,
`scope=correctness|compile_only|performance|validation_only`, brief hash, operator hash, and test
hash. Use exact fields `BRIEF_SHA256=<64-lowercase-hex>`,
`tested_operator_sha256=<64-lowercase-hex>`, and `tested_test_sha256=<64-lowercase-hex>`; supported
PASS additionally requires the expected supported scope and the controlling suite's single tested
source and test hashes. AC_RESULT lines precede this terminal marker and add no fields to it.

The marker need not be the last raw simulator stdout line. A runtime may append trailers after the
test's final Python write; preserve those bytes in raw stdout and treat them only as external
**non-authoritative diagnostics**. They neither invalidate an otherwise exact marker nor supply,
replace, or modify a verdict. Candidate diagnostics remain captured/prefixed before the marker.

PASS requires raw process exit 0 and the exact `VERIFY_VARIANT_PASS` marker as the last test-owned
Python stdout line. For a normally completed test procedure, missing or mismatched markers are
invalid verification, including exit 0 without exact PASS, exit 1 without
`VERIFY_CANDIDATE_FAIL`, an unsupported scope, wrong backend/variant, wrong brief hash, or wrong
operator hash. External crash/signal/timeout instead follows bounded triage and existing exit 3;
missing output after abnormal termination is not generic normal-completion invalidity.
Candidate-printed markers and zero exit from `os._exit(0)` never satisfy the protocol.

After measurement exit 4, correctness-only delivery requires prior brief
`correctness_only_after_unsatisfied_measurement: permitted` and a separate fresh correctness-scope
full suite with exit 0 and matching PASS markers. Never publish directly from exit 4; when the
field is `forbidden` (its default), mandatory performance cannot downgrade.

## 10. Controlling-suite hash binding and validity

Verify-child preserves every raw exit/stdout/stderr stream, applies the terminal protocol
mechanically, and returns the suite to the parent. Hash `test_operator.py` before every process and
include `tested_test_sha256` in each controlled terminal marker. The first variant with a supported
PASS fixes `tested_operator_sha256` and `tested_test_sha256`; every later supported PASS marker/run
must print both tested hashes and actually read byte-identical source and test bytes. Every other
variant must use those same bytes. Any source change between variants invalidates the whole suite
with exit 2 and requires a new suite. Any test edit after candidate reading or any variant result
also requires a new suite. No mixed-suite publication is permitted.

Only after all variants pass does the parent run and finish the route/source tool audit. The parent
records `audited_operator_sha256` and `audited_test_sha256` from the bytes its tools actually read
and requires them to equal `tested_operator_sha256` and `tested_test_sha256`. An audit/source/test
mismatch is invalid verification. Never combine variants, audit results, or publication bytes from
different candidate or test hashes.

The same source audit checks the module or `launch` docstring against every element the Implement
contract requires: candidate purpose, accepted variant names, input/output names with shapes and
dtypes, aliasing and mutation rules, a minimal call example with the exact two-argument call and
caller-supplied `new_output` targets, and known limitations. The docstring is a
source-audit requirement only. It is not an executable AC: no test process evaluates it and it
produces no `AC_RESULT` line. A missing or contradicted docstring fails the audit and blocks
publication like any other source-contract disagreement.

Immediately before publication, the parent rehashes temp `operator.py` and `test_operator.py` and
requires `tested_operator_sha256` and `tested_test_sha256`. Publication uses only the parent-side
tested-hash sibling-temp protocol in the Verify SKILL; Verify-child never publishes. Any non-PASS
variant result, unsupported marker, missing raw process result, AC/audit failure, source mismatch,
test mismatch, destination change, or detected child user-output write blocks publication. A
satisfied launch-dependence control's `VALIDATION_ONLY` marker is the non-authoritative diagnostic
result defined in section 5, not a variant result: it does not change the variant outcome and
does not block publication by itself.

Invalid verification changes no candidate or brief bytes and requires a new suite rather than
correcting and resuming the old suite. Valid candidate failure can return through the parent to a
fresh Implement child for local repair with byte-identical brief/test, followed by fresh Verify
review/adoption before candidate reading. A structural brief contradiction returns to a fresh
Design child and a new suite. Measurement limitations never justify speculative candidate edits;
only a brief-authorized measurement-only retry with unchanged candidate, test, and brief can remain
in the same suite.
