# Verify reference: independent executable test recipe

This recipe defines the one Verify-owned plain-Python test, independent oracle, isolated process
protocol, candidate capture, terminal markers, and measurement timeline. Backend references supply
only installed synchronization, residency, output-capture, and metric mechanics. The test contains
no IR, MLIR, or AscendC debugging workflow.

## 1. Stable test ownership and oracle-before-candidate

Verify alone writes only one stable `test_operator.py` at
`<session-temp>/pyasc/<run-id>/test_operator.py` before reading candidate internals. Implement never
writes or edits `test_operator.py`. The original request and complete human brief, without Implement
reasoning, define deterministic inputs, known-answer vectors, comparison rules, and the
task-specific independent oracle. Only after test materialization does Verify read `operator.py`
for interface and route audit. Generic driver mechanics and the task-specific independent oracle
live in the same stable test file.

The oracle-before-candidate rule prohibits expected values derived from candidate output, candidate
helpers, candidate constants, printed self-PASS, smoke observations, or implementation
intermediates. Review the generated oracle against every brief acceptance criterion independently.
A local candidate fix leaves `test_operator.py` byte-identical. A brief change requires oracle
review and deliberate rebinding to the reissued brief; unchanged semantics never justify changing
expected output to match the candidate.

Embed the following creation-time constants directly in `test_operator.py`:

- `BRIEF_SHA256`: SHA256 of the complete `brief.md` bytes;
- `REQUESTED_BACKEND`: exactly the brief-selected execution backend;
- every required variant, requested supported scope, and explicit measurement terms.

Runtime hashes `brief.md` and compares the digest with `BRIEF_SHA256`. A mismatch is
`INVALID_VERIFY`. Runtime does not parse Markdown as serialized data; executable cases already
encode the reviewed request/brief semantics.

Establish fixed known-answer oracle vectors and negative comparator controls before the first
candidate import and after every test change. Known-answer expectations are literal values derived
from the request/brief math. Negative controls must prove rejection of wrong values, wrong dtype,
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

The canonical per-variant command is exactly:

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
    --backend simulator \
    --variant tail
```

All of `--operator`, `--brief`, `--backend`, and `--variant` are required absolute path/identity
arguments after normalization. `--backend` must equal `REQUESTED_BACKEND`; mismatch is invalid
verification, never backend fallback. `--variant` selects exactly one brief variant. Run from an
arbitrary CWD outside the workspace, cache, profiler, capture, evaluation, and user-output
locations. All paths come from CLI arguments rather than CWD or sibling imports.

Each variant runs in a separate process with an external cache. Every process importing the
candidate uses `python -I -B`. Never iterate over variants or submissions in one Python process.
Preserve raw exit, raw stdout, and raw stderr for every process, including failures and missing
markers. Print raw process facts to the controlling session's stdout/stderr; no verdict is
authoritative without actual exit and output.

For intentional compile-only execution, explicit `--compile-only` replaces the ordinary
`PYASC_DRY_RUN` unset with `PYASC_DRY_RUN=1`. Compile-only is the only intentional dry-run and is
incompatible with `--measure`. No other invocation may inherit `PYASC_DRY_RUN`; never replace the
ordinary unset with `0`, an empty string, or `false`. Keep `PYASC_CACHE_DIR` explicit and report
cold/warm state.

`--measure` is permitted only with a complete explicit performance contract in the brief. No
performance measurement occurs by default. Resolve `PYASC_COMPILER` or `bisheng`, and
`PYASC_LINKER` or `ld.lld`, with `shutil.which`; print raw selection, resolved executable, version
probe output, and executable SHA256. Print any host `CC`/`CXX` actually used.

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
   declared empty/identity outputs, and has measurement `not_applicable`. Use an access-recording
   `Mapping`/tensor-storage wrapper plus zero-device-task observation to verify no tensor access;
   distinguish the host mapping lookup needed to return supplied outputs from tensor storage
   access. Never create a positive grid or dummy launch for an empty no-op.
8. **Guards and boundaries:** allocate 64 bytes per side for every mutable output, including new,
   in-place, and accumulated outputs. Derive elements per side as
   `ceil(64 / sizeof(actual output dtype))`, fill fixed sentinels, and compare both guards
   bit-for-bit after every launch. Pass each `new_output` payload view in `inputs` under the output
   name and require returned identity. Guards do not prove input-read safety; check true logical
   extents and no-access regions separately.

The combined independent input, independent reference, complete output, dtype, shape,
special-value, guard, mutable restore, zero-launch, and measurement timeline checks are mandatory
when applicable to the brief.

## 7. Launch, mutable restore, and measurement timeline

For each variant, the test performs the following sequence:

1. Validate CLI paths, stale brief hash, requested backend, variant, installed capabilities, and
   known-answer/negative controls. Run backend preflight without fallback. A missing required
   capability produces exit 3 before candidate execution.
2. Generate independent inputs/reference, allocate all outputs and guards, and snapshot every
   mutable tensor's declared initial storage plus every guard. Snapshot read-only storage when
   forbidden mutation must be detected. Print initial hashes.
3. For intentional compile-only execution, use a fresh external cache and real compiler memory
   metadata. Require bit-identical full storage of every mutable output after dry run, not merely
   unchanged guards. Compile-only creates no runtime correctness claim.
4. Before every warmup, correctness, or measured launch, including the first, restore every mutable
   tensor to the declared initial value in the same supplied storage. Restore reused output
   initialization as well. Snapshot/restore and restoration synchronization occur outside the
   measured interval.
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
10. Print per-criterion outcomes, first divergence, raw simulator ticks or NPU profiler records,
    actual selectors, synchronization facts, restore evidence, and noise disposition to
    stdout/stderr. Candidate-reported metrics are never authority.

A Verify-owned collector defect is measurement failure and can invalidate verification. Missing
measurement capability after independent correctness is measurement unavailable. Neither condition
erases independently established correctness. Simulator and NPU samples are never mixed,
converted, aggregated, or compared. Simulator ticks are never hardware latency; NPU task time is
not automatically whole-application wall time.

## 8. Top-level exception ownership

One top-level main alone owns process exits and terminal markers. No helper, oracle, import routine,
or ordinary return terminates the process without main producing exactly one test-owned terminal
outcome.

Candidate module import and candidate launch exceptions, including `SyntaxError`, `NameError`, and
`SystemExit`, are candidate failure with exit 1 when the verifier is otherwise valid. Catch candidate
`BaseException` only around candidate import/launch, restore fds in `finally`, and attribute the
original candidate exception without swallowing the diagnostic. Candidate `os._exit(0)` cannot PASS
because no test-owned terminal marker exists.

Every other test, driver, or oracle exception is `INVALID_VERIFY` with exit 2. Argument parser
failures, stale brief checks, broken known-answer controls, capture mechanics failures, unexpected
comparison failures, and source-binding failures are not candidate defects. The controlling Verify
session also treats an unmarked internal test exit 1, any exit/marker mismatch, and exit 0 without
an exact PASS marker as invalid verification with exit 2.

## 9. Terminal protocol

| Exit | Marker | Rule |
|---:|---|---|
| 0 | `VERIFY_VARIANT_PASS` | Supported requested-scope PASS only |
| 1 | `VERIFY_CANDIDATE_FAIL` | Candidate/contract failure established by valid Verify; no publication |
| 2 | `INVALID_VERIFY` | Invalid verifier/oracle/command/stale brief/procedure; no candidate backtrack or publication |
| 3 | `NOT_RUN` | Required backend/environment did not run; no fallback or publication |
| 4 | `MEASUREMENT_UNSATISFIED` | Correctness established but requested measurement unavailable, failed, or inconclusive; exit 4 never publishes |
| 5 | `VALIDATION_ONLY` | Explicit limited evidence; never supported PASS or publication |

Every terminal marker is the final test-owned stdout line and includes variant, backend,
`scope=correctness|compile_only|performance|validation_only`, brief hash, operator hash, and test
hash. Use exact fields `BRIEF_SHA256=<64-lowercase-hex>`,
`tested_operator_sha256=<64-lowercase-hex>`, and `tested_test_sha256=<64-lowercase-hex>`; supported
PASS additionally requires the expected supported scope and the controlling session's single tested
source and test hashes.

PASS requires both process exit 0 and the exact final `VERIFY_VARIANT_PASS` marker. Missing or
mismatched markers are invalid verification, including exit 0 without exact PASS, exit 1 without
`VERIFY_CANDIDATE_FAIL`, an unsupported scope, wrong backend/variant, wrong brief hash, or wrong
operator hash. Candidate-printed markers and zero exit from `os._exit(0)` never satisfy the
protocol.

After measurement exit 4, any explicitly permitted correctness-only delivery requires a separate
fresh correctness-scope full suite with exit 0 and matching PASS markers. Never publish directly
from exit 4.

## 10. Controlling-suite hash binding and validity

The controlling Verify session preserves every raw exit/stdout/stderr stream and applies the
terminal protocol mechanically. Hash `test_operator.py` before every process and include
`tested_test_sha256` in each controlled terminal marker. The first variant with a supported PASS
fixes `tested_operator_sha256` and `tested_test_sha256`; every later supported PASS marker/run must
print both tested hashes and actually read byte-identical source and test bytes. Every other variant
must use those same bytes. Any source change between variants invalidates the whole suite with exit
2 and requires fresh full Verify. Any test edit after any variant result invalidates the whole
suite and requires a fresh full suite. No mixed-suite publication is permitted.

Only after all variants pass, run and finish the route/source audit. Record
`audited_operator_sha256` and `audited_test_sha256` from the bytes the audit actually reads and
require them to equal `tested_operator_sha256` and `tested_test_sha256`. An audit/source/test
mismatch is invalid verification. Never combine variants, audit results, or publication bytes from
different candidate or test hashes.

Immediately before publication, rehash temp `operator.py` and `test_operator.py` and require
`tested_operator_sha256` and `tested_test_sha256`. Publication uses the tested-hash sibling-temp
protocol in the Verify SKILL. Any non-PASS outcome, unsupported marker, missing raw process result,
audit failure, source mismatch, or test mismatch leaves user output unchanged.

Invalid verification changes no candidate or brief bytes. Correct only the Verify-owned procedure
and rerun. Valid candidate failure can return to Implement; a structural brief contradiction can
return to Design. Measurement limitations never justify speculative candidate edits.
