# Verify reference: provisional NPU execution and profiling

**Provisional:** this is the NPU procedure to validate against an actual installed device, not a
claim that NPU support has already been accepted. On the current evaluation host, NPU acceptance
is `not_run` and **never PASS**; no device, kernel execution, numerical correctness, profiler, or
hardware-performance result is inferred from this document. Re-probe every fact on the execution
host.

This reference is subordinate to the [canonical driver/oracle recipe](harness.md), Verify's
backend/outcome matrices, and canonical STATE. It supplies NPU preflight, residency,
synchronization, output-capture, and profiling mechanics only. It does not authorize a candidate
driver, candidate-owned measurement, fallback to simulator, Tune/autotune selection, or another
routing authority.

## 1. Availability, validation, and preflight

Apply the backend selection matrix before launch:

- An explicit NPU request selects only `asctile.Backend.NPU`. If NPU is unavailable, publish
  `environment_failed` without simulator fallback and preserve the exact canonical resume state.
- Available but unvalidated NPU permits only an explicitly marked `validation_only` run, not a
  supported PASS. Authoritative performance requires protocol acceptance. A separate user
  consent may permit a limited `scope=validation_only` outcome, but it remains explicitly
  unsupported and cannot satisfy supported correctness or performance delivery.
- With no explicit choice, unvalidated NPU is not a validated-backend default. When both backends
  are available and NPU is unvalidated, correctness uses simulator and performance follows the
  matrix's labelled simulator-relative limitation.
- NPU `not_run`, `execution=unavailable`, and a failed preflight are not `execution=pass` and
  cannot produce `delivered/scope=performance`.

Probe the installed package and actual host before authoritative execution. Record:

1. Python/executable, `pyasc-dev`/`pyasc`, `asc` module paths, CANN/runtime/driver/profiler
   versions, compiler/linker, and canonical outer/effective environments;
2. requested and effective `Backend.NPU`, `asctile.Platform` device profile,
   `platform_to_arch` result, nullable `device_id`, host backend, and tensor residency as separate
   facts;
3. actual device nodes/runtime discovery, the installed availability query such as
   `rt.is_available()`, current device/platform, `rt.is_model()` disposition, and the selected
   device ID actually passed to runtime/profiler;
4. the installed host integration and transfer APIs. Import `torch_npu` only if that selected
   integration requires it; its absence is not a universal failure for another host backend;
5. `asctile.set_platform(asctile.Backend.NPU, selected_platform)` success, active-profile
   capacities, compiler memory metadata/checks, required synchronization functions, and the
   installed `asc.lib.profiling` API;
6. profiling write location, raw-result preservation capability, task-time units/types, and the
   exact profiler package/source identities used to interpret them.

Do not install packages, modify CANN, substitute a device profile, or treat enum presence as
runtime availability. Any missing capability required by the brief is an environment or
validation limitation, never a candidate PASS or silent backend change.

## 2. Residency, launch, synchronization, and output capture

The Verify-generated driver establishes storage residency explicitly and records it for every
input, intermediate visible at the launch boundary, mutable tensor, and semantic output. Host
backend name alone does not prove device residency. Use only installed transfer APIs selected by
the brief, record source/destination device and storage identity, and never substitute host
computation for a required NPU phase.

Complete all setup **before entering the per-launch loop**; the later profiler section describes
API details and does not permit launching before profiler setup:

1. Generate inputs and construct the independent reference once from the brief. Establish
   residency and transfer inputs as required.
2. The Verify-generated driver allocates every declared `new_output` and passes its payload in
   `inputs` under the output name. Allocate **64-byte guards on both sides of every mutable
   output**, with element counts derived from that output's actual dtype. Candidate-owned
   replacement/new-output allocation is forbidden. Existing in-place/accumulated inputs retain
   their supplied storage. Zero-launch outputs still have exact declared empty storage.
3. Snapshot every mutable tensor in its actual resident storage, including every guard and reused
   output's declared initialization. Record initial hashes before any launch.
4. Create and configure the Verify-owned profiler described in §3, including its run-local raw
   output destination and requested metric types, before any warmup or measured launch.

For each warmup or measured launch:

1. Before every launch, restore all mutable tensors to those initial values and restore reused
   output initialization in the same supplied storage; do not replace it. Complete the restore
   and its device synchronization **outside the measured interval**.
2. Invoke only the candidate's keyword-only `launch`. Do not directly invoke a JIT kernel, call
   candidate-owned profiling, or use `asctile.autotune` as a correctness or measurement oracle.
3. Use the probed installed NPU synchronization operation to synchronize all work belonging to
   that launch on the selected device and to establish completion. Record the callable,
   device/stream context where exposed, and its placement before/after launch and profiling
   completion. A launch return or host mapping alone is not completion evidence.
4. Recheck the effective backend/profile after launch. Only after completion, perform output
   capture: copy/read every semantic output and the **full guarded allocation** from device
   storage using the installed transfer API. Include auxiliary outputs and all
   in-place/accumulated tensors, not only the first output. Capture/readback, oracle comparison,
   guard comparison, hashes, and any later restore are outside the measured interval.
5. Check warmup and every measured output before restoration. Require every returned `new_output`
   to be the identical supplied tensor. Exact dtype, shape, values, NaN/Inf/signed-zero policy,
   determinism, aliasing, and all guards follow the brief. A wrong measured output is
   `correctness=fail`, not profiler noise; a candidate-caused launch failure is `execution=failed`,
   not a measurement-only failure.

For a zero-launch no-op, record no NPU task and no tensor storage access and mark measurement
`not_applicable`; do not create a dummy NPU launch to obtain a duration.

## 3. Verify-owned Profiler and raw task-time evidence

Probe and import the installed profiling symbols explicitly, for example:

```python
from asc.lib.profiling import Profiler, ProfileType, ProfilingTask, task_time_median
```

`Profiler` is CANN-native and does not itself require Torch/`torch_npu`; the selected host
integration is still recorded independently. Create it with a run-local result path and retain
raw profiling output rather than allowing temporary cleanup to destroy evidence. Include task
time (`ProfileType.TASK_TIME`) and any additional metrics/profile types requested by the brief.
Record `device_id`, profiler start/stop, export status, raw directory, and every failure.

Use the profiler only around the brief-declared warmup/measured launch structure. Mutable restore,
input generation, output readback, oracle/guard checks, and evidence serialization remain outside
that profiled/measured region. After export, the driver reads `profiler.last_result` itself and
binds its `run_id` plus every raw `ProfilingTask` record (`id`, `name`, `type`, `duration`) to the
launch and output evidence. Save unaggregated records before computing any statistic.

Candidate-reported durations, candidate-created profiler files, printed self-PASS, and Autotuner
selection/cache results are not authority. A missing profiler capability is
`measurement=unavailable`; a Verify-owned collector/export/aggregation defect is
`measurement=failed` and invalid verification. Valid samples that fail the brief's noise or
repeatability rule, including host contention, are `measurement=inconclusive`; none erases an
independently established `correctness=pass`.

Installed `task_time_median` filters AI Core task durations and its `name=None` behavior chooses
the first AI-task name as the filter. **Default first-kernel median is forbidden.** Never call
`task_time_median(..., name=None)` for authoritative evidence and never describe that result as
whole-launch or multi-kernel time. Use an explicit source-derived name only when the brief's
scope selects that one task. Any `skip` value must exactly implement the brief's warmup structure
and be recorded; do not use it to discard inconvenient measured samples.

## 4. Source-derived kernel names and explicit metric scope

The driver **derives JIT kernel names from operator source** and installed JIT/profiler naming
behavior, not from candidate-supplied timing labels. Parse `operator.py` with AST, enumerate the
actual `@asctile.jit` functions and their call sites inside `launch`, and reconstruct the ordered
phase/call graph. Apply the probed installed naming rule to obtain expected JIT kernel names,
then reconcile those names with raw `ProfilingTask.name` values and launch order. Preserve this
mapping and any compiler-generated suffix/disambiguation in evidence. If the mapping is absent or
ambiguous, mark the measurement/verification invalid or inconclusive as appropriate; never guess
a name or take the first profiled task.

The brief's `performance.metric.scope` must explicitly select one of these forms:

### `whole_launch`

Select every applicable AI Core device task caused by the complete candidate `launch`, across all
kernels and repeated internal phases. Exclude tasks proven to belong to other processes/scopes,
but never drop an in-scope kernel merely because it is later, smaller, or has another name. Apply
the brief's declared **aggregation** (for example, per-launch aggregation followed by the
brief-selected statistic across launches) to raw records. Do not median-pool durations from
semantically different kernels unless the brief explicitly defines that aggregation.

### `named_task_set`

The brief names the stable phase/launch-group task set and its aggregation. The driver maps those
labels to the source-derived JIT names and actual profiler occurrences. Record the **actual
selectors**: selected task types, exact kernel-name set, phase/launch-group mapping, occurrence
selection, device ID, warmup treatment, per-launch aggregation, cross-launch statistic, and all
exclusions with reasons. The selected set and aggregation must match the brief exactly; an
unmatched or unexpectedly duplicated selector makes the evidence non-comparable rather than
silently reducing scope.

For both forms, retain raw records and the selector/aggregation implementation hash in run
integrity evidence. Record the explicit metric name, unit, scope, variants, and comparability
identity in the manifest and RESULT. NPU `task_time` is device task time in the installed
profiler's reported unit, not automatically host wall latency, end-to-end application time,
copy/allocation time, or simulator ticks. Do not convert or compare it with simulator ticks and
do not claim a whole-application measurement from a device-task-only scope.

## 5. Scoped evidence and validation boundary

Only correct output/guard evidence and comparable raw task records can produce
`measurement=measured`. Performance delivery additionally requires comparable measured evidence
for every required variant and the exact scope above. Invalid Verify procedures never reach scoped
delivery before a valid rerun. For valid measurement evidence, retryable inconclusive measurement
follows `verify_retry` with an exact measurement resume state; after the task policy, mandatory
performance stops and only an explicitly permitted correctness-only limited outcome may be
delivered. No noise, tie, retry, sample-count, or promotion number is supplied by this reference.

Until this NPU procedure has accepted evidence on the selected profile, all its actual runs are
validation-only. Even a numerically correct validation run is not a supported backend PASS and
cannot be relabelled authoritative NPU performance without protocol acceptance or the separate
limited validation-only consent described above. On the current evaluation host the NPU run
remains `not_run`; no PASS, measurement, current_result, or supported delivery may be fabricated
from simulator evidence.
