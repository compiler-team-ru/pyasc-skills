# Verify reference: simulator execution and tick mechanics

This reference contains only simulator mechanics for the installed `Backend.Model` API. It is
subordinate to the [canonical driver/oracle recipe](harness.md), the Verify SKILL outcome/backend
matrix, and canonical STATE. It does not define a candidate entrypoint, candidate variant
selection, candidate-owned measurement, authoritative RESULT, or a second routing protocol.
Human-facing prose calls this backend **simulator**; `Backend.Model` is only the installed API
enum.

## 1. Preflight and execution identity

Use the user's configured installation without installing packages or modifying CANN. Apply the
canonical environment scrub and preserve outer/effective environment records. Select only the
brief/STATE requested profile and simulator backend; an explicit unavailable simulator is
`environment_failed` without fallback to NPU or another profile.

Probe and record from the actual installation:

- Python/executable, installed `pyasc-dev` or `pyasc` distribution/version and module paths;
- the brief-selected host backend/version and tensor residency independently (Torch is not a
  universal requirement), CANN/runtime/simulator versions, compiler/linker, and cache identity;
- `asctile.set_platform(asctile.Backend.Model, selected_platform)` success,
  `rt.is_model() is True`, the runtime-reported SoC/profile, and the architecture returned by
  `asc.runtime.config.platform_to_arch` for that profile;
- active-profile capacities from `get_platform_info`/`Launcher.check_memory_overflow`, rather
  than treating one profile's constants as universal;
- positive `Launcher.get_core_num()` where launch derivation requires it, without baking that
  runtime value into operator source;
- installed `rt.synchronize` and `rt.current_tick` callables and the required output-capture and
  tensor-storage mechanisms;
- requested/effective backend, device profile, compilation architecture, host backend, tensor
  residency, nullable device ID, validation limitation, and arbitrary actual CWD.

A failed required capability produces environment evidence and `environment_failed` before an
authoritative candidate result. Record the first missing dependency/configuration and a minimal
user-actionable remedy. Resume only through canonical STATE after explicit remediation; restore
the exact previous route and re-evaluate execution/comparability identity without changing the
backend.

## 2. Compile-only mechanics

When the brief requests compile-only or the compile phase of a runtime verification:

1. Create a fresh explicit `PYASC_CACHE_DIR` and invoke the canonical driver with intentional
   `PYASC_DRY_RUN=1`; all other gated variables follow the harness.
2. Exercise the actual candidate JIT path only through the keyword-only `launch` boundary.
   Require real compilation and compiler-reported memory metadata, and pass
   `Launcher.check_memory_overflow` against the queried active profile.
3. Snapshot the entire storage of every mutable output before the dry run and require
   bit-identical full storage afterward, including both guards and payload. A guard-only check is
   insufficient.
4. Save cache artifacts, compiler/linker identities, memory consumption/capacities, logs, exit
   status, and source/candidate hashes in run evidence.

Compile-only pass establishes compilation, not runtime execution, numerical correctness,
simulator ticks, NPU support, or performance. If no runtime is available, only the brief's
pre-authorized compile-only limited outcome can be delivered; otherwise the result is
`environment_failed`.

## 3. Runtime warmup and correctness

For each brief variant, use a separate canonical process/run directory and generate inputs once
from the independent brief contract. The Verify-generated driver allocates and snapshots every
mutable tensor and every mutable-output guard as specified by the harness.

For warmup and every repeated launch:

1. Restore every mutable tensor to the declared initial state before the launch and outside any
   measured interval; perform any restoration synchronization outside that interval.
2. Synchronize with `rt.synchronize()`, invoke the complete candidate `launch`, and synchronize
   again. Do not call a JIT kernel directly from the driver.
3. Outside any measured interval, capture all semantic outputs and guarded storage, then check
   exact dtype/shape/values, special values/determinism, mutability/aliasing, and every guard
   against the independent single-launch oracle. Check each result before restoring for the next
   launch.

A zero-launch no-op instead records zero JIT tasks and no tensor storage access, returns the
exact declared output, and marks measurement `not_applicable`. Empty-domain identity math is not
forced into that no-op rule.

Only a variant whose warmup and all required repeated correctness checks pass is eligible for a
measurement summary. Candidate self-PASS or candidate-reported ticks are ignored as authority;
candidate-owned authoritative measurement is `invalid_submission`.

## 4. Task-contract counts and simulator tick interval

Warmup count, measured sample count, independent process repeats, cache policy, statistic,
dispersion/noise estimator, retry policy, tie rule, and any promotion rule belong to the brief's
measurement/performance contract. If Design labels one as `default` or `agent_decision`, retain
its task-local provenance and rationale in evidence. Such a label does not create a universal
simulator default and must not be copied to another task. This reference supplies no universal
performance, sample-count, noise, tie, or promotion number.

For each brief-declared measured whole launch, the Verify-generated driver performs this exact
mechanical interval:

```python
rt.synchronize()                 # restoration is already complete and checked
start = rt.current_tick()        # driver read, never a candidate value
result = candidate.launch(inputs=inputs, config=effective_config, variant=variant)
rt.synchronize()
end = rt.current_tick()          # driver read
```

The driver records raw `start`, `end`, and `delta = end - start`, the actual launch sequence,
variant/shape/dtype bindings, process/run ID, cache state, and synchronization facts. It treats a
missing tick source or collector/export error as measurement unavailable/failed according to the
first established cause. A nonpositive or otherwise invalid sample follows the brief's validity
and inconclusive rule; it never substitutes a candidate tick or a fabricated positive value.

After `end`, outside the measured interval, the driver captures and checks every output and guard
before restoration, then writes the raw tick record. A candidate launch exception is
`execution=failed`, not measurement noise. An incorrect measured output is `correctness=fail`
and invalidates the performance result. A valid launch/output with noisy ticks keeps
`correctness=pass` and follows the measurement matrix.

The interval surrounds the **complete synchronized launcher path** for the one `launch`, including
all of its kernels/phases, not proven compute-only cycles. If the brief requires a named subset
of device tasks, use only an actually probed installed mechanism that selects exactly that set;
otherwise record the requested measurement as unavailable or a verification/contract limitation.
Never silently turn whole-launch ticks into per-kernel time or select the first kernel.

## 5. Repetition, host contention, and inconclusive measurement

Run exactly the brief's process/cache/repeat model and preserve every raw set, not only a median.
Apply its statistic and dispersion/reproducibility rule without averaging away deviations,
selectively discarding samples, or silently retrying.

Host contention, simulator scheduling effects, and other valid environment variability that make
the task's dispersion or repeatability rule fail produce `measurement=inconclusive`, not a
candidate defect. Preserve `correctness=pass` when independent output checks passed. While the
task retry policy permits, publish `verify_retry/verify` with exact
`resume_state.operation=measurement`, unchanged candidate and brief revision. After exhaustion,
mandatory performance stops; a correctness-limited delivery is allowed only when the original
task explicitly permits it and names the performance limitation. Neither path emits
`delivered/scope=performance` without comparable measured evidence.

A simulator-specific controlled observation or workaround is evidence about the recorded
simulator/profile only. It is not automatically a candidate defect, an NPU fact, or a global
correctness/performance law. Distinguish such an observation from candidate-caused wrong output
through the independent oracle and minimal reproduction.

### Controlled tile=1/grid>1 observation and grid=1 workaround

V9's preserved `vector-tile-1` triage is a **controlled observation**, not a general platform law:
for its fp16 grid-stride UB add on the recorded Ascend950PR_9599 `Backend.Model` context,
`tile=1` with `grid>1` left one output sentinel unwritten in the N=2/grid=2 and N=3/grid=3 cases.
The same source with **grid=1** was exact for N=1/2/3, and tile=2/grid=2 was a correct multi-block
control. The **proven grid=1 workaround** for that observed structure keeps the grid-stride loop,
so one block covers all tiles without dropping outputs; record actual grid and per-output/guard
evidence rather than merely asserting the cap.

This observation is bound to its recorded simulator/profile/source and is **not a global law and
not an NPU fact**. Do not impose tile=1/grid=1 on unrelated operators or call NPU supported from
it. The simulator limitation is not by itself a candidate defect: first preserve the independent
oracle, sentinel evidence, controls, and minimal reproduction, then distinguish candidate indexing
from the recorded backend behavior. If the workaround is used, validate its complete coverage and
any requested measurement separately; the historical measurement-noise outcome remains local to
that task and supplies no threshold or PASS here. Task-6's fresh controlled reduction and exact
artifact identities are indexed in EVAL `route-boundary-cases.md`. The fresh Task-6 reduction
again observed unwritten sentinels at tile=1/grid>1 and exact grid=1/tile=2 controls; its N=3/grid=3
case left indices 1 and 2 unwritten rather than copying V9's single-index pattern. That difference
reinforces why neither the number nor location of lost stores is a universal rule.

## 6. Evidence and interpretation

The driver writes raw tick/process/output/guard records and a hash-bound manifest under the
current immutable run directory. Verify separately authors the scoped RESULT. Preserve candidate
hashes before and after, all source/environment/recipe identities, and every failed or
inconclusive invocation. Generated driver/oracle hashes stay in run-integrity evidence and out
of the verification fingerprint.

- Simulator ticks are **never hardware latency**; never convert them to nanoseconds,
  microseconds, milliseconds, or NPU task time.
- Simulator and NPU samples/medians/scopes are never compared, converted, mixed, or aggregated.
- A simulator-relative performance limitation is explicit and does not establish hardware
  performance or NPU support.
- Only correct, contract-comparable repetitions supply a measured performance summary. Correctness
  itself never depends on ticks or reproducibility thresholds.
- A Verify-owned driver/oracle/tick procedure error routes `verify_retry`; candidate route
  substitution, authoritative candidate measurement, or tampering routes `invalid_submission`.
  Neither rule creates a second STATE routing authority.
