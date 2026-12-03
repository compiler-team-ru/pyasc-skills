# Verify reference: canonical per-run driver and oracle recipe

This is the **Verify-owned** executable recipe shared by Implement smoke and authoritative
Verify. It defines the candidate boundary, configuration merge, generic oracle, driver
execution, environment gate, measurement ownership, and evidence identity. It is not part of a
candidate and contains no IR, MLIR, or AscendC debugging workflow. Backend-specific selection,
synchronization, output capture, and metric mechanics remain in the selected backend reference.

## 1. Candidate artifact and launch boundary

A submission is exactly `operator.py + CONFIG.json` plus its brief/content identity.
`operator.py` is one self-contained module with one or more `@asctile.jit` kernels/helpers, no
sibling candidate imports, and no protocol-facing `main`, candidate CLI, standard script guard,
input generator, oracle, measurement loop, or reporting protocol. It never reads or writes
`STATE.json` or `RESULT.md`. Task, brief, run, report, counter, cache, root, and protocol
bookkeeping never enters the module.

The driver imports and calls exactly this keyword-only boundary:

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
under each `new_output` name. `config` is the full effective mapping for `variant`, not a partial
override. The return is a mapping of all semantic outputs under their brief names, including
every mutated or in-place output. For every declared `new_output`, the Verify-generated driver
allocates guarded storage for every declared `new_output` (64 bytes per side, with element count
from the actual output dtype) and passes the payload view in `inputs` under that output name.
Candidate `launch` fills and returns exactly those supplied output tensors under the same names.
Candidate-owned replacement or new-output allocation is a contract defect. Existing
in-place/accumulated inputs are restored, not replaced. Guard configuration and evidence are
Verify-owned and do not enter candidate `CONFIG.json` or bookkeeping. Zero-launch outputs still
have their exact declared empty storage; returning the supplied mapping entry does not require
storage access. Multi-kernel, multi-launch, multi-output, in-place/accumulate, and zero-launch
no-op operators all use this one contract. A zero-launch branch returns its required outputs
without deriving a positive grid, launching a dummy kernel, or accessing tensor storage.

Every JIT launch is only inside `launch`. **No direct JIT launch** in a helper, module
initialization, driver, oracle, or other entrypoint is valid. The driver may call `launch` more
than once for warmup/repetition, but it cannot reach around that boundary to invoke a kernel.
Multi-kernel and multi-output structure never restores a candidate-owned harness.

## 2. Installed imports and execution-context separation

Probe the actual installed package before relying on an API. The canonical import recipe is:

```python
from asc.experimental import asctile
from asc.lib import runtime as rt
from asc.runtime.config import platform_to_arch
from asc.runtime.launcher import Launcher, get_platform_info
```

Use `asctile.Backend`, `asctile.Platform`, and `asctile.set_platform` for backend/platform
selection. The installed `asctile.set_platform` is a wrapper, not an alias that should be
replaced with an unqualified or differently imported setter. The installed qualified symbol is
`asc.runtime.config.platform_to_arch`; the import above binds `platform_to_arch(...)` from that
module to derive the compilation architecture from the selected profile. `Launcher`,
`get_platform_info`, and `rt` come only from the installed paths above. Probe additional
profiling, synchronization, residency-transfer, or protocol imports from that same installation
and record their module paths and identities in run evidence.

Treat these as independent facts:

- execution backend: `asctile.Backend.Model` for simulator or `asctile.Backend.NPU` for NPU;
- device profile: an `asctile.Platform` member, with `platform_to_arch` supplying architecture;
- host backend: the brief-selected host library and its installed version;
- tensor residency: for example CPU or device tensors, established independently of the host
  library name and recorded separately;
- nullable device ID, explicit/requested selection, availability, and validation limitation.

Import a host backend only when selected by the brief. Torch is one supported host backend, not
a universal activation condition. `torch_npu` is **not universally required**: probe and import
it only when the selected installed NPU host integration actually requires it. Do not substitute
a host backend, tensor residency, device profile, or explicit execution backend to make a run
pass. Apply the Verify SKILL backend matrix: an explicit unavailable backend is
`environment_failed` without fallback, and an available-but-unvalidated NPU is validation-only,
not supported PASS.

Preflight records Python/interpreter, installed distribution and module paths, host backend,
CANN/runtime/backend versions, actual compiler/linker, requested/effective execution facts, and
active-profile queried capacities. Profile constants from applied route references are not
universal literal gates. No package installation or CANN modification is part of this recipe.

## 3. `CONFIG.json` and exact effective merge

The configuration file has this envelope and no `tuning_surface` in Patch 2; that field is
absent until the separate Tune patch:

```json
{
  "values": {
    "shared": {"example_key": 1},
    "variants": {"example_variant": {"example_key": 2}}
  }
}
```

`shared` and every variant override are JSON objects. Every brief variant has an override object,
possibly empty. The driver rejects missing/unknown variant names, non-object values, duplicate
JSON keys, non-finite numbers, and a config-only variant not declared by the brief. It computes
the effective configuration exactly as follows:

1. deep copy `values.shared`;
2. apply one top-level update from `values.variants[variant]`;
3. replace lists, scalars, nulls, and nested objects at an overridden top-level key wholly;
   lists/scalars are replaced, **not concatenated**, and there is no recursive merge;
4. preserve shared keys that the variant does not override, without mutating the loaded shared or
   override objects.

The driver saves both the source `CONFIG.json` hash and this full effective mapping in run
evidence, then calls `launch(inputs=..., config=effective_config, variant=...)`. The candidate
does not repeat this merge. `code_sha256` and `config_sha256` are separate source byte hashes.
Submission identity uses the canonical STATE formula; generated files and other bookkeeping
never enter `operator.py`, code/config hashes, or `submission.id`.

## 4. Per-run immutable driver and independent oracle

For every process invocation, generate a new `verify_driver.py` and `verify_oracle.py` from this
one recipe into that invocation's immutable run directory. The Verify-generated driver performs
the mechanical launch/capture steps; the oracle independently regenerates expected outputs from
`request.md` and the machine-readable brief contract, never from candidate intermediate values,
printed self-PASS, or a prior candidate result. Neither source imports the candidate as an oracle
helper, is a sibling candidate module, or edits `operator.py`, `CONFIG.json`, or `brief.md`.

Use exclusive creation, flush/fsync, read-only permissions after materialization, and no
overwrite. Record both source hashes and the canonical recipe hash in the run manifest. Sources
are generated before execution and remain immutable afterward. A noncanonical Verify
driver/oracle/procedure defect invalidates only that verification attempt and follows
`verify_retry`/triage; it never causes an Implement edit.

The driver resolves the submission at runtime and imports its `operator.py` with `importlib`
under `pyasc_submission_<hash-prefix>`, where the prefix is the first 16 lowercase hexadecimal
characters of canonical `submission.id`. It is not `operator` and must never insert that name
into `sys.modules`, so stdlib `operator` remains unshadowed. Use
`spec_from_file_location`/`module_from_spec` with the CLI-supplied file path and register only
the unique generated name before execution. Do not add the submission root to `sys.path`;
`python -I` and the unique import make accidental sibling imports visible as failures. A
submission with unchanged content has the same module name across roots, while separate
processes prevent cross-submission module/cache reuse.

Every submission/variant executes in a **separate process**. Do not iterate over variants,
submissions, or paired roots in one Python process. Compile-only/dry-run and runtime invocations
also follow the backend/brief process model, and each process receives its own immutable run
directory and truthful cache-warm record. No absolute paths, submission roots, task roots,
output roots, cache directories, usernames, or CWDs are embedded in hashed driver source or
hashed oracle source: every such path is supplied through arguments or derived from those
arguments at runtime. Hashed sources therefore remain identical when the same recipe and
verification contract are materialized at another root.

## 5. Exact CLI and deterministic environment gate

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

`--brief`, `--submission-root`, and `--output` are required absolute paths after normalization.
`--output` names the current immutable process run directory, not a shared parent. `--variant`
is required and selects exactly one brief variant; an unknown variant exits nonzero with no
correctness/measurement result. The requested backend is never silently changed. The driver
writes only run evidence. Verify authors RESULT separately from validated run evidence,
including in `--mode verify`; smoke has no authoritative verdict.

Before the canonical invocation, the controlling stage records the complete outer environment
as canonical JSON in the process run directory. The driver records the complete effective child
environment it actually receives, plus the exact executable argument list and actual CWD,
before importing `asc` or a host backend. These `outer_environment.json` and
`effective_environment.json` records make the scrub auditable. Values irrelevant to identity
stay in evidence, not fingerprints.

For an ordinary runtime invocation, unset every listed variable in the process environment,
including `PYASC_DRY_RUN`:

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
  PYASC_CACHE_DIR="$cache" \
  python -I <run_dir>/verify_driver.py \
    --brief /absolute/path/brief.md \
    --submission-root /absolute/path/to/submission \
    --output /absolute/path/to/run_dir \
    --mode smoke|verify \
    --backend simulator|npu \
    --variant <brief-variant-name>
```

For intentional dry-run compilation only, use the same gate but replace `-u PYASC_DRY_RUN` with
`PYASC_DRY_RUN=1`. No other invocation may inherit that variable. Do not replace an unset with
`0`, an empty string, or `false`: several installed switches are truthy by presence. Keep
`PYASC_CACHE_DIR` explicit and record its path and cold/warm state. Do not silently enable
interpreter, autotune, IR/autotune printing, dump behavior, or arbitrary `PYTHONPATH` imports.

The environment fingerprint includes selected compiler/linker identity. Following installed
defaults, resolve `PYASC_COMPILER` or `bisheng`, and `PYASC_LINKER` or `ld.lld`, with
`shutil.which`; record raw selection, resolved executable, version probe output, and executable
SHA256. Record any host `CC`/`CXX` actually used in the same way. The
`environment_fingerprint` contains canonical identity-relevant runtime/toolchain facts,
including compiler/linker identity, Python/package/CANN identities, backend, profile, arch,
host backend, and tensor residency. It excludes CWD, cache path, PID, timestamps, run IDs, and
other bookkeeping. Preserve both outer and effective environment records whether preflight
succeeds or fails.

## 6. Generic brief-derived input and oracle contract

Parse exactly one fenced JSON object whose top-level key is `contract`. Reject malformed JSON,
duplicate JSON keys, non-finite numbers, missing fields, inconsistent prose/contract identities,
and a brief hash/revision mismatch. Resolve the selected variant's shape/dtype/scalar bindings
before constructing storage. Verify, through its generated driver/oracle rather than the
candidate, owns all of the following:

1. **Inputs:** independently generate every input from explicit brief values or the
   deterministic seed, generator, draw order, storage dtype, cast rule, and input domain.
   Generate the declared inputs exactly once per variant and save their values and hashes. Never
   consume a candidate-generated input or reference file as authority.
2. **Reference:** compute the independent reference from the original request plus brief
   semantics/reference fields. Use each output's specified evaluation precision, evaluation
   order, intermediate casts, rounding/overflow rule, and final cast for each variant. There is
   **no universal fp32** reference, tolerance, or output cast. For in-place/accumulate, compute
   **single-launch semantics** from the declared initial tensors; never evolve the expected
   value across warmup or measured repetitions.
3. **Complete output mapping:** require exactly the declared semantic output set and capture
   every semantic output independently, including fused auxiliary outputs and all mutated
   tensors. Never collapse multiple outputs to the first tuple item, ignore a mutated input, or
   infer an output from candidate convenience values.
4. **Exact representation:** compare exact dtype, rank, logical shape, layout/aliasing, and
   values for every output. Use the **actual output dtype** for storage/guard calculations and
   require it to equal the brief binding. Exact integer and boolean outputs use their exact
   value/bit representation without converting them to floating point or dropping the dtype
   check. Numeric closeness cannot repair a wrong dtype or shape.
5. **Zero extents:** distinguish an empty output/no-op from empty-domain math with a nonempty
   identity result. A declared zero-launch no-op performs no JIT task and no tensor storage
   access, returns exact declared empty/identity outputs, and has measurement
   `not_applicable`. Do not fabricate a positive grid, nonempty value comparison, or metric.
   Other zero-extent semantics follow the brief's actual reference and measurement status.
6. **Special values:** enforce the brief's per-output NaN, Inf/infinity, signed-zero, and input
   generation policies. Apply `nan_equal`, infinity sign, and signed-zero bit-pattern rules
   explicitly; do not let a library comparison default silently replace them. Exact/bitwise
   comparison includes the required representation, while approved tolerance comparison applies
   only to the values and variants named by the brief.
7. **Determinism:** apply the brief's execution/order/determinism rule, including duplicate
   index and reduction-order semantics. When bitwise repeatability is required, compare all
   required repeated outputs bit-for-bit; where the brief permits reordering, use its declared
   comparison instead. The driver does not impose bitwise determinism on a task that does not
   request it and does not average away a required mismatch.
8. **Guards and boundaries:** the Verify-generated driver allocates **64 bytes per side** for
   every mutable output, including new, in-place, and accumulated outputs. For `new_output`, pass
   the guarded allocation's payload view in `inputs` under the output name and require the
   candidate to return that same supplied tensor. Derive elements per side as
   `ceil(64 / sizeof(actual output dtype))` for that variant, record the resulting element count
   and allocated byte count, fill both guards with fixed sentinels, and compare them bit-for-bit
   after every launch. Guard settings, sentinels, snapshots, and evidence are Verify-owned and do
   not enter candidate `CONFIG.json` or candidate bookkeeping. Preserve logical extents/no-access
   regions separately; guards do not prove input-read safety. Dry run requires the entire storage
   of every mutable output to remain bit-identical, not merely its guards.

## 7. Driver execution, repeated launch, and measurement timeline

The generated driver performs these steps for its one variant:

1. Parse and validate the original request/brief contract, submission files, selected execution,
   and effective configuration. Audit candidate source before execution for the exact launch
   boundary, complete semantic outputs, JIT-launch confinement, and absence of candidate-owned
   authoritative measurement or RESULT/STATE behavior. The candidate must contain no
   `asctile.set_platform`, environment mutation (including `os.environ` writes), or backend
   selection inside `operator.py`; these are driver-owned execution decisions. Also reject
   candidate-owned replacement/allocation for a declared `new_output`.
2. Select the requested installed backend/profile without fallback. Run intentional compile-only
   when requested with a fresh cache, real compiler memory metadata, and full mutable-storage
   preservation. Compile-only evidence has no runtime correctness claim.
3. Generate inputs once, construct the independent single-launch reference, allocate all
   outputs/guards, and snapshot every mutable tensor's declared initial storage plus every guard.
   Also snapshot read-only storage when needed to prove forbidden mutation. Save initial hashes.
4. Before every warmup/correctness/measured launch, including the first, establish or restore
   **every mutable tensor** to its declared initial value. Snapshot/restore and any resulting
   synchronization occur **outside the measured interval**. Reused new-output storage is also
   restored to its declared initialization; no prior output can become an unintended input.
5. Execute only through `launch` using the selected backend's synchronization and capture rules.
   The `inputs` mapping includes named runtime inputs and every driver-supplied `new_output`
   target. Validate exactly the declared output mapping and require every returned new output to
   be the identical supplied tensor, not a replacement. The driver rechecks the effective
   backend/profile after every launch and rejects drift or candidate environment spoofing before
   accepting evidence. The Verify-generated driver, not the candidate, invokes launch and reads
   simulator ticks or NPU profiler results.
6. For a warmup, synchronize and capture outputs, then run the complete oracle/dtype/shape/
   special-value/determinism/guard checks before any subsequent restoration. Do not collect a
   performance sample unless the brief explicitly designates that launch as measured.
7. For each measured launch, use this order:
   - finish and preserve the preceding launch's output/oracle/guard evidence;
   - restore every mutable tensor and perform any required pre-launch synchronization outside
     the interval;
   - begin only the brief-selected backend measurement interval, invoke the complete `launch`,
     perform the backend-required completion synchronization, and end the interval;
   - outside the interval, capture full outputs and the full guarded allocation, read/export the
     driver's raw tick/profiler record, and run correctness and guard checks **before
     restoration**.
   Check warmup and **every measured output** outside the measured interval. An incorrect
   measured output or changed guard is `correctness=fail`, not measurement noise; discard any
   performance result for that variant and preserve the failed sample. Candidate-caused launch
   failure is `execution=failed`, not a measurement-only outcome.
8. Only when all required correctness checks pass, reduce raw measurements using the brief's
   statistic, metric scope, task selection, aggregation, comparability, noise, and repeat rules.
   Host contention or excessive valid dispersion is `measurement=inconclusive`, not a candidate
   defect. A collector defect is `measurement=failed`; a missing measurement capability is
   `measurement=unavailable`; neither erases `correctness=pass`. If the collector defect makes
   the Verify procedure noncanonical or invalid, invalid verification dominates and no scoped
   delivery is permitted before a valid rerun. Only valid measurement-operation failures apply
   Verify's scoped outcome and retry/exhaustion matrix.
9. Save hash-bound inputs, initial snapshots, every returned/mutated output, guards, effective
   config, launch/process/cache facts, raw logs, raw tick/profiler records, actual selectors, and
   oracle comparisons. Any failure exits nonzero without a later PASS record. A failure in one
   variant cannot be presented as all-variant success.

The same envelope explicitly covers:

- **Multi-output:** capture and compare every semantic output independently, including fused
  auxiliary outputs; never collapse a result tuple to its first tensor.
- **Multi-launch / Multi-kernel:** preserve phase order and include every launch in whole-launch
  evidence and the requested metric scope; never silently inspect only the first kernel.
  Correctness covers intermediate dependencies where required by the brief.
- **In-place/accumulate:** return every mutated tensor under its output name. Existing
  in-place/accumulated inputs are restored, not replaced: restore the same driver-supplied
  storage before every launch outside the measured interval, use a single-launch oracle, and
  check each launch before restoring so repeated execution cannot turn accumulation into
  unnoticed drift.
- **Zero-launch:** retain runtime task and storage/no-access evidence and return exact declared
  outputs. Zero-launch outputs still have their exact declared empty storage, supplied by the
  driver under the declared output names where applicable, and measurement is `not_applicable`;
  source audit alone is insufficient.
- **Arbitrary CWD:** run from a CWD outside task, submission, and run directories. All paths come
  from normalized CLI arguments; imports, input/output capture, cache selection, profiling, and
  evidence writing must not depend on CWD or sibling imports.

For multi-launch cases, retain the actual launch sequence. For in-place and zero-launch cases,
retain runtime launch/task and storage/guard evidence. For arbitrary-CWD acceptance, record the
actual outer CWD as evidence but never as an identity input.

## 8. Hash-bound manifests and comparability

The run manifest separately binds brief/code/config/submission hashes, variant, execution,
`environment_fingerprint`, `verification_fingerprint`, effective CONFIG, complete outer/effective
environment records, inputs/outputs/guards, initial and per-launch snapshots, raw measurements,
actual profiler selectors, logs, and driver/oracle source hashes. Record candidate code/config
hashes before and after execution and prove them unchanged. Every evidence entry has a normalized
run-relative path, byte length, and SHA256; the manifest itself is exclusively created and never
overwritten.

The verification fingerprint covers the shared correctness suite identity, metric/scope,
warmup/sample/repeat/process/cache/synchronization contract, mutable-restore rule,
measurement/noise/tie rules, and canonical backend/harness recipe hashes. **Generated
driver/oracle source hashes do not enter** the verification fingerprint, environment
fingerprint, submission identity, or comparability identity; they remain per-run integrity
evidence. Run/trial IDs, timestamps, PIDs, submission roots, CWD, cache paths, and
incumbent/challenger roles are likewise excluded. Simulator and NPU metrics are never mixed,
converted, or aggregated. No protocol identifier is introduced.

Candidate self-PASS, candidate-reported ticks, candidate profiler output, and candidate timing
files are not authority and never enter a measurement manifest as observed driver facts.
Candidate-owned authoritative measurement, an embedded second harness, route substitution, or
candidate tampering is `invalid_submission`. A Verify-generated driver/oracle hash mismatch or
noncanonical procedure instead invalidates verification and routes `verify_retry`.

## 9. Smoke versus authoritative Verify

Implement smoke materializes this recipe only under `runs/smoke/<run_id>/` and uses
`--mode smoke`. It may diagnose compilation, output, guards, zero-launch behavior, backend
mechanics, and configuration, but its evidence is non-authoritative and produces no RESULT or
delivery state. Authoritative Verify materializes a fresh driver/oracle under `runs/<run_id>/`
and uses `--mode verify`; **authoritative Verify never executes a smoke driver as its
authoritative driver**, never reuses the smoke run directory, and never promotes smoke output
into a correctness or measurement verdict.

The two modes share this recipe and verification contract, not a mutable source instance,
process, cache assumption, or verdict. Their generated source hashes remain in their own
manifests. Candidate files are hash-checked before and after either mode and remain unchanged.
Implement publishes only its STATE candidate/report transition; Verify authors RESULT separately
in its own authoritative run and publishes `current_result` through the canonical STATE
transaction.

## 10. Failure and reporting discipline

- Any parse, import, environment, launch, oracle, guard, profiling, evidence, or write failure
  exits nonzero with its first reason and preserved log; never swallow exceptions or silently
  retry.
- Distinguish candidate compile/execution/correctness defects from Verify-owned measurement
  procedure failures and valid-but-inconclusive noise. Never use a measurement outcome to
  conceal a candidate launch/output failure or vice versa.
- A Verify-owned driver/oracle/procedure error is invalid verification or uncertain triage, not
  a candidate defect. Candidate tampering, route substitution, an illegal launch outside
  `launch`, missing semantic outputs, candidate-owned replacement/allocation of `new_output`,
  candidate environment/backend mutation, or candidate-owned authoritative measurement is a
  submission defect.
- A missing requested runtime/backend/host capability is an environment outcome, not silent
  fallback or false PASS. Available-but-unvalidated NPU is validation-only. NPU `not_run` is
  never PASS.
- Measurement follows only the brief and selected backend contract. Correctness is independent
  of measurement; compile-only has no runtime correctness claim, and zero-launch measurement is
  `not_applicable`.
- Preserve raw evidence and hashes. No generated driver, oracle, smoke run, or top-level
  convenience RESULT becomes a second routing authority.
