# Design reference: semantics, legal routes, and brief contract

This reference defines the semantic checklist, capability-driven route procedure,
structural synthesis rules, machine-readable brief, and targeted questions delegated by
`SKILL.md`. An operator name, a previous example, or a request to “validate” something
has no routing power.

For every question, brief handoff, revision, or resume, use the
[canonical STATE contract](../../asctile-verify-operator/references/state.md). This
reference defines brief content and Design producer outputs only; it is not another
lifecycle or report-precedence contract.

Installed facts mentioned here are provenance from `pyasc-dev`
`1.1.1.dev20261123081345` and Task-1 applied probes. Re-derive them when the installed
package or profile changes. A prior example is explanatory evidence only; an installed
argument/platform contradiction is the basis for infeasibility.

## 1. Semantic contract before routing

Record the following before considering a pipe:

1. Exact math, scalar values, reduction axes, `keep_dims`, broadcasting, layout and
   transpose meaning, output shapes, and every required variant.
2. Every input/output tensor and scalar, including all outputs of a fused operation.
   Record dtype, rank, logical shape, storage ownership, aliasing and whether each is
   read-only, newly allocated, mutated in place, or accumulated.
3. For mutation, initial values, duplicate-index behavior, initialization and ownership,
   the returned output mapping, and snapshot/restore requirements between launches.
4. Input generation: deterministic generator or explicit values, seed, draw order,
   casts, finite/NaN/Inf domain, signed integer bit patterns, and boolean values.
5. Independent reference math, evaluation order and precision, intermediate and output
   casts, rounding and overflow behavior. Derive per-output and per-variant comparison:
   exact/bitwise or task-approved tolerances. Include NaN/Inf, signed zero and
   determinism rules where relevant.
6. Logical extents, no-access regions, padding identities, partial tiles, guards and
   zero-extent behavior. Empty no-op semantics use a zero-launch branch with no memory
   access and measurement `not_applicable`; other empty-domain math follows its own
   identity/result semantics.
7. Requested device profile, execution backend, host backend and tensor residency as
   separate choices, plus correctness-only, compile-only, or performance intent.

If any user-owned item is missing and cannot be derived without changing meaning, use
the targeted-question procedure below. Do not fill the gap with a hardware choice.

## 2. Capability query

For each required semantic operation, inspect the installed package rather than memory:

- callable signature, required parameters, complete result tuple and output dtypes;
- accepted dtype/rank/location and scalar rules for the actual operation variant;
- supported GM/on-chip transfers, standalone versus fused data-movement behavior,
  atomic/gather/scatter semantics, and mutability mechanisms;
- reduction axis and whole-tensor differences, padding identity, multi-tile combine and
  architecture-dependent behavior;
- profile-specific UB/L1/L0A/L0B/L0C/BT capacities and compilation-architecture options;
- for a mechanism not proved by the installed front-end contract alone, whether the
  selected structure needs an early compile probe.

Record each result as `installed_query`, `applied_compile`, `historical_evidence`, or
`assumption`. `evidence_basis` is informational: prior evidence can raise or lower
confidence but cannot grant or deny permission to synthesize a brief. An absent example
never substitutes for an installed contradiction.

## 3. Route vocabulary and legal-route enumeration

The brief emits exactly one primary route for the whole operator structure:

| Route | Meaning |
|---|---|
| `vector` | All device compute and data transformation selected for the operator use Vector/UB mechanisms; no Cube pipe phase is used. |
| `cube` | Cube mechanisms perform the required contraction/accumulation and no Vector pipe phase is used. Output may use an installed-legal Cube-side path. |
| `cube_vector` | **any operator structure that uses both** Cube and Vector pipes, whether in one kernel or across multiple kernels/phases. It includes Cube→Vector, Vector→Cube, Cube→Vector→Cube, parallel/interleaved phases, epilogues, prologues, multi-tile combine and carried state. |

Route describes the synthesized structure, not just the mathematical name. A dense
contraction normally selects an installed Cube mechanism because that is the direct
capability. If **Cube is forbidden**, preserve that restriction and enumerate a
**Vector alternative** using legal UB multiply/reduce/data-movement phases. Assess its
dtype, rank, extent and determinism contracts; do not refuse merely because it is less
conventional or has no worked example. Record likely performance consequences only as
qualitative assumptions, never as a measured verdict.

Apply this procedure:

1. List semantic operations and mandatory/forbidden mechanisms. Keep user-mandated unit
   or API choices mandatory during feasibility analysis.
2. For each operation, enumerate installed-legal Vector and Cube implementations and
   their required transfers. Include exact-integer, boolean, multi-output, mutation and
   empty branches in the enumeration rather than routing only the main floating-point
   expression.
3. Combine operation choices into complete phase graphs. Discard only combinations with
   a recorded semantic or installed-contract contradiction. In particular, check every
   residency transition and intermediate, not merely each isolated math op.
4. Choose a complete legal graph. Use `cube_vector` whenever it uses both pipes, even if
   the Vector work is not an epilogue or the phases occupy different kernels. Keep a
   simpler legal Vector-only or Cube-only alternative in `route.alternatives` when it
   preserves all mandatory semantics.
5. If a candidate graph depends on uncertain lowering, retain that graph with its probe
   plan. If no candidate graph survives, do not publish `complete` and do not use a probe
   as a substitute for a graph: ask for any missing semantic fact and continue installed
   capability/alternative analysis. Report `infeasible` only when the discarded
   possibilities and mandatory user restrictions establish the installed contradiction.

### Mechanism vocabulary, not a registry

The following are capability families to query and compose, not selectable operator
recipes:

- elementwise arithmetic, casts, comparisons and boolean/bitwise operations;
- axis and whole-tensor reductions, identity padding, partial results and deterministic
  multi-tile combination;
- normalization and other fused operations with their complete multi-output tuples;
- gather, scatter, reindexing, transpose, atomic read-modify-write, in-place update and
  accumulation;
- GM↔UB, GM/L1/L0 operand paths, L0C output paths, Split/Join/unsplit transfers,
  on-chip intermediate reconstruction and carried state;
- single-kernel, multi-kernel, multi-phase and host-selected zero-launch branches.

A cast or operation that is legal on L0C does not create a Vector phase. Conversely,
moving a Cube result to UB for a UB operation does use both pipes and therefore selects
`cube_vector`, regardless of whether the operation is called a prologue, epilogue or
standalone phase.

## 4. Structural synthesis

The selected brief must make the following concrete without choosing final numeric
configuration:

- **Phase graph:** stable phase IDs, dependencies, operation/transfer mechanism, pipe,
  inputs/outputs, residency, launch grouping and architecture conditions. Every
  intermediate has a producer and consumer. Identify host-only branches separately from
  device phases.
- **Dataflow and residency:** every input, intermediate and output path, including all
  L0C output paths and any on-chip-only requirement. Name Split/Join/unsplit ownership
  and axis constraints where applicable.
- **Parallelism:** block/sub-block mapping, output ownership, partial-combine ownership,
  duplicate-index/atomic behavior, multi-kernel ordering and launch-derived grid source.
- **Tile family:** parameter names, ConstExpr/runtime classification, live-buffer set,
  symbolic capacity/alignment/divisibility constraints, and empty/partial-tile guards.
  Nested Cube M/N loops must exclude empty origins through actual logical limits or a guard
  around the entire sub-tile body before any load/accumulator work. Directed constraints cover
  `m_L1>base_m`, `n_L1>base_n`, partial first/last and empty trailing sub-tiles, grid>1, and
  outer/inner K>1. No final tile, unroll, or grid value.
- **Mutation:** initial snapshot source, accumulator initialization, writes and returned
  mapping for every mutable tensor. Specify restore outside measured intervals whenever
  repeated execution is requested.
- **Boundaries and numerics:** real extents and padding identities per phase, output
  guards for every mutable output, exact/tolerance comparisons, special values and
  determinism per variant.
- **Empty branches:** trigger condition, semantic outputs, no-access/no-launch behavior,
  reference/oracle treatment and `not_applicable` measurement where appropriate.

### Assumptions and early compile probes

Design does not compile. For each unresolved lowering/fusion/portability assumption,
add an `assumptions` item containing the fields below. An assumption may refine how an
installed-exposed mechanism lowers or transfers between profiles; it must never invent
an API, dtype, result tuple, location, or transfer that is rejected or absent from the
installed contract.

- `assumption_id`: stable identifier;
- `statement` and `why_needed`;
- `basis`: installed evidence and the precise remaining uncertainty;
- `early_compile_probe`: `hypothesis`, `minimal_case`, `controls`, `expected_pass`, and
  `expected_reject` observations;
- `on_reject`: a legal alternative structure or structural backtrack;
- `limitation`: what remains unproved even after compile (not runtime correctness,
  numerical accuracy, NPU execution, or performance).

A probe plan is required guidance for Implement, not a user permission ritual. An
installed front-end rejection of a mandatory request is already direct infeasibility
and does not need a probe.

## 5. Brief format and machine-readable `contract`

The brief is Markdown with ordinary identity/provenance explanations and exactly one
JSON object in a fenced `json` block. Its top-level key is `contract`. The JSON object
is the normative machine-readable source for downstream driver/oracle construction; the
prose must not contradict it.

Required top-level contract fields:

| Field | Required content |
|---|---|
| `task_id`, `brief_revision`, `status`, `next_stage` | Design identity and the ordinary Implement handoff. |
| `semantics` | Exact math, scalar rules, NaN/Inf policy, determinism and zero-extent semantics. |
| `tensors` | Every scalar/tensor name, role, shape, dtype, layout/broadcast and alias/storage rule. |
| `mutability` | Read-only/new/in-place/accumulate behavior, initialization, ownership, output mapping and restore rules. Every `new_output` declares `allocation_owner=verify_driver`; the candidate fills and returns that supplied tensor and never allocates a replacement. Existing in-place/accumulated inputs are restored, not replaced. |
| `variants` | Every named variant and all shape/dtype/scalar/special-case bindings. |
| `inputs` | Deterministic generator/explicit values, seed, draw order, casts and input domain per variant. |
| `reference` | Independent oracle math, precision, evaluation order, intermediate and output casts per output. |
| `tolerances` | Exact/bitwise or approximate comparison per output/variant, including special-value rules. |
| `boundaries` | Logical extents, no-access rules, padding identities, partial/empty behavior and guards for every mutable output. |
| `route` | Primary route, decision basis, explicit pipe restrictions and legal alternatives considered. |
| `phase_graph` | Ordered/dependent phases with mechanisms, residency, launch grouping, inputs and outputs. |
| `requested_execution` | Separate device profile, compilation architecture, execution backend, host backend, tensor residency, explicitness, fallback rule and validation limitations. |
| `verification` | Requested `correctness`, `compile_only`, `performance`, or `validation_only` mode, independent oracle, per-variant output and guard checks, mutation/repeat rules. `validation_only` remains limited to the canonical available-but-unvalidated NPU/consent boundary and is never supported PASS. |
| `measurement` | `not_requested`, `requested`, or `not_applicable` as appropriate; correctness independence, cache/process/repeat and mutable-restore rules. |
| `tile_family`, `constraints` | Implement-owned parameter names and symbolic rules. Every constraint has a stable unique `constraint_id`, kind, rule and provenance. |
| `evidence_basis`, `assumptions` | Informational provenance and all uncertainty/early-probe plans. |
| `performance` | `null` when not requested, otherwise the complete object defined below. |
| `implement_owned` | Final numerical/configuration choices and probes deferred to Implement, without structural ambiguity. |

The contract does not contain a candidate artifact filename, kernel entry-point symbol,
operator recipe name, or protocol identity. Stable `constraint_id` values survive
revisions while their meaning stays constant; changed meaning requires a new ID and a
record of the superseded one. Constraint expressions are symbolic and must not smuggle
in final tile/grid choices.

### Complete example (illustrative task, not a reusable recipe)

This example demonstrates a zero-extent branch, exact fp32 comparison, separate
execution fields, and informational installed evidence. Its values belong only to this
hypothetical request.

```json
{
  "contract": {
    "task_id": "example-exact-add",
    "brief_revision": 1,
    "status": "complete",
    "next_stage": "implement",
    "semantics": {
      "math": "out[i] = a[i] + b[i] for 0 <= i < N",
      "scalar_rules": {},
      "nan_inf": {
        "input_domain": "finite fp32 values only",
        "generation_policy": "excluded by the input contract",
        "comparison_policy": "not_applicable"
      },
      "determinism": {
        "input_generation": "deterministic seed and draw order",
        "execution": "identical inputs and configuration require bitwise-identical fp32 outputs",
        "reordering": "not relevant to independent elementwise addition"
      },
      "zero_extents": {
        "condition": "N == 0",
        "result": "return the empty semantic output out",
        "launch": "zero-launch no-op",
        "memory_access": "none",
        "reference": "empty fp32 output",
        "measurement": "not_applicable"
      }
    },
    "tensors": [
      {"name": "a", "role": "input", "shape": ["N"], "dtype": "float32", "layout": "contiguous_1d", "broadcast": "none", "alias": "must_not_alias_b_or_out"},
      {"name": "b", "role": "input", "shape": ["N"], "dtype": "float32", "layout": "contiguous_1d", "broadcast": "none", "alias": "must_not_alias_a_or_out"},
      {"name": "out", "role": "output", "shape": ["N"], "dtype": "float32", "layout": "contiguous_1d", "broadcast": "none", "alias": "new_storage"}
    ],
    "mutability": {
      "a": {"mode": "read_only", "initial_values": "generated input", "returned": false},
      "b": {"mode": "read_only", "initial_values": "generated input", "returned": false},
      "out": {"mode": "new_output", "allocation_owner": "verify_driver", "initialization": "every element written once for N > 0 in the driver-supplied payload", "returned_as": "out", "candidate_replacement_allocation": "contract_defect", "restore_between_launches": "restore the same driver-supplied storage outside any measured interval"}
    },
    "variants": [
      {"variant_id": "empty", "shape_bindings": {"N": 0}, "dtype_bindings": {"a": "float32", "b": "float32", "out": "float32"}, "expected_branch": "zero_launch_noop", "measurement": "not_applicable"},
      {"variant_id": "tail", "shape_bindings": {"N": 7}, "dtype_bindings": {"a": "float32", "b": "float32", "out": "float32"}, "expected_branch": "vector_add", "measurement": "not_requested"}
    ],
    "inputs": {
      "empty": {"a": {"kind": "explicit_empty", "dtype": "float32"}, "b": {"kind": "explicit_empty", "dtype": "float32"}},
      "tail": {"generator": "standard_normal", "seed": 41, "draw_order": ["a", "b"], "storage_dtype": "float32", "cast_rule": "cast each drawn value before the operation", "special_values": "finite only"}
    },
    "reference": {
      "independence": "derived from the semantic formula, not from candidate intermediate values",
      "outputs": [
        {"name": "out", "expression": "fp32(a[i]) + fp32(b[i])", "evaluation_dtype": "float32", "evaluation_order": "one fp32 addition per element", "intermediate_casts": "none", "output_cast": "none"}
      ]
    },
    "tolerances": [
      {"variants": ["empty", "tail"], "output": "out", "comparison": "exact_bitwise", "atol": 0, "rtol": 0, "nan_equal": "not_applicable", "infinity_policy": "not_applicable", "signed_zero": "bit_pattern_preserved"}
    ],
    "boundaries": {
      "logical_extents": "each tensor has exactly N elements",
      "out_of_bounds": "no read or write outside [0,N), including padded tiles",
      "padding": "physical padding, if any, never contributes to a semantic output",
      "partial_tiles": "clamp every load and store to the remaining logical extent",
      "empty": "no tensor access when N == 0",
      "guards": {"owner": "verify_driver", "bytes_per_mutable_output_per_side": 64, "bytes_per_side": 64, "element_count_per_side": "ceil(64 / sizeof(variant output dtype))", "outputs": ["out"], "candidate_config_allowed": false, "empty_rule": "driver supplies exact empty storage; verify no access without fabricating a nonempty comparison"}
    },
    "route": {
      "name": "vector",
      "basis": "the only device operation is UB-resident fp32 elementwise addition; the empty branch has no device phase",
      "forbidden_pipes": [],
      "alternatives": []
    },
    "phase_graph": [
      {"phase_id": "empty_branch", "depends_on": [], "condition": "N == 0", "pipe": "none", "mechanism": "host_selected_zero_launch_noop", "inputs": ["a", "b"], "outputs": ["out"], "residency": "no_tensor_access", "launch_group": "none"},
      {"phase_id": "load", "depends_on": [], "condition": "N > 0", "pipe": "vector", "mechanism": "extent_clamped_GM_to_UB_copy", "inputs": ["a", "b"], "outputs": ["a_tile", "b_tile"], "residency": {"a": "GM_to_UB", "b": "GM_to_UB"}, "launch_group": "main"},
      {"phase_id": "add", "depends_on": ["load"], "condition": "N > 0", "pipe": "vector", "mechanism": "installed_fp32_add", "inputs": ["a_tile", "b_tile"], "outputs": ["out_tile"], "residency": {"out_tile": "UB"}, "launch_group": "main"},
      {"phase_id": "store", "depends_on": ["add"], "condition": "N > 0", "pipe": "vector", "mechanism": "extent_clamped_UB_to_GM_copy", "inputs": ["out_tile"], "outputs": ["out"], "residency": {"out": "UB_to_GM"}, "launch_group": "main"}
    ],
    "requested_execution": {
      "device_profile": "Ascend950PR_9599",
      "compilation_arch": "c310",
      "execution_backend": "simulator",
      "host_backend": "torch",
      "tensor_residency": "cpu",
      "device_id": null,
      "selection": "currently validated simulator default because the user did not choose an execution environment",
      "explicit_user_choice": false,
      "fallback_allowed": false,
      "validation_limitation": "simulator correctness only; no NPU or hardware-performance claim"
    },
    "verification": {
      "mode": "correctness",
      "independent_oracle": true,
      "per_variant": ["empty", "tail"],
      "semantic_output_mapping": ["out"],
      "driver_supplied_new_output_targets_in_inputs": ["out"],
      "candidate_replacement_output_allocation": "reject_as_contract_defect",
      "check_every_mutable_output_guard": true,
      "zero_launch_assertion": "empty variant performs no JIT launch and no tensor access",
      "repeat_output_policy": "each launch starts from the variant's declared initial tensors"
    },
    "measurement": {
      "status": "not_requested",
      "status_by_variant": {"empty": "not_applicable", "tail": "not_requested"},
      "correctness_dependency": "none",
      "rules": [],
      "mutable_snapshot_restore": "outside any measured interval if measurement is later requested"
    },
    "tile_family": [
      {"name": "tile", "binding": "ConstExpr", "meaning": "one-dimensional UB working extent"},
      {"name": "live_tiles", "binding": "structural", "meaning": "a_tile, b_tile and out_tile coexistence"},
      {"name": "grid", "binding": "launch_time", "meaning": "derived from nonempty logical extent and selected tile; absent on the empty branch"}
    ],
    "constraints": [
      {"constraint_id": "extent.logical", "kind": "boundary", "rule": "0 <= accessed_index < N for every tensor access", "provenance": "user"},
      {"constraint_id": "tile.vector.capacity", "kind": "tile", "rule": "sum(sizeof_live_UB_tiles(tile)) <= queried_active_profile_UB_capacity", "provenance": "installed_query"},
      {"constraint_id": "branch.zero_launch", "kind": "mechanism", "rule": "N == 0 selects the no-launch branch before any positive launch bound is derived", "provenance": "user"}
    ],
    "evidence_basis": [
      {"basis_id": "installed-add-fp32", "kind": "installed_query", "statement": "the installed binary arithmetic contract includes fp32 and UB residency", "source": "installed binary_ops.py common_support_dtypes and op implementation", "informational": true}
    ],
    "assumptions": [],
    "performance": null,
    "implement_owned": {
      "numeric_values": ["tile", "nonempty grid", "unroll and legal launch options"],
      "probe_execution": [],
      "rule": "derive values within constraints without changing semantics, route, phase graph, or zero-launch behavior"
    }
  }
}
```

## 6. Optional full performance contract

Set `performance: null` when no performance objective is requested; correctness never
depends on ticks or profiler results. When performance is requested, the object must be
complete before performance delivery. It contains:

- `metric`: name, unit, and explicit `scope` (`whole_launch` or a named task set), task
  selection and aggregation. Multi-kernel scope must never silently become the first
  kernel. Simulator and NPU metrics are never mixed or converted.
- `variants`: one objective per variant, including direction, baseline/target meaning,
  applicability and provenance. Do not aggregate away a per-variant regression unless
  the user supplied that aggregation rule.
- `promotion`: comparison and acceptance rule, threshold if any, eligible baseline,
  required evidence and provenance.
- `noise`: dispersion estimator/rule, repeat or retry policy, inconclusive handling and
  provenance. Correctness results remain valid during measurement retries.
- `tie`: tie band/rule and action, with provenance.
- `measurement`: warmups, samples/repeats, cache/process model, synchronization,
  snapshot/restore outside the measured interval and raw-evidence requirements.
- `budget`: trial/time/other task-specific limits and provenance.
- `no_progress`: precise stopping rule and action, with provenance.
- `comparability`: same backend, device/execution context and verification contract;
  cross-backend comparison prohibition and required common re-baseline when the
  correctness or metric contract changes.
- `provenance`: origin/rationale for the block as a whole. Every numeric rule also has
  local provenance (`user`, `default`, or `agent_decision` plus rationale).

There are **no universal thresholds or sample counts**. Design may derive task-specific
defaults from the requested metric, expected run-to-run variability, baseline quality,
per-variant goals and budget, but must label each as `default` or `agent_decision` and
record why it fits this task. If the user has not made the objective clear enough to
choose a metric or target, ask a plain-language question instead of inventing one.

### Full illustrative performance object

For this hypothetical example only, assume the user supplied the 5% promotion objective
and 1% tie band, and Design derived the other numeric rules for this task. These are not
defaults for any other operator.

```json
{
  "performance": {
    "metric": {
      "name": "device_task_time",
      "unit": "microseconds",
      "scope": {"kind": "whole_launch", "task_selection": "all device tasks belonging to the launch", "aggregation": "sum over all selected tasks, then median across samples"},
      "provenance": "user requested whole-operator device time"
    },
    "variants": [
      {"variant_id": "tail", "objective": {"direction": "minimize", "target": "median whole-launch time no greater than 0.95 times the eligible baseline", "baseline": "the separately verified task baseline on the same execution context", "provenance": "user"}}
    ],
    "promotion": {"rule": "promote only when every requested variant meets its objective and correctness remains pass", "minimum_relative_improvement": 0.05, "inconclusive_action": "do_not_promote", "provenance": "user"},
    "noise": {"rule": "repeat when the relative median absolute deviation exceeds 0.03", "dispersion_threshold": 0.03, "max_measurement_retries": 2, "after_retries": "measurement_inconclusive_without_changing_correctness", "provenance": "agent_decision: short task with observed run-to-run variability; local to this example"},
    "tie": {"rule": "relative metric differences no greater than 0.01 are ties and do not promote", "relative_band": 0.01, "provenance": "user"},
    "measurement": {"warmups": 2, "samples": 7, "repeats": 3, "statistic": "median", "process_model": "fresh process per repeat", "cache_policy": "compile once, warm cache before measured repeats", "synchronization": "synchronize before output capture and interval completion", "mutable_snapshot_restore": "before every launch and outside the measured interval", "raw_evidence": "retain every task record and effective environment", "provenance": "agent_decision: balances repeat cost and this task's measurement noise; not a universal default"},
    "budget": {"max_trials": 6, "max_wall_clock_minutes": 20, "provenance": "agent_decision: user requested a short bounded optimization attempt"},
    "no_progress": {"rule": "stop after 2 consecutive complete trials with no promotable improvement", "max_consecutive_trials": 2, "action": "retain the last correct incumbent and report the trials", "provenance": "agent_decision: local budget allocation for this example"},
    "comparability": {"same_execution_backend": true, "same_device_profile_and_arch": true, "same_host_backend_and_residency": true, "same_verification_contract": true, "cross_backend": "forbidden", "contract_change": "common_rebaseline_or_no_comparison"},
    "provenance": {"source": "mixed_user_and_agent_decision", "rationale": "illustrates a complete task-specific performance contract; copying its numbers to another task is forbidden"}
  }
}
```

Adding or changing this block requires a new brief revision. When semantics, structure,
code and configuration are unchanged, it is a non-structural revision: no structural
counter increment or Implement synchronization is implied, but Verify must establish an
eligible baseline and fresh comparable evidence.

## 7. Targeted questions

Questions concern only user semantics or goals. Ask one fact per question, batch only
independent facts, quote an ambiguous sentence where useful, and emit no partial brief
while a question is open.

Publish each question as immutable `runs/reports/<report_id>/report.json` with `id`,
`kind=question`, `next_owner=design`, `answered=false`, the current brief hash when one
exists, and the plain-language `question`. Attach it to STATE and produce
`needs_user_input/null` through the canonical contract. Record the user's answer in
`request.md`; the subsequent STATE overlay uses `answered=true,next_stage=design` while
the report bytes remain unchanged. Counters and report routing metadata are not brief
contract fields.

| Missing / ambiguous fact | Plain-language question pattern |
|---|---|
| math or output set | “Which exact values should the operator return, and how are they calculated?” |
| shape or variants | “What shapes or shape variants must be supported?” |
| dtype or exact representation | “Which dtype and exact output representation should `<name>` use?” |
| layout/transpose/broadcast | “How should `<tensor>` be laid out and broadcast into the calculation?” |
| reduction | “Which axis is reduced, should that axis remain in the output, and what is the empty-domain result?” |
| mutation/accumulation | “Should the output be new, overwritten in place, or accumulated from its initial values?” |
| duplicate indices/determinism | “When indices repeat, must updates be exact regardless of order, or is a specific order required?” |
| special values | “Can inputs include NaN, infinity, or signed zero, and how should those cases compare?” |
| approximate comparison | “What numerical error is acceptable for each output, if exact equality is not required?” |
| zero extent | “For an empty `<extent>`, should the operator return an empty result, an identity value, or something else?” |
| performance intent | “Is correctness alone sufficient, or which result should be faster and by what task-level objective?” |

Never ask about Cube versus Vector, residency, tile sizes, `cv_ratio`, `DistribMode`,
`cv_strategy`, launch grouping, compiler options, or other implementation details.

## 8. Route recheck on structural backtrack

A structural defect can invalidate the route, transfer, output mapping, mutation model,
or empty-branch behavior. Re-run semantic extraction only for clarified facts, then
repeat capability query and legal-route enumeration against the original request plus
the defect evidence. Reissue the complete JSON contract and dependent prose. Preserve
constraint IDs whose meanings did not change and identify any replaced IDs explicitly.
