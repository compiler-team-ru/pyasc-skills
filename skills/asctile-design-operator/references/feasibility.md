# Design reference: installed capabilities and feasibility

Feasibility is evaluated against the **complete mandatory semantics and the synthesized
structure**, not against operator names or the availability of a previous example.
Facts below were queried from `pyasc-dev 1.1.1.dev20261123081345`, Python 3.13.5, and
Task-1 installed/applied probes. Re-query the actual installation and requested profile
before relying on them. Version strings are provenance, not a version-equality gate.

Use three different evidence classes:

- **Installed fact:** signature, argument checker, enum, active-profile query or other
  directly observed installed contract, with a source and query context.
- **Applied compile fact:** a real fresh-cache compiler observation with its exact
  profile/toolchain and compile-only limitation.
- **Assumption:** a plausible lowering, fusion, architecture-portability, or runtime
  property not established for the selected context. It needs an
  `early_compile_probe` plan where compilation can resolve it and remains a limitation
  where it cannot. An assumption may cover an installed-exposed mechanism's lowering or
  portability; it must never invent an API, dtype, result tuple, location, or transfer
  that the installed contract rejects or does not expose.

`evidence_basis` is informational. Missing historical evidence or a missing worked
example is not infeasibility and does not prevent a complete brief.

## 1. Execution context is not Design scope

Keep these choices independent in **Requested execution and scope**:

- `device_profile` and its validation status;
- `compilation_arch` derived through the installed profile mapping;
- `execution_backend` (`simulator` or `npu`);
- `host_backend` and `tensor_residency`;
- explicit user selection, fallback permission and environment limitations.

`Ascend950PR_9599` / C310 is the **currently validated device profile**. Other installed
profiles do not deactivate Design. They receive an `environment/capability` limitation
until their execution/profile acceptance exists; this is not a product-scope decision.
An explicit backend is never silently replaced. Runtime unavailability belongs to
execution preflight/outcome handling and does not change mathematical feasibility.

The installed package exposes `Backend.Model`, `Backend.NPU`, 20 `Platform` members and
`CompilationArch.C220/C310`. `asc.runtime.config.platform_to_arch` maps the installed
profiles to their compilation architectures. Human-facing prose uses simulator/NPU;
the API enum is recorded only where code needs it.

## 2. Query active-profile capacities

`asc/runtime/launcher.py::get_platform_info` returns six capacities. The Task-1 probe
also established that `Launcher.check_memory_overflow(memory_consumed)` obtains the
active profile through `rt.get_soc_version()` before checking those capacities.
Therefore a brief uses symbolic constraints against `queried_active_profile_*` values;
it does not apply one profile's numbers as universal literals.

Observed examples (bytes), retained to demonstrate profile dependence:

| Device profile | UB | L1 | L0A | L0B | L0C | BT |
|---|---:|---:|---:|---:|---:|---:|
| `Ascend910B1` | 196 608 | 524 288 | 65 536 | 65 536 | 131 072 | 1 024 |
| `Ascend910_9362` | 196 608 | 524 288 | 65 536 | 65 536 | 262 144 | 1 024 |
| `Ascend950PR_9599` | 253 952 | 524 288 | 65 536 | 65 536 | 262 144 | 4 096 |

For the current validated simulator profile, the installed program-model contract
documents two Vector sub-cores and one Cube sub-core per AIC, and
`CompileOptions.cv_ratio` accepts `Literal[1, 2]`. `Launcher.get_core_num()` is a runtime
query; a brief never hardcodes a core count or final grid. Capacities and sub-core
behavior on another profile must be queried and, where necessary, probed for that
profile.

A tile-family capacity proof has the form:

```text
sum(live allocations for the proposed tile family, including buffers and outputs)
  <= the corresponding queried active-profile bank capacity
```

A failed initial numeric tile is Implement feedback, not Design infeasibility. A
capacity-based `infeasible` result requires a symbolic/minimum-legal-tile proof that no
permitted tiling or alternative route can satisfy a spec-fixed extent.

## 3. Vector and general semantic capabilities

Verified in installed `memory_ops.py`, `binary_ops.py`, `unary_ops.py`,
`reduction_ops.py`, `shape_ops.py`, and `atomic_ops.py`; re-check the exact operation
and variant used by a new brief.

### Data placement and copies

- Vector arithmetic/logic executes on UB-resident tiles. `copy_in(..., location=Auto)`
  resolves to UB.
- A local `copy_in` shape is compile-time; GM shapes and offsets may be runtime. One-
  dimensional copies have no alignment constraint. Two-dimensional and higher UB copies
  require the last dimension aligned to 32 bytes.
- `real_shape`/`pad_value` masking is legal only on UB/Auto loads. True logical extents
  still constrain every GM access, and padding must use the identity appropriate to the
  semantic operation.
- Bitwise operations accept signed integer families `int8`, `int16`, `int32`, and
  `int64`; `bitwise_xor` is constructed from the installed bitwise operations. Exact
  integer/boolean contracts preserve width, signedness and bit patterns and do not use
  floating-point tolerances. Query the producing operation and output representation
  for each required boolean result rather than assuming all consumers accept one bool
  encoding.
- Common arithmetic supports several integer and floating dtypes, but support differs
  per operator. Always query the specific function rather than extrapolating from an
  addition or cast.

### Reductions and multi-tile combination

Installed `reduce_*` dtype rules differ between axis and scalar whole-tensor paths:

- `reduce_sum`: axes accept `int32`/`int64`/`float32`; scalar accepts
  `int64`/`float16`/`float32`, excluding `int32`.
- `reduce_max`/`reduce_min`: axes accept `int8`/`int16`/`int32`/`int64`/`float16`/
  `bfloat16`/`float32`; scalar excludes `int8` and `bfloat16` from that list.
- `reduce_prod`: axes accept `float32`; scalar product is not exposed by the installed
  `support_dtypes_as_1d` contract.
- Floating16/bfloat16 reductions that need accumulation may require explicit fp32
  conversion or a different legal graph. Select this from task precision, not a generic
  reference recipe.

For a row/column extent exceeding one legal UB tile, synthesize partial tiles plus an
explicit combine phase. Record `keep_dims`, output rank, additive/multiplicative/other
identity padding, association/order requirements, partial-tail handling and determinism.
A missing combine example is not a contradiction.

- `softmax` accepts `float16`/`float32`, 1-D or 2-D (`unary_ops.py::softmax`), reducing the
  whole 1-D tile or each 2-D row; revalidate the actual variant rather than treating this as a
  registry gate.

### Multi-output normalization

The installed signatures establish:

- `layer_norm(input, gamma, beta, epsilon, output_rstd=True)` requires gamma **and**
  beta and returns `(output, mean, rstd)` by default. With `output_rstd=False`, the third
  result is variance. Output has input shape/dtype; mean and the third result are fp32.
  On C220, the installed docstring states that `output_rstd` is ignored and rstd is
  always returned, so an architecture-independent variance requirement needs an
  explicit alternate computation or contradiction analysis.
- `rms_norm(input, gamma, epsilon)` requires gamma and returns one tensor.

A brief maps **every** result to its semantic output and independent oracle. It must not
discard mean/rstd, confuse rstd with variance, or omit mandatory gamma/beta. The fused
operation is optional: a decomposed legal graph is also considered when it better meets
shape, precision or architecture semantics.

### Data movement, transpose, and mutation

- Installed `gather`, `scatter`, and atomic mechanisms are separate capabilities. Query
  their rank/index/bounds and duplicate-index behavior for the requested graph. Never
  replace duplicate-index accumulation with an unordered last-write-wins scatter.
- `atomic_add(src, dst, offsets)` accepts `int16`, `int32`, `float16`, `bfloat16`, and
  `float32`; source and destination dtypes match and source is relocated to UB. Exact
  int32 duplicate accumulation can use this fact when index mapping and initialization
  are legal. Floating atomics require an explicit order/determinism decision.
- Standalone in-kernel `transpose` supports only 2-D UB tensors, with shape multiples
  of 16 for 2-/4-byte elements or 32 for 1-byte elements. A fused `copy_in(...)` directly
  consumed by `.transpose()` supports 2-D/3-D/4-D forms without those standalone shape
  restrictions. Restrict the particular mechanism, not the whole transpose request.
- In-place and accumulate contracts name the initial GM owner, reads before writes,
  alias rules, duplicate behavior and returned semantic-output mapping. Repeated
  correctness/measurement launches snapshot and restore every mutable input outside
  the measured interval.

### Empty and zero-launch semantics

A zero extent is a semantic case, not an API failure. When all required outputs are
empty and the math is a no-op, specify a host-selected zero-launch branch before any
positive launch-bound derivation: no JIT launch, no input/output access, the same output
mapping, and measurement `not_applicable`. Do not invent a nonempty oracle comparison.

For an empty reduction with a nonempty output, derive the mathematical identity or ask
for the empty-domain rule; it is not automatically a no-op. Similar care applies to
in-place outputs and to variants where only one extent is zero.

### NaN, Inf, precision, and determinism

Installed dtype acceptance does not define the user's special-value or reproducibility
semantics. Record explicitly:

- whether NaN/Inf/signed zero are excluded, generated, propagated, or transformed;
- exact, `equal_nan`, infinity and signed-zero comparison policies;
- per-variant reference/intermediate/accumulation precision, casts and rounding;
- integer overflow and boolean representation;
- whether reduction/atomic reordering is allowed and whether repeated runs require
  bitwise equality.

Do not claim NaN propagation, deterministic atomics, or a particular internal precision
without an installed or applied basis. If the claim needs runtime evidence, leave it as
a verification requirement/limitation rather than turning it into a Design fact.

## 4. Cube capabilities and output paths

Verified in installed `binary_ops.py::matmul`/`matmul_acc`,
`creation_ops.py::zeros_acc`, and `memory_ops.py::copy`/`copy_in`/`copy_out`.

- `matmul`/`matmul_acc` require 2-D LocalTensor operands. The checker accepts fp16,
  bf16, fp32 and separately defined fp8 pairs. The accumulator is always fp32 in L0C.
  Mandatory int8/int32/fp64 operands through this API contradict the installed checker;
  mandatory non-fp32 L0C accumulation contradicts the accumulator contract.
- Checker acceptance of fp8 does not establish end-to-end numerical or profile support.
  If fp8 semantics are otherwise complete, synthesize only with the necessary capability
  and early-probe limitations; lack of an example alone is not a contradiction.
- `hf32=True` requires fp32 inputs on `matmul`/`matmul_acc`.
- Cube-side bias is a 1-D BT tensor whose length is output N. Its loaded dtype consumes
  BT capacity; fp16/bf16/fp32 bias is promoted inside mmad. This constraint applies only
  when the Cube-side bias structure is selected.
- `copy` supports `L1→L0A/L0B/BT`, `L0C→L1`, `L0C→UB`, `UB→L1`, and `UB→UB`.
  `L1↔L1` and `L1→L0C` are not available. Every Cube operand therefore reaches
  L0A/L0B through a legal path.
- `copy_in` accepts UB, L1, L0A, L0B and BT. Direct L0A/L0B input can be split by the
  compiler through implicit L1 staging; explicit L1 staging is available when the
  structure needs control of transpose/reuse/buffering.
- Masked `real_shape` loads into BT/L1/L0A/L0B are rejected by the installed verifier;
  use true GM descriptors and the installed-legal static tile/padding path. Output
  `copy_out` is available from UB and L0C, not L1/L0A/L0B.
- `relu` supports UB and L0C and is the observed elementwise operation with L0C support;
  other ordinary unary/binary/reduction operations default to UB. A UB operation on a
  Cube result makes the complete structure mixed-pipe regardless of its label.

### Distribution mechanisms

Installed `DistribMode` and `cv_strategy` contracts include:

- `SplitByM` for 2-D L0C→UB, with source M divisible by 2;
- `SplitByN` for 2-D L0C→UB, with source N divisible by 32;
- matching `JoinByM`/`JoinByN` UB→L1 reconstruction when data re-enters Cube;
- `FullVec0`/`FullVec1` whole-tensor delivery to one Vector sub-block;
- `cv_strategy(split)` accepting only SplitByM/SplitByN and rejecting manual `distrib=`
  on transfers inside its managed region. This is a region/transfer interaction, not a
  blanket prohibition on unrelated transfers.

`cv_ratio` is expressible independently of route, but its structural benefit and
sub-block indexing must be justified by the phase graph. Unsplit and single-sub-block
structures remain legal alternatives when their ownership and UB budgets work.

### Applied FixPipe restriction

Task-1 `FACT-FIXPIPE` performed nine real fresh-cache JIT compile probes on the
installed toolchain/current validated simulator profile. The observations were:

- plain `SplitByM` and `SplitByN` L0C→UB copies compiled;
- unsplit fused ReLU plus fp32→fp16 quantization compiled;
- every tested `SplitByM` or `SplitByN` copy with fused ReLU, quantization, or both was
  rejected before producing a kernel.

All six restricted cases produced:

```text
error: 'asctile.copy_fixpipe' op cannot have relu/quantize and dual destination enabled at the same time
error: failed to legalize operation 'asctile.copy_fixpipe' that was explicitly marked illegal
```

Therefore do **not** synthesize a SplitByM/SplitByN FixPipe copy that also fuses ReLU
and/or output quantization on this installed toolchain. Use a plain split followed by
separate legal UB ReLU/cast phases, a legal unsplit fused structure, or another
installed-legal graph. This is not a blanket ban on splits, ReLU, quantization, or
unsplit fusion independently. The evidence is compile-only: it proves neither runtime
correctness nor NPU/profile portability. Port the combination to another toolchain or
profile only as an assumption with an early compile plan.

## 5. Legal routes and alternatives

`cube_vector` means any complete operator structure using both pipes, including multiple
kernels and Vector→Cube as well as Cube→Vector phases. When combining phases, prove the
intermediate path (for example L0C→UB, then UB→L1/L0A/L0B) and every Split/Join or
ownership constraint. An on-chip-only intermediate must never silently materialize in
GM.

For a contraction where Cube is forbidden, enumerate Vector multiply/reduction and
partial-combine structures. Check their dtype/location/rank/extent/determinism rules and
record the alternative even if the expected performance differs. Do not declare the
request infeasible merely because the direct Cube API is disallowed. Conversely, when
the user mandates a particular Cube API and dtype, a mathematically possible Vector
alternative is not permission to ignore that mandatory clause.

## 6. Proof standard for `infeasible`

An infeasibility verdict requires all of the following:

1. The user clause is complete and mandatory (or every allowed relaxation has been
   enumerated).
2. A specific installed API/platform fact directly contradicts that clause, with actual
   source/signature/query context.
3. Every semantics-preserving route permitted by the user is either contradicted by an
   installed fact or excluded by the request itself.
4. The report gives the smallest semantic relaxation that would unblock the request.

Examples of direct contradictions include mandatory int8 operands through the installed
Cube matmul API, mandatory non-fp32 L0C accumulation, a required masked load into a
location whose verifier rejects it, a required unavailable residency transfer, or a
spec-fixed split/alignment that no legal tile family can meet. In each case cite the
actual installed rule rather than generalizing from a failed tile or absent example.

These are **not** sufficient reasons: no worked example, no prior validation, an
operator name not seen before, a non-current device profile by itself, a backend being
unavailable, an uncertain compiler lowering, a first tile overflowing, or performance
being unknown. Use a question, a legal alternative, an assumption/probe, or a later
environment limitation as appropriate.

## 7. Infeasibility response

Give this ordinary Markdown response instead of a brief only after the proof standard is met:

```markdown
# Infeasibility response — <task id>

- mandatory clause: <exact request clause that cannot be relaxed silently>
- blocking constraint: <installed API/platform rule and relevant dtype/location/profile>
- installed evidence: <actual source/signature/query and installed context>
- alternatives examined: <every user-permitted route and its direct contradiction or exclusion>
- smallest relaxation: <minimal semantic/API change that would unblock Design>
- limitations: <facts not established; do not convert this into a hardware-wide claim>
```

No route, tile family, or partial brief accompanies the response. By default the response
is not persisted and creates no user file. If the user relaxes the mandatory clause, restart
semantic extraction and legal-route enumeration.

### Explicit extension: infeasibility audit copy

Only a separately requested audit extension, activated by an explicit user choice of `audit`, with
an explicitly selected audit destination, may save a copy of the infeasibility response as the human
`RESULT.md` allowed by [profiles.md](../../asctile-verify-operator/references/profiles.md); this
creates no schema or routing authority.

## 8. Feasibility checklist for a complete brief

Before writing a complete brief, verify:

- [ ] Every required operation, output and dtype has an installed-exposed legal
      mechanism. Only its unresolved lowering/fusion/portability may remain a labelled
      assumption, with a legal early-probe/backtrack plan.
- [ ] Every residency/transfer and every intermediate uses an installed-supported path.
- [ ] Multi-output tuples, mutability, initialization, returned mapping and mutable
      snapshot/restore semantics are complete.
- [ ] Exact integer/bool, per-task precision, NaN/Inf and determinism rules are not
      replaced by generic floating-point assumptions.
- [ ] Zero extents and empty-domain math have explicit outputs, access, launch, oracle
      and measurement behavior.
- [ ] Every `real_shape`/padding mechanism is legal for its location and every padding
      value is the correct semantic identity.
- [ ] Nested Cube M/N sub-tiles use exact logical loop limits or guards around the entire body
      before any load/accumulator work, including `m_L1>base_m`, `n_L1>base_n`, partial/empty
      trailing tiles, grid>1, and outer/inner K>1. A later zero-sized store is not a guard.
- [ ] Mixed-pipe transfer mechanisms and divisibility constraints are named; the
      applied FixPipe dual-destination restriction is respected.
- [ ] Cube accumulation is fp32 wherever L0C is used, and architecture-dependent options
      match the queried compilation architecture.
- [ ] Tile/live-buffer constraints use queried active-profile capacities and no final
      tile/grid values or hardcoded core counts appear.
- [ ] Assumptions are distinguished from installed/applied facts and each compilable
      uncertainty has an early compile probe with controls and fallback.
- [ ] The requested execution fields remain separate, explicit backend choices are not
      replaced, and unvalidated profile/backend limitations are not called supported
      runtime results.
