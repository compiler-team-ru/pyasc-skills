---
name: asctile-design-operator
description: Use when starting a new greenfield AscTile operator request before any kernel code is written — turning a user task into a complete design brief from semantic requirements and installed capabilities, with a legal route, structural dataflow/residency/parallelism, stable tile/mechanism constraints, feasibility basis, and an independent correctness contract. Entry stage of the Design → Implement → Verify pipeline. Not for writing or debugging kernel code, choosing final tile sizes, or modifying an existing operator. The user does not need to know Cube/Vector, UB/L0/L1, cv_ratio, DistribMode, MLIR, IR or AscendC.
compatibility: Requires an installed pyasc package (`from asc.experimental import asctile`) for read-only capability and feasibility queries. No pyasc source checkout or pytest is required. Device profile and execution backend are environment capabilities, not activation conditions.
---

# AscTile: Design Operator

## Overview

Design is the entry stage of the Design → Implement → Verify pipeline. It converts a
new operator request into a **complete, unambiguous design brief** that Implement can
consume without guessing, a targeted question, or an evidence-backed terminal report.
There is no operator-name registry and no requirement for a previous worked example.

Design does **not** write kernel code, pick final tile sizes or grid numbers, compile,
or launch anything. It reads installed-package contracts and performs read-only
capability introspection. A compile probe named by a brief is work for Implement, not
an activity Design performs.

## Entry conditions

Use this skill for a new AscTile operator, or when an authorized structural/contract
backtrack requires the previous brief to be reissued in full. Debugging or modifying an
existing kernel without a request for a new operator is outside this skill.

A device profile, compilation architecture, simulator/NPU selection, host backend, or
tensor residency never activates or deactivates Design. `Ascend950PR_9599` / C310 is the
**currently validated device profile**, not the product boundary. Another profile is an
`environment/capability` question: continue semantic and structural Design, record the
profile's queried capabilities and validation limitation, and do not emit a supported
runtime verdict. An unavailable explicitly requested backend remains an execution
environment issue for the execution stage, not a product-scope refusal.

## STATE entry and ownership

Before any resume, backtrack, question, or brief publication, load
[the canonical STATE contract](../asctile-verify-operator/references/state.md) and follow
its reconciliation and routing procedure. `STATE.json` is the only routing authority;
Design does not infer a stage from RESULT/report filenames or keep a local precedence
copy. Design writes only `request.md`, `brief.md`, and Design-owned report bodies under
`runs/reports/`, and participates in successor publication only through that contract.

## Procedure

Perform these steps **in order**. Load `references/routing.md` for semantic/route and
brief construction, and `references/feasibility.md` when querying installed contracts.

1. **Extract the semantic contract.** Record exact math; every scalar and tensor;
   input/output multiplicity; shapes, dtypes, layouts and broadcasting; mutability and
   aliasing; variants; input generation; independent reference; comparison rules;
   logical boundaries; requested execution; and the user's performance intent. Resolve
   missing user-only semantics with a plain-language targeted question. Never ask the
   user to choose pipes, residency, tile sizes, launch counts, or other implementation
   details.
2. **Query installed capabilities.** For each required operation and mechanism, inspect
   the installed signature, dtype/location/rank rules, transfer paths, profile-dependent
   capacities, and architecture conditions. Distinguish a direct installed fact from an
   inference or an unvalidated mechanism. Query the requested/active profile rather
   than applying one profile's constants universally.
3. **Enumerate legal routes.** Consider every semantics-preserving `vector`, `cube`, and
   `cube_vector` structure allowed by the request and installed contracts. A route is a
   description of pipes actually used, not a recipe label. Preserve explicit user
   restrictions: when Cube is forbidden, investigate a Vector alternative for a
   contraction instead of refusing from habit or missing examples. Reject a route only
   for a recorded semantic or installed-contract contradiction.
4. **Synthesize the structure.** Choose a legal route and derive an ordered phase graph,
   per-tensor dataflow/residency, output paths, ownership and initialization,
   parallelism, tile-family parameter names and constraints, and exact boundary/tail
   behavior. Multi-kernel and multi-phase structures are ordinary structures. Include
   explicit empty/no-op branches and all semantic outputs. Design chooses no final
   tile/grid values and no performance verdict.
5. **Record basis and assumptions.** Attach provenance to every structural decision and
   default. `evidence_basis` is informational, not a permission gate: a historical
   example can explain a choice but its absence cannot make a request infeasible. Every
   uncertain mechanism that the selected structure relies on gets a minimal
   `early_compile_probe` plan with a hypothesis, controls, expected observation, and a
   legal fallback/backtrack action.
6. **Publish the complete brief.** Re-run the feasibility checks against the synthesized
   structure, then emit the Markdown brief with one machine-readable JSON `contract` as
   specified in `references/routing.md`. All structural fields must be concrete. Only
   Implement-owned numerical values and probe execution may remain open.

## Semantic completeness checklist

The contract must handle these dimensions **from the requested semantics**, without
substituting a generic floating-point recipe:

- **Multi-output:** name every semantic output, its shape/dtype, storage and alias
  relationship, and its entry in the returned output mapping. A fused API's complete
  result tuple must not be collapsed to its first tensor.
- **In-place and accumulate:** distinguish new output, mutation, and read-modify-write;
  record initial values, ownership, duplicate-index behavior, initialization and return
  mapping. Request snapshot/restore of every mutable input between repeated launches,
  outside any measured interval, so each launch has single-launch semantics.
- **Zero extents and zero-launch:** derive the result from math. A truly empty no-op
  returns the required empty outputs with no JIT launch or memory access and with
  measurement `not_applicable`. A zero-length reduction can still have a nonempty
  identity result; ask if its identity or empty-domain semantics are ambiguous. Never
  impose a positive-extent gate.
- **Exact integer and bool:** preserve bit patterns, signedness, width, overflow rules,
  comparison output and exact representation. Use exact/bitwise comparison where
  required; never route these semantics through floating tolerances or conversions.
- **Task-specific precision:** record per-variant and per-output reference evaluation
  precision, intermediate/accumulation policy, casts, rounding, overflow, tolerance and
  comparison method. Do not insert a universal dtype, reference precision or tolerance.
- **NaN, Inf and determinism:** state the input domain, propagation/generation rules,
  NaN and infinity comparison policy, signed-zero rule where relevant, and whether the
  user requires bitwise repeatability, merely mathematical equality, or permits
  reordering. Duplicate atomics and floating reduction order must be resolved against
  that determinism contract.
- **Boundaries:** preserve true logical extents, padding identities, partial tiles,
  output guards, aliasing and the no-out-of-bounds rule for every input and mutable
  output, including empty tensors and multi-kernel phases.

## Defaults and questions

- Ask one short question when a mathematical or required user fact is missing or
  ambiguous. Shape, dtype, reduction axis, output multiplicity, mutation, special-value
  behavior, and an explicit performance goal cannot be silently guessed.
- If the user did not specify a correctness reference, derive it from the exact math and
  mark it `agent_decision`. Use tolerances only when the task permits approximate
  comparison; otherwise specify exact comparison.
- Deterministic input generation is the default. Record generator, seed, draw order,
  casts, explicit values and special-value exclusions/inclusions with provenance.
- Contiguous row-major layout may be used only as a labelled default when the request
  leaves layout free. It is not a silent fix for an ambiguous transpose/layout request.
- If the request does not ask for performance, set `performance: null` and measurement
  `not_requested` without asking a performance question. When performance is requested,
  derive task-specific defaults with provenance. If that requested objective is unclear,
  ask in plain language (for example, which result should be faster and by what
  task-level objective), without mentioning hardware mechanisms.

## Output status

Exactly one of the following is emitted:

| Design output | Condition | Producer transition |
|---|---|---|
| `complete` | Semantics are complete and at least one legal structure satisfies the installed contracts | Publish full `brief.md`; ordinarily produce STATE `ready_for_implement/implement` through the canonical transaction |
| `needs_user_input` | A user-only semantic fact or explicit objective is missing and prevents a complete contract | Publish an immutable `question` report at `runs/reports/<report_id>/report.json`; attach it with `answered=false` and produce `needs_user_input/null`; no partial brief |
| `infeasible` | A mandatory clause is directly contradicted by the installed API/platform and every permitted alternative is excluded or contradicted | Preserve an inactive terminal report with the installed constraint, evidence, mandatory clause and smallest relaxation; produce `infeasible/null`; no brief |
| `out_of_scope` | The request is not new-operator Design within this skill | Preserve an inactive terminal scope report and produce `out_of_scope/null`; never base this on profile, backend, operator name, novelty, or missing examples |

An uncertain mechanism is not proven infeasibility. A failed tile guess is not proven
infeasibility. An unavailable runtime is not `out_of_scope`. When missing semantics
prevent the feasibility analysis, ask first; when a complete mandatory clause already
contradicts an installed fact, report that contradiction rather than asking the user to
choose hardware.

## Brief and revision contract

Design preserves the original request and answers in `<task-workdir>/request.md`.
A complete result is `<task-workdir>/brief.md`; question and terminal Design reports are
immutable bodies under `runs/reports/<report_id>/`. A new task has initial task revision 0.
Every Design successor, including the first, uses canonical staged `pending_publication`; the
first complete brief stages brief/final STATE without operator/config and records the explicitly
absent incumbent. It produces `ready_for_implement` with `submission:null` before the first
candidate and `current_result:null`; its revisions are previous 0 → pending 1 → final 2. When a
staged submission already exists on a brief revision, Design binds that submission rather than
inventing candidate content. Pre-brief questions and Design-published no-brief terminals use the
normal nullable brief/submission/execution shapes in canonical STATE, not quarantine. Routing
overlays, counters, and resolution receipts are STATE/transaction records, never brief fields.
The brief contains:

- `task_id`, monotonic `brief_revision`, `status=complete`, `next_stage=implement`, and
  `supersedes` when applicable;
- the complete JSON `contract` required by `routing.md`, including semantics, tensors,
  mutability, variants, inputs, reference, tolerances, boundaries, route, phase graph,
  requested execution, verification mode, measurement rules, stable constraint IDs,
  evidence basis, assumptions and optional performance terms;
- per-decision provenance: `user`, `installed_query`, `applied_compile`,
  `historical_evidence`, `default`, or `agent_decision` as applicable;
- Implement-owned open numerical items and early probes, with no final tile/grid values.

The brief defines semantic and structural identity only. It does not prescribe a
candidate artifact filename, kernel entry-point symbol, candidate protocol identifier,
or operator-specific validation magic word. Later artifact/state contracts attach their
own content-derived identity without changing the mathematical contract.

## Structural backtrack

When the canonical STATE routes a Verify-classified structural or brief-contract defect
to Design, Design reissues the **complete brief in full**. Re-run capability query and
route enumeration against the original request plus defect evidence;
revise the failed decision and re-derive every dependent field. Never patch only the
route or one residency field while leaving a stale phase graph or constraints.

Keep stable constraint IDs unchanged when their meaning is unchanged. If a constraint's
meaning changes, give it a new ID and record the superseded ID and reason. Increment
`brief_revision`, identify the superseded revision, and publish the revision with the
canonical staged transaction. Implement then synchronizes code and configuration before
a fresh Verify when the revision is structural. Design never edits kernel code, changes
STATE counters outside its producer transition, or overrides a terminal lifecycle decision.

## Hard boundaries

- No kernel source, JIT decorator code, compilation, launch, final tile size, or final
  grid number. Tile families and symbolic constraints belong to Design; numbers belong
  to Implement.
- No hardware-mechanism questions to the user. Hardware choices are agent-owned and
  recorded with their basis.
- Verify every hardware/API fact relied upon against the installed package. Label
  cross-profile portability and lowering assumptions; do not promote them to facts.
- No mandatory pyasc checkout, pytest, repository fixtures, or IR/MLIR/AscendC workflow
  for the ordinary user.
- Missing semantics → targeted question. Installed contradiction → evidence-backed
  `infeasible`. Missing worked example or unvalidated experience → ordinary structural
  synthesis plus assumptions/probes, never a permission refusal and never a false
  supported claim.
