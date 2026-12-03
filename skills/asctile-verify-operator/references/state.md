# Canonical STATE lifecycle and publication contract

This is the **only normative copy** of the Design → Implement → Verify lifecycle,
report-reduction, suspension, reopen, quarantine, and publication rules. The three
`SKILL.md` files describe only their producer transitions and point here. Architecture
and user documentation may summarize this contract, but must not define another routing
or recovery procedure.

`STATE.json` is the **sole routing authority** for one task workdir. `RESULT.md`,
`brief.md`, a report body, a filename, directory enumeration order, and an archived run
have no independent routing vote. There is no orchestrator and no protocol identity or
successor protocol codename.

## 1. Required workdir and immutable records

New workdirs use this envelope:

```text
<task-workdir>/
  request.md
  brief.md
  operator.py
  CONFIG.json
  STATE.json
  RESULT.md                         # optional Verify-authored convenience copy
  runs/
    reports/<report_id>/report.json # immutable question/defect/triage/quarantine body
    publications/<tx_id>/           # immutable full staged successor
    archive/<tx_id>-incumbent/      # full pre-publication byte copies
    smoke/<run_id>/                 # non-authoritative Implement smoke evidence
    <run_id>/                       # authoritative Verify evidence and RESULT.md
```

Top-level `DESIGN_REPORT.md`, `DEFECT_REPORT.md`, and `QUARANTINE.md` are not created.
The canonical immutable report filename is `runs/reports/<report_id>/report.json`.
A report body is never edited after publication. Lifecycle metadata in
`STATE.active_reports` is a mutable overlay; a resolution/supersession receipt is a new
immutable record, not an edit to `report.json`. Removing an active-report entry does not
delete its bytes.

All task-relative paths use POSIX separators, are normalized, remain below the task
workdir, and contain neither `..` nor a symlink escape. Absolute paths in run evidence are
not identity inputs. JSON readers reject malformed JSON, duplicate object keys,
non-finite numbers, wrong field types, and unknown status/kind values in an active
authoritative record.

## 2. Content identity; no protocol identity

### 2.1 Canonical encoding and hashes

`canonical_json(value)` means:

- UTF-8;
- object keys sorted recursively;
- compact separators `(',', ':')`, with no insignificant whitespace;
- deterministic finite-number, boolean, string, array, object, and null encoding;
- `allow_nan=false` (NaN and infinities are rejected).

Use exactly this encoding for every canonical identity/fingerprint/ledger record. A
source file hash is SHA256 of its original bytes; do not canonicalize `brief.md`,
`operator.py`, `CONFIG.json`, or `RESULT.md` before hashing those files.

The submission identity is exactly:

```text
submission.id = SHA256(canonical_json({
  "brief_sha256": brief.sha256,
  "code_sha256": submission.code_sha256,
  "config_sha256": submission.config_sha256
}))
```

`submission.root` is the absolute, normalized path of the directory containing the
identified `operator.py` and `CONFIG.json`. It is `/absolute/task-workdir` for the
published incumbent, or an absolute staged-submission directory while that staged
submission is deliberately being verified. The root is an execution locator, **not** an
identity input: moving the same three content hashes to another root does not change
`submission.id`. Code and configuration hashes remain separate, so a values-only change
changes `config_sha256` and `submission.id`, but not `code_sha256`.

No protocol field or codename, generated driver path, run ID, timestamp, PID, cache path,
or incumbent/challenger role participates in submission identity.

### 2.2 Execution and authoritative result identity

`execution` contains the separately requested/effective `backend`, `device_profile`,
`compilation_arch`, `host_backend`, `tensor_residency`, and nullable `device_id`. Before
the first authoritative Verify it records the selected execution context. Afterwards,
`execution` and `current_result` describe the latest authoritative Verify, even when a
newer candidate is awaiting verification.

`current_result` is either null or exactly this pointer plus its required values:

```json
{
  "path": "runs/<run_id>/RESULT.md",
  "sha256": "<sha256-of-that-immutable-file>",
  "scope": "correctness",
  "correctness": "pass",
  "measurement": "not_requested"
}
```

Its `path` is task-relative and identifies an immutable authoritative Verify RESULT in a
run, never the top-level convenience file. Its `scope` is exactly one of `compile_only`,
`correctness`, `performance`, or `validation_only`; §9 defines their authoritative outcome
rules. The scope records the run's requested/authorized result kind and does not by itself
make the task delivered. Its manifest binds the brief, submission, execution, and verification
fingerprints. A `current_result` retained beside a newer `ready_for_verify` submission is
historical-latest evidence, not permission to treat the new submission as delivered. A
terminal `delivered` state is valid only when the pointer and its manifest match the current
brief/submission/execution identities and its scope/axes satisfy §9.

Every authoritative result is retained under its original run. The per-backend archive
rule keeps results separate and never overwrites one backend's run with another's. Selecting another backend creates a
new authoritative run and, only after Verify, a new `current_result`; old backend results
remain immutable. Simulator and NPU evidence, metrics, and comparisons are never mixed,
converted, or aggregated. Generated driver/oracle hashes remain in the run integrity
manifest but do not redefine content comparability.

Top-level `RESULT.md` is a Verify-authored, byte-identical convenience copy of the file
named by `current_result`. It has no routing authority. When `current_result=null`, the
normal top-level RESULT state is absence. Publication and mismatch repair are defined in
§10.5; an old terminal-looking RESULT can never reopen Implement or terminate a task by
itself.

## 3. Minimal STATE schema

```json
{
  "state_revision": 0,
  "task_id": "...",
  "status": "ready_for_verify",
  "next_stage": "verify",
  "brief": {"revision": 1, "sha256": "..."},
  "submission": {
    "id": "...",
    "root": "/absolute/task-or-staged-submission",
    "code_sha256": "...",
    "config_sha256": "..."
  },
  "execution": {
    "backend": "simulator",
    "device_profile": "Ascend950PR_9599",
    "compilation_arch": "c310",
    "host_backend": "torch",
    "tensor_residency": "cpu",
    "device_id": null
  },
  "current_result": null,
  "active_reports": [],
  "resume_state": null,
  "pending_publication": null,
  "counters": {
    "local_strikes": 0,
    "structural_reissues": 0,
    "uncertain_reductions": 0
  }
}
```

### 3.1 Normal initial, no-brief, and pre-candidate nullability

The initial task revision is 0. Before the first candidate, `submission` is `null` and is
valid for `ready_for_implement` and other pre-candidate states (`needs_design`,
`needs_user_input`, `infeasible`, and `out_of_scope`). A `ready_for_implement` STATE still
requires its complete brief and selected execution. `ready_for_verify` requires a real
submission, and `delivered` requires a matching `current_result` for the current
brief/submission/execution identities.

`brief` is `null` for pre-brief `needs_user_input` and for Design-published `infeasible` or
`out_of_scope` when no brief was published. `execution` is `null` when no valid execution has
been selected. `current_result` is `null` until an authoritative result exists. These normal
no-brief/pre-candidate/no-result shapes are valid by design, not integrity quarantine. The
recovery-only null clause in §11 applies solely to an unparseable/corrupt recovery STATE; it
does not forbid normal no-brief or pre-candidate states and never relaxes fail-closed handling
of corrupt content.

`state_revision` is a monotonically increasing integer within `task_id`. Every accepted
STATE publication increments it, including projection repair and resume restoration;
restoring an overlay never rewinds this counter. Every staged transaction, including the
first transaction, uses `pending_publication`: pending revision = previous revision + 1 and
**final revision = pending revision + 1 = previous revision + 2**. A single-write repair
increments the revision by exactly 1 and does not use staged-transaction arithmetic. Hashes
are lowercase SHA256 hex. `brief.revision` is monotonic within a task. Counters and active
report metadata live in STATE, not in the brief.

`next_stage` is one of `design`, `implement`, `verify`, or null. `next_stage:null` means
terminal or blocked. The only exception to ordinary stage dispatch is a typed repair or
explicit environment preflight authorized below; it cannot produce ordinary candidate
work while `next_stage` is null.

`active_reports[]` entries have exactly the required routing fields:

```json
{
  "id": "q-output-dtype",
  "path": "runs/reports/q-output-dtype/report.json",
  "sha256": "<sha256-of-report.json>",
  "kind": "question",
  "next_owner": "design",
  "answered": false
}
```

The allowed active kinds are `question`, `candidate_ready`, `local_defect`,
`structural_evidence`, `contract_defect`, `uncertain_triage`, `no_progress_stop`,
`quarantine`, and `tune_summary`. `answered` is required and boolean only for a question;
it is absent for other kinds. `next_owner` is `design`, `implement`, or `verify` in this
patch. `tune_summary` is reserved audit metadata for the separate Tune patch and cannot
activate a Tune stage in Patch 2.

The report body binds its own `id`, `kind`, relevant brief/submission hashes, evidence,
and producer's recommended owner. The STATE entry's `next_owner` is the current routing
overlay and can change after Verify classification without editing the immutable body.
Only `answered` and `next_owner` may change in an existing active entry; `id`, `path`,
`sha256`, and `kind` are stable. Report content never outranks this STATE metadata.

`resume_state` is either null or `{operation, previous, details?}`. `previous` is the
complete exact pre-suspension STATE snapshot (apart from the later monotonic revision on
restore), and `operation` identifies the suspended work. `pending_publication` is either
null or the transaction defined in §10. It is recovery metadata, not a second routing
authority.

## 4. Entry, validation, and deterministic route reduction

Every Design, Implement, or Verify owner begins with the same procedure. A skill invoked
for a different stage does not create its own routing artifact: it performs only an
owned repair, or hands control to the owner derived here.

1. **Parse and authenticate STATE.** Validate schema, paths, current file hashes,
   submission ID, active report hashes/kinds/identity bindings, current-result pointer,
   and overlay/transaction structure. Unknown or corrupt authoritative STATE follows the
   fail-closed quarantine procedure in §11; it never falls through to Implement or
   ordinary pending reconciliation.
2. **Honor integrity quarantine.** If STATE is already `quarantined`, perform only the
   typed repair and Verify revalidation. A preserved pending transaction remains bound
   but is not advanced until its corrupt/unknown content is repaired.
3. **Reconcile a valid pending publication.** Otherwise, a valid `pending_publication`
   has precedence over every ordinary `status`/`next_stage` and active report. Finish the
   fixed transaction (or explicitly repair/roll it back through the transaction rules)
   before any new stage work or measurement.
4. **Honor valid terminal state.** Valid `delivered`, `stopped`, `infeasible`, and
   `out_of_scope` permit no ordinary work; only explicit reopen or the fail-closed integrity
   quarantine below applies. Old reports cannot reopen them.
5. **Apply the question barrier.** Any current valid question with `answered=false`
   projects `status=needs_user_input,next_stage=null`, regardless of ready, defect,
   retry, or environment records. It blocks all ordinary work. Pending reconciliation,
   quarantine repair, and an explicitly requested environment preflight are consistency
   repairs only and cannot publish a candidate verdict behind the barrier. After the
   user answer is recorded in `request.md`, change only the STATE question overlay to
   `answered=true`; an answered question routes Design as below. Never edit its report.
6. **Reduce overlays and all remaining active reports.** Use the precedence below,
   independent of array order, filename, scan order, and the previously stored status.
7. **Repair a stale projection.** If valid contents derive a different ordinary route
   than the stored `status`/`next_stage`, atomically update only that projection and
   increment `state_revision`. A deliberately stale `needs_implement` beside a current
   structural report therefore routes Design, not Implement.
8. **Reconcile orphaned records and RESULT, then re-reduce.** Apply §10.5 and §11 before
   dispatch. If any report was attached, any projection changed, or RESULT repair
   quarantined/restored state, repeat steps 1–8 until a stable valid route is reached;
   only then dispatch that owner.

After terminal/quarantine and question handling, apply the §7 cap gate to every would-be
structural, local, or uncertain handoff. An exhausted cap cannot select Design/Implement
or more triage: attach/preserve `no_progress_stop,next_owner=verify`, derive
`ready_for_verify/verify`, and let Verify publish `stopped` with the required receipts.
This anti-thrashing barrier precedes the ordinary owner rows below.

The remaining multi-report precedence is:

| Precedence | Current active condition | Derived status / next_stage | Reports not selected |
|---|---|---|---|
| 1 | `environment_failed` overlay | `environment_failed` / `verify`, gated by explicit user remediation and preflight | Preserve all reports and exact `resume_state` |
| 2 | answered question | `needs_user_input` / `design` | Keep every other report active until its own resolution |
| 3 | `structural_evidence` or `contract_defect` with `next_owner=design` | `needs_design` / `design` | Keep local, verification, and ready reports active |
| 4 | `local_defect` with `next_owner=implement` | `needs_implement` / `implement` | Keep structural-resolved successors and other reports accounted for |
| 5 | `uncertain_triage` with `next_owner=verify` | `verify_retry` / `verify` | Candidate and defects remain preserved |
| 6 | `structural_evidence` with `next_owner=verify` | `ready_for_verify` / `verify` for classification | No direct Implement→Design shortcut |
| 7 | `no_progress_stop` with `next_owner=verify` | `ready_for_verify` / `verify` for the cap/terminal decision | Do not silently turn it into another local handoff |
| 8 | `candidate_ready` with `next_owner=verify` | `ready_for_verify` / `verify` | Other active reports retain their precedence |
| 9 | sole informational `tune_summary` | No Tune route in Patch 2; retain the valid base producer state | It is never a measurement or promotion authority |

Within one precedence row, all reports remain active and the owner is the same. Process
same-owner reports by lexicographic `id` only for deterministic audit order, never by
report directory order. Conflicting candidate identities, duplicate IDs, invalid owner /
kind combinations, or stale active identity bindings are STATE/report integrity defects
for Verify; they must not be resolved by picking the newest filename. A report for an
old brief/submission can be superseded only with an explicit receipt and cannot route
the current submission.

The producer's base state applies when no higher-priority barrier/report exists. In
particular, after a structural issue is resolved, a still-current local defect changes a
provisional `ready_for_implement` projection to `needs_implement/implement`; neither
report is silently discarded.

## 5. Complete producer → status/next table

The table defines the only producer transitions. Publication is always through §10.
“Report” means an immutable body under `runs/reports/` plus the stated active STATE
entry. A producer does not invent a local precedence rule.

| Producer and completed condition | Persisted `status` | `next_stage` | Required report/identity effect |
|---|---|---|---|
| Design publishes a complete new or structurally reissued brief | `ready_for_implement` | `implement` | Bind new brief hash/revision and the staged submission when one exists (`null` before the first candidate); retain still-current unrelated reports |
| Design publishes a non-structural reopen revision with unchanged code/config that needs only fresh Verify | `ready_for_verify` | `verify` | New brief identity, same code/config; no Implement synchronization |
| Implement accepts a complete brief and produces a compile/smoke-tested candidate | `ready_for_verify` | `verify` | `kind=candidate_ready,next_owner=verify`; new code/config/submission identity |
| Implement cannot satisfy structure without changing the brief and supplies evidence | `ready_for_verify` | `verify` | `kind=structural_evidence,next_owner=verify`; Verify must classify before Design |
| Implement exhausts the local no-progress rule | `ready_for_verify` | `verify` | `kind=no_progress_stop,next_owner=verify`; no further local change |
| Implement finds an absent, hollow, contradictory, or unknown-route brief before candidate structural work | `needs_design` | `design` | `kind=contract_defect,next_owner=design`; no guessed structure |
| Verify classifies a local or `invalid_submission` host/configuration defect | `needs_implement` | `implement` | `kind=local_defect,next_owner=implement`; candidate preserved for reproduction |
| Verify classifies structural or brief-contract evidence | `needs_design` | `design` | `kind=structural_evidence` or `contract_defect`, `next_owner=design`; full reissue required |
| Verify invalidates its own oracle/driver/procedure or needs uncertain reduction | `verify_retry` | `verify` | `kind=uncertain_triage,next_owner=verify`, with body reason `invalid_verification` or `uncertain_classification`; no code change |
| Verify suspends retryable measurement with correctness preserved | `verify_retry` | `verify` | Exact `resume_state.operation=measurement`; same brief/submission; no candidate defect |
| Any stage records unavailable required environment | `environment_failed` | `verify` | Exact `resume_state`; no new correctness/measurement result; explicit remediation/preflight required |
| Design needs a user-only semantic/objective answer | `needs_user_input` | `null` while unanswered | `kind=question,next_owner=design,answered=false`; no partial brief |
| User supplies the recorded answer | `needs_user_input` | `design` | Change only STATE to `answered=true`; immutable question and other reports remain |
| Design proves installed infeasibility | `infeasible` | `null` | Preserve installed contradiction and smallest relaxation in an inactive terminal report; no brief |
| Design receives a request outside new-operator Design | `out_of_scope` | `null` | Preserve scope reason; profile/backend/novelty is not such a reason |
| Verify accepts the requested scoped outcome | `delivered` | `null` | Publish authoritative RESULT/current_result in the same transaction; supersede old active defects with receipts |
| Verify exhausts a no-progress/reissue/triage/mandatory-measurement policy | `stopped` | `null` | Publish terminal RESULT when applicable; supersede, do not falsely resolve, active defects |
| Integrity owner detects unknown/corrupt authoritative state or pending staged content | `quarantined` | `null` | `kind=quarantine` with typed `next_owner`; fail closed and preserve evidence |

`ready_for_implement` is the ordinary state for a new brief. It is not emitted merely to
reset counters. `ready_for_verify` is also deliberately used for Implement's candidate,
structural-evidence, and no-progress handoffs; their `active_reports.kind` distinguishes
why Verify is entered. Invalid and uncertain Verify attempts use `verify_retry` and
`uncertain_triage`, never a candidate defect.

## 6. Question and report lifecycle

### 6.1 Open and answered questions

A question body contains a nonempty user-language question, `id`, `kind=question`, the
current brief hash when one exists, and `next_owner=design`. Its active entry starts
`answered=false`. While open, candidate-ready and defect reports remain intact but cannot
route. Record the user's exact answer in `request.md`, then atomically set only the STATE
entry to `answered=true`, set the projected `next_stage=design`, and increment the state
revision. Do not edit `report.json`, manufacture an answer, resolve unrelated reports, or
change candidate/brief hashes. Design consumes all current answered questions and the
original request before publishing a successor; only that successor transaction may
supersede the answered entries.

### 6.2 Defects and triage

Every defect/triage body contains its relevant brief revision/hash, code/config or
submission hashes, task/variant, exact command and environment/cache identity, minimal
reproducer, first failure and preserved log, actual configuration, attempted hypotheses
and outcomes, and a stable `failure_signature` when it is a local/no-progress defect.
Counters are read from STATE and are not duplicated as authoritative brief/report
fields.

An old report is superseded or resolved only by a new immutable receipt linked to the
successor transaction. A structural resolution does not resolve a coexisting local
defect. An invalid Verify attempt changes no operator/config/brief bytes and creates no
implementation defect. A no-progress report is not a candidate-ready assertion and must
receive Verify's terminal/cap decision.

## 7. STATE counters and cap accounting

The authoritative counters are:

- `local_strikes`: consecutive failed, hypothesis-driven local changes for the current
  `failure_signature`;
- `structural_reissues`: complete structural brief reissues in this task;
- `uncertain_reductions`: concrete reproducer-reduction and validity rechecks in the
  current uncertain episode.

Implement increments `local_strikes` after a failed same-signature local hypothesis. A Verify
`local_defect` with the same `failure_signature` for the last handed-off candidate also counts
as one unsuccessful local change before the next hypothesis. Record that strike exactly once
before Implement selects its next hypothesis; do not double-count a change Implement already
counted. Design increments `structural_reissues` only for a structural reissue, not for an
execution-only or non-structural performance-contract revision. Verify increments
`uncertain_reductions` after each reduction attempt and resets that episode counter only
after successful classification. Caps are checked before another corresponding handoff:
another local handoff is forbidden when `local_strikes >= 2`; a structural reissue is
permitted only while `structural_reissues < 2`; and another uncertain reduction is
permitted only while `uncertain_reductions < 2`. Thus at most two failed same-signature
local hypotheses precede a no-progress handoff, at most two full structural reissues are
allowed per task, and at most two reductions are allowed per uncertain episode.
Exhaustion routes through Verify to `stopped` and supersedes every active defect with a
receipt.

**`local_strikes` resets iff (1) the local `failure_signature` changes, or (2) an
authoritative Verify records correctness `PASS`.** It does not reset on a
`ready_for_verify` or `ready_for_implement` handoff, a candidate/config write, a brief
revision by itself, an environment resume, or a terminal reopen by itself. A fresh
`task_id` starts new counters. The signature before/after and reset reason are recorded
in the transition receipt so the reset is auditable.

## 8. Generalized resume overlays

A suspension stores the exact prior STATE in `resume_state.previous`, including brief,
submission, execution, current_result, active_reports, counters, status, and next_stage.
The snapshot has no nested pending transaction: pending reconciliation always finishes
first. The outer state preserves the same identities and active reports while adding
`resume_state`. State revisions still increase on each actual STATE publication.

| Suspension | Permitted work while suspended | Successful resume | Failed/blocked retry |
|---|---|---|---|
| `environment_failed`, operation `environment` or the exact stage operation | No candidate edit, correctness verdict, or measurement. Only Verify performs preflight after explicit user remediation. | Restore the exact previous routing/identity/report/counter state, clear the overlay, and increment only the monotonic state revision. Re-evaluate environment/comparability evidence without silently changing backend. | Keep the overlay and previous state intact; emit no result/ticks and do not discard defects. |
| Invalid Verify, operation `verification` | Correct only Verify-owned oracle/driver/procedure. Operator/config/brief remain unchanged. | Re-run the exact suspended operation against the same identities, then publish its new valid classification. | Remain `verify_retry`; never relabel this as a candidate defect. |
| Uncertain triage, operation `uncertain_triage` | Perform one bounded reduction/validity recheck at a time and update the STATE counter. | Publish the classified local/structural/contract transition, or the cap-driven stop. | Remain `verify_retry` within the task's policy; do not guess an owner. |
| Measurement, operation `measurement` | Retry only the task-contract measurement; retain independent correctness `pass`, candidate, and brief revision. | Clear the overlay with the new measurement result and apply the scoped outcome matrix. | After the task's retry policy, apply §9; never create a local candidate defect from noise alone. |

Restoring an environment overlay is not a generic new Verify successor: if the previous
state was `needs_implement/implement` with a local defect, exactly that state, report,
submission, and counters return. An old defect is never revived when the previous state
was terminal; terminal validation happens before resume.

## 9. Outcome axes and scoped terminal results

Authoritative run RESULT/evidence keeps these axes independent:

| Axis | Allowed values |
|---|---|
| `submission` | `valid`, `invalid_submission`, `not_checked` |
| `compile` | `not_run`, `pass`, `failed`, `not_applicable` |
| `execution` | `not_run`, `pass`, `failed`, `unavailable`, `not_applicable` |
| `correctness` | `not_checked`, `pass`, `fail`, `not_applicable` |
| `measurement` | `not_requested`, `measured`, `inconclusive`, `unavailable`, `failed`, `not_applicable` |
| `comparison` | `not_requested`, `not_applicable`, `accept`, `reject`, `inconclusive` |

Patch 2 comparison is informational and cannot produce a promotion verdict;
`accept|reject` belongs only to the later Tune comparison mode.

### 9.1 Canonical `current_result.scope` and scoped outcomes

Every non-null `current_result` and its authoritative RESULT use exactly one of the four scope
tokens below. A retry preserves the requested/authorized scope; a retained historical-latest
pointer does not transfer its outcome to another submission. A terminal `delivered` transition
is valid only when the current result's scope, axes, identities, and evidence satisfy its row:

| `current_result.scope` | Required authoritative evidence and outcome boundary |
|---|---|
| `compile_only` | `compile=pass` for every required specialization, under the pre-authorized compile-only limitation. Execution may be `not_run`, `not_applicable`, or `unavailable` only as that limitation permits; `correctness=not_applicable` and normally `measurement=not_applicable`. No runtime execution, numerical correctness, or performance claim is created, and a failed compilation is not delivered. |
| `correctness` | Valid submission, required compile/execution pass, and `correctness=pass` for every required variant/output/guard. Measurement is not required and may be `not_requested` or `not_applicable`; no performance claim is made. A performance-request fallback may use this scope only under the explicit original-task permission below. |
| `performance` | Correctness pass plus `measurement=measured` and comparable evidence for every required variant and metric scope under identical applicable execution/verification contracts. A zero-launch `not_applicable` variant must be explicitly outside the required performance set. `measured` but incomparable evidence and every unavailable, failed, inconclusive, not_requested, or not_applicable measurement are insufficient. Patch 2 comparison remains informational and never promotes. |
| `validation_only` | Explicitly marked evidence from an available-but-unvalidated NPU plus separate user consent for this limited outcome. It is never a supported PASS, never authoritative performance, and never a substitute for NPU procedure acceptance or supported correctness delivery. NPU `not_run` supplies no such result and cannot be relabelled PASS. |

The scope token does not collapse the six axes or create another lifecycle status. In particular,
`delivered/scope=validation_only` remains explicitly unsupported, and a nonterminal authoritative
result may be retained as `current_result` without making its submission delivered.

Correctness `pass` survives measurement noise, unavailability, or inconclusiveness. Do
not average away deviations, selectively discard samples, or turn a valid environment /
host-noise result into an implementation defect. Retryable measurement inconclusive
becomes `verify_retry` with `resume_state`, unchanged candidate, and unchanged brief
revision. After the task-specific measurement retry policy:

- mandatory performance scope produces `stopped` if comparable measurement is still
  unavailable/inconclusive;
- `delivered/scope=correctness` with an explicit performance limitation is allowed only
  when the original task permits correctness-only delivery;
- `delivered/scope=performance` is forbidden without comparable measured evidence for
  every required variant and scope.

Compile-only delivery has no runtime correctness claim. Correctness-only delivery does
not require measurement. A slower correct result remains correct; it is not silently
rerouted as a local defect.

## 10. Atomic staged publication and reconcile

Every successor—including a brief reissue, candidate handoff, Verify RESULT update, and
future Tune promotion—uses one transaction. An accepted transition performs no new
measurement merely because it is being reconciled.

### 10.1 Publication sequence

1. **Create immutable staging.** Use a unique `tx_id` and
   `runs/publications/<tx_id>/`. Materialize full successor byte copies of every applicable
   artifact, even when unchanged. The staged successor contains brief/final STATE as
   applicable; operator/config may be absent until Implement, and are required once a real
   candidate submission exists. The first Design transaction therefore normally stages only
   `brief.md` and final `STATE.json`, with `submission:null`. Include staged `RESULT.md` and
   hash-bound evidence pointers when the successor changes the current result. Materialize
   `STATE.json` inside staging as the exact final STATE with `pending_publication=null`, new
   submission/current_result as applicable, and final revision = pending revision + 1 =
   previous revision + 2. All hashes and the complete final transition are known before any
   destructive overwrite. Flush and fsync every staged file and the staging directory before
   continuing.
2. **Archive the old incumbent first.** Before overwriting or removing any top-level
   successor artifact, write full byte copies of the old operator/config/brief, the old
   STATE, and old convenience RESULT when present to
   `runs/archive/<tx_id>-incumbent/`, with a hash manifest. Flush and fsync these files
   and their directory. An incomplete archive forbids destructive writes. With no incumbent,
   the archive manifest explicitly records `"incumbent_present": false` and an absent marker
   for each old artifact, including STATE; no destructive incumbent-artifact write is
   required. The first transaction still creates its pending STATE and commits final STATE
   last; it never bypasses staging or pending publication.
3. **Atomically publish the pending STATE.** The top-level STATE retains the old
   submission/current_result and gains:

   ```json
   {
     "pending_publication": {
       "tx_id": "tx-...",
       "staged_root": "runs/publications/tx-...",
       "expected_state": {
         "state_revision": 7,
         "code_sha256": "<old-code>",
         "config_sha256": "<old-config>"
       },
       "artifacts": [
         {"path": "operator.py", "sha256": "<new-code>"},
         {"path": "CONFIG.json", "sha256": "<new-config>"},
         {"path": "brief.md", "sha256": "<new-brief>"},
         {"path": "RESULT.md", "sha256": "<new-convenience-result>"},
         {"path": "STATE.json", "sha256": "<exact-final-state>"}
       ]
     }
   }
   ```

   `RESULT.md` is listed only when the final `current_result` is non-null. `STATE.json`
   is always listed and names the staged final commit record; it is not copied in the
   ordinary artifact loop. `expected_state` describes the pre-transaction incumbent and
   its `state_revision`; for the absent-incumbent bootstrap it records revision 0 and
   `"incumbent_present": false`, with null old code/config hashes. The pending STATE revision
   is exactly previous + 1, and the staged final revision is pending + 1 = previous + 2. Also
   record the old brief/result hashes, or their explicit absent markers, in the archive
   manifest so expected old bytes are auditable.
4. **Copy staged artifacts.** For each non-STATE artifact, leave an already matching
   top-level file untouched. Otherwise copy the staged bytes through a same-directory
   per-file temporary file → write → flush → `fsync(file)` → atomic `rename` →
   `fsync(directory)`. RESULT is copied byte-identical from the Verify-authored staged
   result. If final `current_result=null`, remove an old convenience RESULT only after
   its verified archive exists, then fsync the directory.
5. **Commit final STATE last.** Validate every top-level hash and the final result
   pointer, then publish the exact staged final STATE through the same tmp → flush →
   fsync → rename protocol and fsync the task directory. This final commit publishes the
   new submission/current_result and `pending_publication=null`. No ordinary stage work
   occurs before this commit.
6. **Post-commit audit/cleanup.** Write idempotent ledger/resolution receipts and clean
   leftovers only after the final STATE commit. Staging, old reports, and archived runs
   are immutable evidence, not garbage required for routing. A repeated cleanup does not
   repeat verification or measurement.

### 10.2 Reconcile a known pending transaction

A fresh owner performs these checks before ordinary routing:

1. Validate the pending schema, transaction paths, expected old identity, staged final
   STATE, every staged hash, the complete old-incumbent archive, and all result/evidence
   pointers. The final STATE must have `pending_publication=null`, final revision = pending
   revision + 1 = previous revision + 2, artifact-matching brief/code/config/result hashes, a
   recomputed submission ID, and an absolute published `submission.root` when a submission
   exists.
2. Compare each top-level artifact with both staged successor and expected old/archive
   bytes. A matching new file is already complete; a matching old or missing file still
   needs publication. These are **expected mismatch** cases, not automatic quarantine.
3. Copy only mismatched/missing artifacts using §10.1. Never rewrite a matching staged
   file. If the archive is incomplete and every needed old top-level byte still matches
   `expected_state`, complete and fsync the archive before the first destructive write.
   If old bytes can no longer be reconstructed, quarantine without overwriting.
4. Revalidate all hashes and commit the staged final STATE last. Record zero new
   measurement calls; reconcile **does not repeat** an accepted Verify, smoke run, or
   measurement.
5. Repeating reconcile after the final commit finds `pending_publication=null`, performs
   no copies/verdicts, and leaves hashes unchanged. Repeating it before the final commit
   performs only still-missing steps. Post-commit leftover superseded files are inert.

A third, unknown top-level hash, corrupt staged bytes, an inconsistent final STATE, or
an unreadable archive is not an expected mismatch. Stop that transaction and quarantine
with the typed owner in §11; never overwrite unknown user bytes or route around the
transaction. Rollback, when explicitly selected instead of completion, is itself a new
fully staged transaction from the verified archive. Simply deleting `pending_publication`
or archiving the transaction is forbidden.

### 10.3 Crash boundaries covered by this protocol

The protocol defines recovery for a stop after any staged file, archive file, pending
STATE, individual top-level artifact, RESULT, final STATE, or cleanup write. A stop after
archive but before pending leaves the top-level incumbent untouched and the archive
inert. A stop after an immutable report but before its STATE attachment leaves an orphan
handled by §11. Materialized fixtures can test these transitions, but only real external
crash injection can establish crash-acceptance evidence.

### 10.4 Valid orphan publication

An unreferenced `runs/publications/<tx_id>/` directory has no routing power. Its stage
owner may re-attach it only after validating every full-successor/final-state hash, the
expected old identity against current STATE, and the ability to archive the incumbent.
The owner then performs the same archive-first pending publication; it does not copy an
orphan directly. Unknown, incomplete, or corrupt orphan publications remain inert and
never trigger overwrite or routing.

### 10.5 RESULT convenience reconciliation

Apply these rules only after STATE and pending-transaction validation:

- Valid `current_result`, missing/mismatched top-level RESULT: Verify restores a
  byte-identical copy from the authoritative run through the atomic file protocol. An
  expected mismatch already listed in pending is repaired by that transaction instead.
- Null `current_result`, stale top-level RESULT: its terminal/status/hash claims have no
  routing power. Verify owns an integrity diagnosis and quarantine report, preserves and
  archives the stale bytes, and never reopens Implement. If STATE and current artifacts
  are otherwise valid, Verify may close that diagnosis with the top-level RESULT absent
  and resume the STATE-derived stage; otherwise the task remains `quarantined`.
- Missing/hash-mismatched authoritative `current_result.path`, a mismatched authoritative
  manifest identity, or an inconsistent STATE/RESULT pair: `quarantined` with Verify
  repair ownership. Do not reconstruct an authoritative result from the convenience copy.
- **Post-delivered Verify-owned integrity failure:** discovering invalid Verify-owned
  driver/oracle/evidence/RESULT integrity after `delivered` transitions to `quarantined` with
  `next_owner=verify`, preserving the delivered bytes and report as evidence. A silent
  `delivered` → `delivered` transition is forbidden, including when a replacement RESULT is
  written. Only after typed repair and fresh Verify revalidation may an explicit valid
  producer transition publish a new result.
- A stale terminal RESULT beside valid `ready_for_verify` STATE can therefore route
  Verify only after report reconciliation, and can never redefine the submission or
  directly reopen Implement. This preserves the old fail-closed no-Implement behavior
  while removing RESULT's former routing authority.

## 11. Quarantine, typed repair, and orphan reports

Unknown/corrupt authoritative STATE, an active report reference, a pending transaction,
or an authoritative current_result fails closed. Preserve the original bytes under a new
quarantine/archive record before repair. Publish `status=quarantined,next_stage=null`
with an active `kind=quarantine` report containing the reason, offending path/hash, valid
pre-quarantine snapshot when available, and typed `next_owner`. If STATE cannot be
parsed, Verify is the default recovery owner and first preserves the bytes before
creating a minimal quarantine STATE; no other skill guesses a route. For an
unparseable/corrupt recovery STATE only, unrecoverable `brief`, `submission`, `execution`,
and `current_result` fields may be null, `task_id` may be `unresolved-task`, and counters may
start at zero; `state_revision` is one, both overlays are null unless a valid pending
transaction was recovered, and the quarantine report is active. This recovery-only null clause
does not forbid normal no-brief or pre-candidate states, whose §3.1 shapes remain valid.
Normal schema/identity validation resumes as soon as a valid prior or repaired identity is
available; malformed or corrupt content always remains fail closed.

Repair ownership follows the artifact type:

| Artifact requiring content repair | Owner | Boundary |
|---|---|---|
| `operator.py` or `CONFIG.json`, including staged copies | Implement | Verify never edits these files; preserve corrupt bytes and transaction evidence |
| `brief.md`, including a staged brief | Design | Reissue the complete contract when structural content changes |
| `STATE.json`, `RESULT.md`, `report.json`, final-state/commit metadata, or result/report manifests | Verify | Repair state/report metadata or restore a Verify-authored convenience copy |

The quarantine report's `next_owner` authorizes only that repair while ordinary
`next_stage=null`. The repair owner cannot clear its own content repair unilaterally:
Verify revalidates all identities/hashes and publishes either the exact valid suspended /
pre-quarantine state or a new explicit producer transition. For corrupt staged
operator/config/brief content, immutable staging is never edited in place. The required
sequence is rollback from the verified archive as a new transaction, then typed-owner repair
in a separate new immutable staged successor, then fresh Verify revalidation before ordinary
routing resumes. The original pending bytes remain bound as evidence throughout diagnosis and
rollback; only that new rollback transaction may retire the old pending reference. Old defects,
ready reports, and terminal-looking convenience files cannot fall through and gain routing
power. A valid terminal or quarantine state never resumes ordinary work merely because a stale
defect exists.

At stage entry, inspect `runs/reports/*/report.json` only for unattached records. A valid
orphan question must be re-attached after full checks: normalized expected path, unique
ID matching its directory/body, supported kind, finite strict JSON, current brief hash,
nonempty question, and `answered=false`. Compute its SHA256 from the actual bytes, attach
it in a new STATE revision, and apply the open-question barrier. Other valid current
reports/publications may likewise be re-attached by their stage owner after complete
hash/identity checks.

An unknown-kind, malformed, hash-inconsistent, stale-identity, or otherwise corrupt
**unreferenced orphan** remains inert: do not attach it, give it routing power, execute
it, or let it quarantine an otherwise valid STATE. This inert-orphan rule does not apply
to corrupt content referenced by STATE or `pending_publication`, which is authoritative
and follows quarantine above.

## 12. Terminal behavior and explicit reopen

Valid `delivered`, `stopped`, `infeasible`, and `out_of_scope` have `next_stage=null`.
Entering `delivered` or `stopped` supersedes every remaining active defect with an audit
receipt; a crash beside an old report cannot make it active again. `quarantined` is
fail-closed until the typed repair and Verify revalidation complete. No terminal state
is left by an old question, defect, RESULT, report scan, candidate hash mismatch, or new
candidate alone. In particular, a post-delivery Verify-owned integrity failure enters
quarantine as §10.5 specifies; silent delivered→delivered repair or replacement is never a
valid terminal transition.

An **explicit reopen** requires a new user request recorded in `request.md` and a new
STATE transition; it is never inferred from artifacts:

- `delivered` plus an explicit execution-context change routes `ready_for_verify` for the
  unchanged submission, with the newly selected execution context and a fresh eligible
  Verify. If the brief's requested execution text must change, Design first records a
  non-structural revision; unchanged code/config still skips Implement.
- An explicit performance request on delivered/stopped work requires a complete brief
  performance contract and eligible baseline. If the contract is absent or incomplete,
  Design publishes a new **non-structural** brief revision. With unchanged code/config,
  route `ready_for_verify`, not Implement; `structural_reissues` does not increase and a
  fresh baseline is mandatory.
- Changed semantics, structure, or a local code/configuration request requires the
  appropriate new brief/candidate identities and routes `ready_for_implement` when
  Implement synchronization is needed. A brief revision alone does not reset counters.
- `infeasible` can be re-evaluated only after an explicit mandatory-specification or
  installed-capability change. `out_of_scope` requires a new in-scope task rather than a
  hidden status flip. `stopped` requires an explicit changed task/plan; old no-progress
  reports remain historical. Quarantine follows repair, not ordinary reopen.

An explicit reopen archives/supersedes old active records with receipts and preserves
immutable prior runs. Per-backend and cross-contract evidence remains separate; new
delivery always requires the evidence demanded by the newly selected scope.

## 13. Producer write checklist

Before returning control, every stage must be able to answer yes to all applicable items:

1. Did I reconcile STATE/pending/orphans using this file before ordinary work?
2. Did I write only artifacts owned by my stage, leaving Verify unable to edit
   operator/config/brief and Implement unable to write an authoritative RESULT?
3. Are reports immutable under `runs/reports/`, with routing metadata only in STATE?
4. Are all counters in STATE, with no `local_strikes` reset caused merely by a ready
   handoff?
5. Are brief/code/config hashes, recomputed submission ID, absolute `submission.root`,
   execution, and current_result internally consistent?
6. Was every applicable successor artifact staged and the old incumbent archived before any
   destructive write, or did the first transaction record the explicitly absent incumbent?
7. Were all file and STATE writes flushed/fsynced/renamed in the required order, with
   final STATE committed last?
8. Does the resulting `status`/`next_stage` equal the deterministic reduction, including
   open questions, multiple reports, overlays, terminal state, and typed repair?
9. Can repeating reconcile/cleanup return the same hashes without repeating measurement?
10. If anything unknown or corrupt is authoritative, did routing fail closed to the
    typed quarantine owner rather than falling through to old work?
