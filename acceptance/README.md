# Controlled acceptance fixtures

These files are **fixture-local test tooling**, not a production runner, package, sandbox, or
persistent lifecycle. The ordinary session workspace remains `brief.md`, `operator.py`, and
`test_operator.py`. Nothing in this directory is published by a child session or installed into
CANN. No package installation, Tune, performance claim, or backend substitution is involved.

## Commands

Run the complete stdlib unit suite from the repository root:

```bash
python3 -m unittest acceptance.vector_add.test_controls -v
```

Run the controlled process matrix with a caller-selected positive timeout. The unit adapter is
created in the external evidence directory and uses no installed simulator:

```bash
export PYASC_UNIT_TIMEOUT_SECONDS=2  # the caller selects this per run; there is no default
python3 acceptance/vector_add/run_controls.py unit --evidence-dir "$ACCEPTANCE_EVIDENCE/unit"
```

Only the acceptance owner runs the installed simulator matrix, after configuring the actual CANN
environment and selecting a timeout from its own preflight:

```bash
python3 acceptance/vector_add/run_controls.py simulator \
  --python "$PYASC_PYTHON" \
  --timeout-seconds "$VERIFY_TIMEOUT_SECONDS" \
  --evidence-dir "$ACCEPTANCE_EVIDENCE/fixture"
```

Run real scratch-publication and fault-injection controls separately:

```bash
python3 acceptance/vector_add/run_controls.py publication \
  --evidence-dir "$ACCEPTANCE_EVIDENCE/publication"
```

Every simulator process receives `PYASC_CACHE_DIR`, `CAMODEL_LOG_PATH`, `TMPDIR`, and
`ASCEND_PROCESS_LOG_PATH` inside its selected evidence directory. Evidence stays outside the
repository. Each process record retains argv, raw exit/signal/timeout status, complete captured
stdout/stderr, and that invocation's parsed terminal markers and AC lines. Nested unknown-variant
process records retain the same fields. A simulator trailer after the last test-owned marker is
non-authoritative output; candidate stdout/stderr is replayed only with `CANDIDATE_` prefixes.

All bad candidates are materialized under the evidence run's sibling-temp workspace. The tested
good `operator.py` is never rewritten. No bad case invokes publication. The parent gate compares
brief and embedded declarations with exact reported `(AC, variant)` pairs, permits only declared
N/A pairs, and never replaces an earlier candidate/process/Verify failure with a coverage result.
Publication uses the tested source and test hashes, an exclusive hidden sibling temp, and exactly
one `os.replace`. Pre-replace faults preserve the old destination; post-replace read/hash faults
report unconfirmed publication without rollback.

## Claim boundary

| Status | Required evidence |
|---|---|
| `text_only_unverified` | Default before controlled execution. Creating fixtures, passing unit tests, or reading documentation does not advance this status. |
| `simulator_fixture_verified` | The actual installed simulator/profile has completed every required positive and negative fixture case with raw evidence, followed by passing AC/identity/audit and publication controls. Unit-adapter results alone never qualify. |
| `skill_episode_accepted` | A separate fresh-context Design → Implement → Verify episode for `episode/request.md` has actual supported PASS, complete AC and tool/session audits, and parent scratch publication whose destination hash equals the tested hash. Fixture success is not a substitute. |

The claim remains limited to the recorded request, editable build content, simulator, profile, and
host backend. It establishes no NPU support, hardware performance, simulator performance,
consumer-wheel behavior, or portability to other operators.
