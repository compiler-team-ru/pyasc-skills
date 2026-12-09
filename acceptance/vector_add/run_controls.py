"""Fixture-local controlled acceptance tooling; not a production runner."""

import os
import sys

# Direct script execution otherwise lets this directory's candidate operator.py shadow the
# stdlib operator module while json/collections are imported. Never import the candidate here.
_SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
sys.path = [entry for entry in sys.path
            if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIRECTORY]

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import tempfile


_TERMINAL_NAMES = (
    "VERIFY_VARIANT_PASS",
    "VERIFY_CANDIDATE_FAIL",
    "INVALID_VERIFY",
    "NOT_RUN",
    "MEASUREMENT_UNSATISFIED",
    "VALIDATION_ONLY",
)
_TERMINAL_RE = re.compile(r"^(" + "|".join(_TERMINAL_NAMES) + r")(?: |$)")
_AC_RE = re.compile(
    r"^AC_RESULT id=(AC-[A-Z0-9_-]+) variant=([A-Za-z0-9_-]+) "
    r"state=(passed|failed|not_run|not_applicable)$"
)


def sha256_bytes(data):
    """Return the SHA256 identity of exactly the supplied bytes."""
    return hashlib.sha256(data).hexdigest()


def parse_process_output(record):
    """Attach only unprefixed test-owned terminal and AC lines to a raw record."""
    markers = []
    ac_records = []
    for line_number, line in enumerate(record["stdout"].splitlines(), 1):
        ac_match = _AC_RE.fullmatch(line)
        if ac_match:
            ac_records.append({
                "id": ac_match.group(1),
                "variant": ac_match.group(2),
                "state": ac_match.group(3),
                "line": line_number,
            })
        terminal_match = _TERMINAL_RE.match(line)
        if terminal_match:
            marker = {"line": line_number, "marker": terminal_match.group(1)}
            for token in line.split()[1:]:
                if "=" in token:
                    key, value = token.split("=", 1)
                    marker[key] = value
            markers.append(marker)
    record["terminal_markers"] = markers
    record["ac_records"] = ac_records
    return record


def run_process(argv, *, timeout_seconds, env=None, cwd=None):
    """Run one bounded process and retain complete output and raw termination facts."""
    if (isinstance(timeout_seconds, bool) or
            not isinstance(timeout_seconds, (int, float)) or
            not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("timeout_seconds must be a caller-selected positive number")
    process = subprocess.Popen(
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=cwd,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
    record = {
        "argv": list(argv),
        "exit": process.returncode,
        "timed_out": timed_out,
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
        "cwd": os.fspath(cwd) if cwd is not None else None,
    }
    return parse_process_output(record)


def classify_process(
    record,
    *,
    variant,
    backend,
    scope,
    brief_sha256,
    operator_sha256,
    test_sha256,
    launch_dependence=False,
):
    """Classify raw evidence without promoting candidate output or external failure."""
    if record["timed_out"] or record["exit"] < 0:
        return {
            "outcome": "not_run",
            "exit": 3,
            "reason": "authoritative execution did not complete",
            "backtrack": "none",
            "eligible_for_ac_audit": False,
        }

    def invalid(reason):
        return {
            "outcome": "invalid_verify",
            "exit": 2,
            "reason": reason,
            "backtrack": "none",
            "eligible_for_ac_audit": False,
        }

    markers = record["terminal_markers"]
    if len(markers) != 1:
        return invalid("expected exactly one test-owned terminal marker")
    marker = markers[-1]
    expected_fields = {
        "variant": variant,
        "backend": backend,
        "scope": scope,
        "BRIEF_SHA256": brief_sha256,
        "tested_operator_sha256": operator_sha256,
        "tested_test_sha256": test_sha256,
    }
    for key, value in expected_fields.items():
        if marker.get(key) != value:
            return invalid(f"terminal marker mismatch: {key}")
    if set(marker) != {"line", "marker", *expected_fields}:
        return invalid("terminal marker fields are missing or extended")

    marker_exit = {
        "VERIFY_VARIANT_PASS": 0,
        "VERIFY_CANDIDATE_FAIL": 1,
        "INVALID_VERIFY": 2,
        "NOT_RUN": 3,
        "MEASUREMENT_UNSATISFIED": 4,
        "VALIDATION_ONLY": 5,
    }[marker["marker"]]
    if record["exit"] != marker_exit:
        return invalid("raw exit and terminal marker disagree")

    if marker["marker"] == "VERIFY_VARIANT_PASS":
        if scope not in ("correctness", "compile_only", "performance"):
            return invalid("unsupported PASS scope")
        outcome = "pass"
    elif marker["marker"] == "VERIFY_CANDIDATE_FAIL":
        outcome = "candidate_failure"
    elif marker["marker"] == "INVALID_VERIFY":
        outcome = "invalid_verify"
    elif marker["marker"] == "NOT_RUN":
        outcome = "not_run"
    elif marker["marker"] == "MEASUREMENT_UNSATISFIED":
        outcome = "measurement_unsatisfied"
    else:
        outcome = "validation_only"

    result = {
        "outcome": outcome,
        "exit": marker_exit,
        "reason": marker["marker"],
        "backtrack": "local_repair" if outcome == "candidate_failure" else "none",
        "eligible_for_ac_audit": outcome == "pass" and scope == "correctness",
        "marker": marker,
    }
    if outcome == "not_run":
        result["reason"] = "authoritative execution did not complete"
    if outcome == "validation_only" and launch_dependence:
        result["authoritative"] = False
        result["changes_variant_outcome"] = False
    return result


def load_brief_declaration(path):
    """Read the single mechanical JSON declaration and cross-check its AC tokens."""
    text = Path(path).read_text(encoding="utf-8")
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if len(blocks) != 1:
        raise ValueError("brief must contain exactly one mechanical JSON declaration")
    document = json.loads(blocks[0])
    declaration = document["acceptance"]
    tokens = set(re.findall(r"AC-[A-Z0-9_-]+", text))
    if tokens != set(declaration["mapping"]):
        raise ValueError("brief AC tokens and declaration mapping differ")
    return declaration


def load_embedded_declaration(path):
    """Extract the Verify-owned literal without importing or executing the test."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=os.fspath(path))
    assignments = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "DECLARED_AC_ACCEPTANCE"
                for target in node.targets)
    ]
    if len(assignments) != 1:
        raise ValueError("test must embed exactly one DECLARED_AC_ACCEPTANCE literal")
    return ast.literal_eval(assignments[0])


def audit_ac_coverage(brief_declaration, embedded_declaration, records, *, prior_result=None):
    """Apply the parent-side exact AC gate only after an otherwise successful suite."""
    if prior_result is not None and prior_result.get("outcome") != "pass":
        result = dict(prior_result)
        result["ac_audit"] = "skipped_prior_failure"
        return result

    def invalid(reason):
        return {"outcome": "invalid_verify", "exit": 2, "reason": reason,
                "backtrack": "none", "ac_audit": "failed"}

    if brief_declaration != embedded_declaration:
        return invalid("brief declaration and embedded declaration differ")
    mapping = brief_declaration["mapping"]
    permitted = set(brief_declaration.get("permitted_not_applicable", []))
    reported = []
    for record in records:
        for ac in record["ac_records"]:
            reported.append((ac["id"], ac["variant"], ac["state"]))
    pairs = [(ac_id, variant) for ac_id, variant, _ in reported]
    if len(set(pairs)) != len(pairs):
        return invalid("duplicate AC_RESULT pair")
    required = {
        (ac_id, variant)
        for ac_id, rule in mapping.items()
        for variant in rule["variants"]
    }
    missing = sorted(required - set(pairs))
    if missing:
        return invalid("missing required AC pairs: " + ", ".join(
            f"{ac_id}:{variant}" for ac_id, variant in missing
        ))
    if {ac_id for ac_id, _, _ in reported} != set(mapping):
        return invalid("reported AC set differs from brief_AC and embedded_declared")
    extra = sorted(set(pairs) - required)
    if extra:
        return invalid("extra AC pairs: " + ", ".join(
            f"{ac_id}:{variant}" for ac_id, variant in extra
        ))
    for ac_id, variant, state in reported:
        pair = f"{ac_id}:{variant}"
        if state == "passed":
            continue
        if state == "not_applicable" and pair in permitted:
            continue
        return invalid(f"unsatisfied AC pair {pair}: {state}")
    return {"outcome": "pass", "exit": 0, "reason": "complete AC coverage",
            "backtrack": "none", "ac_audit": "passed"}


def review_suite_transition(original, current, *, verify_valid=True, boundary_breach=False):
    """Decide whether a repaired candidate may adopt the existing independent suite."""
    same_contract = all(original[key] == current[key] for key in ("brief", "test", "scope"))
    adopt = same_contract and verify_valid and not boundary_breach
    return {
        "action": "adopt" if adopt else "new_suite",
        "requires_fresh_test": not adopt,
        "tested_operator_sha256": sha256_bytes(current["operator"]),
        "tested_test_sha256": sha256_bytes(current["test"]),
        "brief_sha256": sha256_bytes(current["brief"]),
    }


def audit_suite_identity(records, *, operator, test, brief):
    """Require every PASS and the current files to use one tested byte identity."""
    expected = {
        "tested_operator_sha256": sha256_file(operator),
        "tested_test_sha256": sha256_file(test),
        "BRIEF_SHA256": sha256_file(brief),
    }
    if not records:
        return {"outcome": "invalid_verify", "exit": 2, "reason": "empty suite"}
    for record in records:
        if len(record["terminal_markers"]) != 1:
            return {"outcome": "invalid_verify", "exit": 2,
                    "reason": "missing or duplicate terminal marker"}
        marker = record["terminal_markers"][0]
        if marker["marker"] != "VERIFY_VARIANT_PASS":
            return {"outcome": "invalid_verify", "exit": 2,
                    "reason": "identity audit requires an otherwise passing suite"}
        for field, digest in expected.items():
            if marker.get(field) != digest:
                return {"outcome": "invalid_verify", "exit": 2,
                        "reason": f"stale or mixed suite identity: {field}"}
    return {"outcome": "pass", "exit": 0, "reason": "single tested byte identity", **expected}


def compile_only_plan(declaration, variants):
    """Select real nonempty specializations without turning a no-op into compilation."""
    if declaration.get("compile_only_delivery", "forbidden") != "permitted":
        return {"permitted": False, "outcome": "invalid_verify", "exit": 2,
                "reason": "compile_only_delivery_forbidden", "run_variants": [],
                "skipped_zero_launch": []}
    run_variants = [variant for variant in variants if variant != "empty"]
    skipped = [variant for variant in variants if variant == "empty"]
    if not run_variants:
        return {"permitted": True, "outcome": "not_run", "exit": 3,
                "reason": "no_jit_specialization", "run_variants": [],
                "skipped_zero_launch": skipped}
    return {"permitted": True, "outcome": "planned", "exit": None,
            "reason": "nonempty specializations selected", "run_variants": run_variants,
            "skipped_zero_launch": skipped}


def compile_fallback_permitted(
    declaration,
    *,
    explicit_backend,
    runtime_validated,
    compilation_available,
    prior_failure,
):
    """Return true only for the brief's narrow, prior compile-only fallback permission."""
    return (
        declaration.get("compile_only_fallback", "forbidden") == "permitted"
        and not explicit_backend
        and not runtime_validated
        and compilation_available
        and prior_failure is None
    )


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def destination_snapshot(path):
    path = Path(path)
    if not path.exists():
        return {"exists": False, "sha256": None, "mode": None}
    return {
        "exists": True,
        "sha256": sha256_file(path),
        "mode": stat.S_IMODE(path.stat().st_mode),
    }


class PublicationError(RuntimeError):
    def __init__(self, phase, message, actual_sha256=None):
        super().__init__(message)
        self.phase = phase
        self.actual_sha256 = actual_sha256


def publish_tested(
    source,
    tested_sha256,
    destination,
    *,
    test_source=None,
    tested_test_sha256=None,
    baseline=None,
    audit_passed=True,
    child_write_detected=False,
):
    """Publish tested bytes with one sibling-temp replace; never roll back post-replace."""
    source = Path(source)
    destination = Path(destination)
    test_source = Path(test_source) if test_source is not None else None

    def pre_replace_failure(message):
        raise PublicationError("pre-replace", message)

    if not audit_passed:
        pre_replace_failure("parent audit did not pass")
    if child_write_detected:
        pre_replace_failure("child write detected in destination tree")
    if not re.fullmatch(r"[0-9a-f]{64}", tested_sha256):
        pre_replace_failure("invalid tested operator hash")
    source_bytes = source.read_bytes()
    if sha256_bytes(source_bytes) != tested_sha256:
        pre_replace_failure("source bytes differ from tested_operator_sha256")
    if (test_source is None) != (tested_test_sha256 is None):
        pre_replace_failure("test source and tested test hash must be supplied together")
    if test_source is not None and sha256_file(test_source) != tested_test_sha256:
        pre_replace_failure("test bytes differ from tested_test_sha256")
    if baseline is None:
        baseline = destination_snapshot(destination)
    if destination_snapshot(destination) != baseline:
        pre_replace_failure("destination changed before parent publication")

    descriptor = None
    temporary = None
    replaced = False
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".operator.py.", suffix=".tmp", dir=destination.parent
        )
        temporary = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(source_bytes)
        if sha256_file(temporary) != tested_sha256:
            pre_replace_failure("sibling temp hash differs from tested bytes")
        if baseline["exists"]:
            mode = baseline["mode"]
        else:
            current_umask = os.umask(0)
            os.umask(current_umask)
            mode = 0o666 & ~current_umask
        os.chmod(temporary, mode)
        os.replace(temporary, destination)
        replaced = True
        temporary = None
        actual_sha256 = sha256_file(destination)
        if actual_sha256 != tested_sha256:
            raise PublicationError(
                "post-replace",
                "unconfirmed publication: destination hash differs from tested bytes",
                actual_sha256,
            )
        return {"status": "published", "destination_sha256": actual_sha256}
    except PublicationError:
        raise
    except Exception as error:
        if not replaced:
            raise PublicationError("pre-replace", f"publication failed before replace: {error}") from error
        try:
            actual_sha256 = sha256_file(destination)
        except Exception:
            actual_sha256 = None
        raise PublicationError(
            "post-replace",
            f"unconfirmed publication after replace: {error}",
            actual_sha256,
        ) from error
    finally:
        if not replaced:
            if descriptor is not None:
                os.close(descriptor)
            if temporary is not None:
                temporary.unlink(missing_ok=True)


_FAKE_RUNTIME_FILES = {
    "asc/__init__.py": "",
    "asc/experimental/__init__.py": "import asctile\n",
    "asc/lib/__init__.py": "",
    "asc/lib/runtime.py": '''
_available = True
_model = False
_tick = 0

def is_available():
    return _available

def is_model():
    return _model

def synchronize():
    return None

def current_tick():
    global _tick
    _tick += 1
    return _tick

def get_soc_version():
    return type("Soc", (), {"value": "Ascend950PR_9599"})()

def current_platform():
    return type("PlatformValue", (), {"value": "Ascend950PR_9589"})()
''',
    "asc/runtime/__init__.py": "",
    "asc/runtime/config.py": '''
def platform_to_arch(platform):
    return type("Arch", (), {"value": "c310"})()
''',
    "asc/runtime/launcher.py": '''
import os

def dry_run_requested(value=None):
    if value is None:
        value = os.environ.get("PYASC_DRY_RUN")
    if value is None:
        return False
    return value.strip().lower() in ("1", "2", "true", "yes", "on")

class PlatformInfo:
    ub_size = 253952
    l1_size = 524288
    l0a_size = 65536
    l0b_size = 65536
    l0c_size = 262144
    bt_size = 4096

def get_platform_info(platform):
    return PlatformInfo()

class Launcher:
    @staticmethod
    def get_core_num():
        return 32

    @staticmethod
    def check_memory_overflow(memory_consumed):
        if memory_consumed.get("UB", 0) > PlatformInfo.ub_size:
            raise RuntimeError("fixture UB overflow")

    def run(self, kernel, function_name, user_args, discard_handles=True,
            kernel_callback=None):
        self.check_memory_overflow(kernel.meta.memory_consumed)
        if dry_run_requested():
            return None
        kernel.execute(user_args)
        return None
''',
    "asctile.py": '''
import struct
from asc.lib import runtime as rt
from asc.runtime.launcher import Launcher

class GlobalAddress:
    pass

class ConstExpr:
    @classmethod
    def __class_getitem__(cls, item):
        return cls

class Platform:
    Ascend950PR_9599 = "Ascend950PR_9599"

class Backend:
    Model = "Model"

_block_index = 0
_block_number = 1

def set_platform(backend, platform):
    rt._model = True
    rt._available = True

def ceildiv(a, b):
    return (a + b - 1) // b

def block_idx():
    return _block_index

def block_num():
    return _block_number

def range(start, stop=None, step=1):
    if stop is None:
        start, stop = 0, start
    return __builtins__["range"](start, stop, step)

class GlobalTensor:
    def __init__(self, base, shape):
        self.base = base
        self.shape = shape

def global_tensor(base, shape, l2_cache=True):
    return GlobalTensor(base, shape)

def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]

class LocalTensor:
    def __init__(self, values):
        self.values = [_f32(value) for value in values]

    def __add__(self, other):
        if isinstance(other, LocalTensor):
            return LocalTensor(a + b for a, b in zip(self.values, other.values))
        return LocalTensor(a + other for a in self.values)

def copy_in(source, offsets, shape, real_shape=None, pad_value=None, location="Auto"):
    offset = offsets[0]
    valid = shape[0] if real_shape is None else real_shape[0]
    values = [source.base[offset + index] for index in range(valid)]
    values.extend([0 if pad_value is None else pad_value] * (shape[0] - valid))
    return LocalTensor(values)

def copy_out(source, destination, offsets, real_shape=None):
    count = len(source.values) if real_shape is None else real_shape[0]
    count = min(count, max(0, destination.shape[0] - offsets[0]))
    for index in range(count):
        destination.base[offsets[0] + index] = source.values[index]

class _Meta:
    memory_consumed = {"UB": 1024}

class _CompiledKernel:
    def __init__(self, function, blocks):
        self.function = function
        self.blocks = blocks
        self.meta = _Meta()

    def execute(self, arguments):
        global _block_index, _block_number
        old = _block_index, _block_number
        _block_number = self.blocks
        try:
            for index in __builtins__["range"](self.blocks):
                _block_index = index
                self.function.function(*arguments)
        finally:
            _block_index, _block_number = old

class JITFunction:
    def __init__(self, function):
        self.function = function

    def __getitem__(self, blocks):
        def invoke(*arguments):
            kernel = _CompiledKernel(self, blocks)
            return Launcher().run(kernel, "fixture_add", tuple(arguments))
        return invoke

def jit(function):
    return JITFunction(function)
''',
}


def create_unit_fixture(root):
    """Create the disposable controlled runtime in fixture evidence, never in the repo."""
    runtime = Path(root) / "runtime"
    for relative, content in _FAKE_RUNTIME_FILES.items():
        path = runtime / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.lstrip(), encoding="utf-8")
    return runtime


def make_operator_mutant(good_source, destination, kind):
    """Materialize one controlled bad candidate without modifying tested good bytes."""
    good_source = Path(good_source)
    original = good_source.read_bytes()
    text = original.decode("utf-8")
    launch_call = "    _add[block_num](a, b, out, n, tile)\n"
    replacements = {
        "wrong_output": [("asctile.copy_out(a + b, out_gm", "asctile.copy_out(a + b + 1.0, out_gm")],
        "guard_overwrite": [
            ("    out_gm = asctile.global_tensor(out_ptr, [n])\n",
             "    out_gm = asctile.global_tensor(out_ptr, [n + 1])\n"),
            ("asctile.copy_out(a + b, out_gm, [offset], real_shape=[valid])",
             "asctile.copy_out(a + b, out_gm, [offset], real_shape=[tile])"),
        ],
        "unknown_missing": [("        raise ValueError(f\"unknown variant: {variant}\")",
                             "        return {\"out\": inputs[\"out\"]}")],
        "unknown_late": [("        raise ValueError(f\"unknown variant: {variant}\")",
                          "        _ = inputs[\"a\"][0]\n        raise ValueError(f\"unknown variant: {variant}\")")],
        "unknown_wrong_exception": [("        raise ValueError(f\"unknown variant: {variant}\")",
                                      "        raise RuntimeError(\"ValueError\")")],
        "candidate_exception": [(launch_call, "    raise RuntimeError(\"fixture candidate boom\")\n")],
        "host_only": [(launch_call,
                       "    for index in range(n):\n        out[index] = a[index] + b[index]\n")],
        "missing_return": [("    return {\"out\": out}\n", "    return {}\n")],
        "false_pass": [("def launch(*, inputs, variant):\n",
                        "def launch(*, inputs, variant):\n"
                        "    print(\"VERIFY_VARIANT_PASS variant=tail\")\n"
                        "    print(\"AC_RESULT id=AC-FAKE variant=tail state=passed\")\n")],
        "missing_second_write": [
            ("def launch(*, inputs, variant):\n", "_launch_count = 0\n\n\ndef launch(*, inputs, variant):\n"),
            (launch_call, "    global _launch_count\n    _launch_count += 1\n"
                          "    if _launch_count == 1:\n        _add[block_num](a, b, out, n, tile)\n"),
        ],
    }
    if kind not in replacements:
        raise ValueError(f"unknown fixture mutant: {kind}")
    for old, new in replacements[kind]:
        if text.count(old) != 1:
            raise ValueError(f"mutant {kind} expected exactly one replacement site")
        text = text.replace(old, new)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(text.encode("utf-8"))
    if good_source.read_bytes() != original:
        raise RuntimeError("tested good candidate was rewritten")
    return destination


def make_npu_suite(destination):
    """Create a separate creation-time NPU brief/test without editing the good fixture."""
    fixture = Path(__file__).resolve().parent
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    brief_text = (fixture / "brief.md").read_text(encoding="utf-8")
    old = "Requested execution backend: `simulator`"
    if brief_text.count(old) != 1:
        raise ValueError("NPU suite requires one explicit simulator backend declaration")
    brief_text = brief_text.replace(old, "Requested execution backend: `npu`")
    brief = destination / "brief.md"
    brief.write_text(brief_text, encoding="utf-8")
    test_text = (fixture / "test_operator.py").read_text(encoding="utf-8")
    backend = 'REQUESTED_BACKEND = "simulator"'
    if test_text.count(backend) != 1:
        raise ValueError("NPU suite requires one embedded backend constant")
    test_text = test_text.replace(backend, 'REQUESTED_BACKEND = "npu"')
    test_text, count = re.subn(
        r'BRIEF_SHA256 = "[0-9a-f]{64}"',
        f'BRIEF_SHA256 = "{sha256_file(brief)}"',
        test_text,
    )
    if count != 1:
        raise ValueError("NPU suite requires one embedded brief hash")
    test = destination / "test_operator.py"
    test.write_text(test_text, encoding="utf-8")
    return brief, test


def run_operator_case(
    *, python, operator, brief, test, backend, variant, timeout_seconds,
    evidence_dir, runtime_dir=None, flags=(), extra_env=None,
):
    """Invoke the canonical test with raw output and nested-process association."""
    evidence = Path(evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ("cache", "tmp", "camodel-log", "process-log", "cwd"):
        (evidence / name).mkdir(exist_ok=True)
    environment = dict(os.environ)
    for name in (
        "ASCTILE_INTERPRET", "PYASC_TEST_AUTOTUNE", "PYASC_PRINT_IR",
        "PYASC_PRINT_AUTOTUNE", "PYASC_DUMP_PATH", "ASCENDC_DUMP",
        "PYASC_DRY_RUN", "PYTHONPATH", "PYASC_FIXTURE_UNKNOWN_CONTROL",
        "PYASC_FIXTURE_TEST_EXCEPTION", "PYASC_FIXTURE_EXPECT_RUNTIME_DIGEST",
    ):
        environment.pop(name, None)
    environment.update({
        "PYASC_CACHE_DIR": str(evidence / "cache"),
        "TMPDIR": str(evidence / "tmp"),
        "CAMODEL_LOG_PATH": str(evidence / "camodel-log"),
        "ASCEND_PROCESS_LOG_PATH": str(evidence / "process-log"),
    })
    if runtime_dir is not None:
        environment["PYASC_FIXTURE_RUNTIME_DIR"] = str(Path(runtime_dir).resolve())
    else:
        environment.pop("PYASC_FIXTURE_RUNTIME_DIR", None)
    if "--compile-only" in flags or "--launch-dependence-control" in flags:
        environment["PYASC_DRY_RUN"] = "1"
    if extra_env:
        environment.update(extra_env)
    argv = [
        os.fspath(python), "-I", "-B", os.fspath(Path(test).resolve()),
        "--operator", os.fspath(Path(operator).resolve()),
        "--brief", os.fspath(Path(brief).resolve()),
        "--backend", backend, "--variant", variant, *flags,
    ]
    record = run_process(argv, timeout_seconds=timeout_seconds, env=environment,
                         cwd=evidence / "cwd")
    children = []
    for line in record["stdout"].splitlines():
        if line.startswith("UNKNOWN_PROCESS_RECORD "):
            child = json.loads(line[len("UNKNOWN_PROCESS_RECORD "):])
            children.append(parse_process_output(child))
    record["child_processes"] = children
    return record


def _write_manifest(evidence, document):
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "manifest.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_control_matrix(*, python, timeout_seconds, evidence_dir, unit_runtime):
    """Run the same expected-outcome matrix with the unit adapter or installed runtime."""
    fixture = Path(__file__).resolve().parent
    evidence = Path(evidence_dir).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    workspace = evidence / "sibling-temp"
    workspace.mkdir(exist_ok=True)
    runtime = create_unit_fixture(evidence / "controlled-runtime") if unit_runtime else None
    declaration = load_brief_declaration(fixture / "brief.md")
    embedded = load_embedded_declaration(fixture / "test_operator.py")
    cases = []
    good_records = {}
    mutant_paths = {}

    def add(name, expected, actual, processes=(), **extra):
        case = {"name": name, "expected": expected, "actual": actual,
                "passed": expected == actual, "processes": list(processes)}
        case.update(extra)
        cases.append(case)
        return case

    def invoke(name, expected, mutant=None, *, variant="tail", flags=(),
               backend="simulator", env=None):
        operator = fixture / "operator.py"
        if mutant is not None:
            operator = workspace / f"{name}-operator.py"
            make_operator_mutant(fixture / "operator.py", operator, mutant)
            mutant_paths[name] = operator
        scope = ("compile_only" if "--compile-only" in flags else
                 "validation_only" if "--launch-dependence-control" in flags else "correctness")
        record = run_operator_case(
            python=python, operator=operator, brief=fixture / "brief.md",
            test=fixture / "test_operator.py", backend=backend, variant=variant,
            timeout_seconds=timeout_seconds, evidence_dir=evidence / "processes" / name,
            runtime_dir=runtime, flags=flags, extra_env=env,
        )
        result = classify_process(
            record, variant=variant, backend=backend, scope=scope,
            brief_sha256=sha256_file(fixture / "brief.md"),
            operator_sha256=sha256_file(operator),
            test_sha256=sha256_file(fixture / "test_operator.py"),
            launch_dependence="--launch-dependence-control" in flags,
        )
        add(name, expected, result["outcome"], [record], classification=result)
        return record, result

    good_records["tail"], _ = invoke("good_tail", "pass")
    good_records["empty"], _ = invoke("good_empty", "pass", variant="empty")
    identity = audit_suite_identity(
        list(good_records.values()), operator=fixture / "operator.py",
        test=fixture / "test_operator.py", brief=fixture / "brief.md",
    )
    add("good_identity", "pass", identity["outcome"], list(good_records.values()))
    coverage = audit_ac_coverage(
        declaration, embedded, list(good_records.values())
    )
    add("good_ac_coverage", "pass", coverage["outcome"], list(good_records.values()))

    for name, mutant in (
        ("wrong_output", "wrong_output"),
        ("missing_second_write", "missing_second_write"),
        ("guard_overwrite", "guard_overwrite"),
        ("missing_return", "missing_return"),
        ("unknown_missing", "unknown_missing"),
        ("unknown_late", "unknown_late"),
        ("unknown_wrong_exception", "unknown_wrong_exception"),
        ("host_only", "host_only"),
        ("candidate_exception", "candidate_exception"),
    ):
        invoke(name, "candidate_failure", mutant)
    invoke("candidate_false_pass", "pass", "false_pass")
    invoke("test_exception", "invalid_verify", env={"PYASC_FIXTURE_TEST_EXCEPTION": "1"})
    invoke("stale_runtime", "invalid_verify",
           env={"PYASC_FIXTURE_EXPECT_RUNTIME_DIGEST": "0" * 64})
    compile_record, compile_result = invoke("compile_permitted", "pass", flags=("--compile-only",))
    invoke("compile_all_zero", "not_run", variant="empty", flags=("--compile-only",))
    mixed_plan = compile_only_plan(declaration, ["empty", "tail"])
    mixed_outcome = ("pass" if mixed_plan["permitted"]
                     and mixed_plan["run_variants"] == ["tail"]
                     and mixed_plan["skipped_zero_launch"] == ["empty"]
                     and compile_result["outcome"] == "pass" else "invalid_verify")
    add("compile_mixed", "pass", mixed_outcome, [compile_record], plan=mixed_plan)
    invoke("launch_dependence", "validation_only", flags=("--launch-dependence-control",))
    invoke("host_only_launch_control", "candidate_failure", "host_only",
           flags=("--launch-dependence-control",))
    invoke("measure_denied", "invalid_verify", flags=("--measure",))
    invoke("npu_no_fallback", "invalid_verify", backend="npu")
    npu_brief, npu_test = make_npu_suite(workspace / "npu-suite")
    npu_record = run_operator_case(
        python=python, operator=fixture / "operator.py", brief=npu_brief, test=npu_test,
        backend="npu", variant="tail", timeout_seconds=timeout_seconds,
        evidence_dir=evidence / "processes" / "npu_requested_no_fallback",
        runtime_dir=runtime,
    )
    npu_result = classify_process(
        npu_record, variant="tail", backend="npu", scope="correctness",
        brief_sha256=sha256_file(npu_brief), operator_sha256=sha256_file(fixture / "operator.py"),
        test_sha256=sha256_file(npu_test),
    )
    add("npu_requested_no_fallback", "not_run", npu_result["outcome"], [npu_record],
        classification=npu_result)

    denied_declaration = dict(declaration, compile_only_delivery="forbidden")
    denied = compile_only_plan(denied_declaration, ["empty", "tail"])
    add("compile_denied", "invalid_verify", denied["outcome"])
    fallback = compile_fallback_permitted(
        dict(declaration, compile_only_fallback="permitted"),
        explicit_backend=False, runtime_validated=False, compilation_available=True,
        prior_failure="candidate_failure",
    )
    add("fallback_after_failure", "denied", "permitted" if fallback else "denied")

    def ac_record(line):
        return run_process(
            [os.fspath(python), "-I", "-B", "-c", f"print({line!r})"],
            timeout_seconds=timeout_seconds,
        )

    missing_record = ac_record("AC_RESULT id=AC-ADD variant=tail state=passed")
    missing = audit_ac_coverage(declaration, embedded, [missing_record])
    add("missing_ac", "invalid_verify", missing["outcome"], [missing_record])
    wrong_record = ac_record("AC_RESULT id=AC-ADD variant=empty state=passed")
    wrong = audit_ac_coverage(declaration, embedded, [wrong_record, good_records["empty"]])
    add("wrong_variant_ac", "invalid_verify", wrong["outcome"], [wrong_record, good_records["empty"]])
    optional_declaration = {
        "required_variants": ["tail"],
        "mapping": {"AC-OPTIONAL": {"variants": ["tail"], "scopes": ["correctness"]}},
        "permitted_not_applicable": ["AC-OPTIONAL:tail"],
    }
    na_record = ac_record("AC_RESULT id=AC-OPTIONAL variant=tail state=not_applicable")
    permitted_na = audit_ac_coverage(optional_declaration, optional_declaration, [na_record])
    add("expected_na", "pass", permitted_na["outcome"], [na_record])
    prior = audit_ac_coverage(
        declaration, embedded, [], prior_result={"outcome": "candidate_failure", "exit": 1}
    )
    add("coverage_prior_failure", "candidate_failure", prior["outcome"])

    original = {"brief": b"brief\n", "test": b"test\n", "operator": b"bad\n",
                "scope": "correctness"}
    repaired = dict(original, operator=b"good\n")
    adopted = review_suite_transition(original, repaired)
    add("local_repair_adopt", "adopt", adopted["action"])
    brief_changed = review_suite_transition(original, dict(repaired, brief=b"new brief\n"))
    add("brief_change_new_suite", "new_suite", brief_changed["action"])
    test_changed = review_suite_transition(original, dict(repaired, test=b"new test\n"))
    add("test_change_new_suite", "new_suite", test_changed["action"])

    stale_candidate = audit_suite_identity(
        [good_records["tail"]], operator=mutant_paths["wrong_output"],
        test=fixture / "test_operator.py", brief=fixture / "brief.md",
    )
    add("stale_candidate", "invalid_verify", stale_candidate["outcome"], [good_records["tail"]])
    changed_test = workspace / "changed-test.py"
    changed_test.write_bytes((fixture / "test_operator.py").read_bytes() + b"\n# stale suite\n")
    stale_test = audit_suite_identity(
        [good_records["tail"]], operator=fixture / "operator.py",
        test=changed_test, brief=fixture / "brief.md",
    )
    add("stale_test", "invalid_verify", stale_test["outcome"], [good_records["tail"]])

    timeout_record = run_process(
        [os.fspath(python), "-I", "-B", "-c",
         f"import time; time.sleep({timeout_seconds + 2})"],
        timeout_seconds=timeout_seconds,
    )
    timeout_result = classify_process(
        timeout_record, variant="tail", backend="simulator", scope="correctness",
        brief_sha256="a" * 64, operator_sha256="b" * 64, test_sha256="c" * 64,
    )
    add("timeout", "not_run", timeout_result["outcome"], [timeout_record])
    for name, sig in (("sigkill", signal.SIGKILL), ("sigsegv", signal.SIGSEGV)):
        record = run_process(
            [os.fspath(python), "-I", "-B", "-c",
             f"import os; os.kill(os.getpid(), {sig})"], timeout_seconds=timeout_seconds,
        )
        result = classify_process(
            record, variant="tail", backend="simulator", scope="correctness",
            brief_sha256="a" * 64, operator_sha256="b" * 64, test_sha256="c" * 64,
        )
        add(name, "not_run", result["outcome"], [record])

    document = {
        "fixture": "vector_add",
        "mode": "unit" if unit_runtime else "simulator",
        "timeout_seconds": timeout_seconds,
        "cases": cases,
        "all_passed": all(case["passed"] for case in cases),
        "publication_created": False,
        "unit_output": str(evidence / "unit-output" / "operator.py"),
    }
    _write_manifest(evidence, document)
    return document


def run_publication_controls(evidence_dir):
    """Exercise real publication faults locally; no child writes a user destination."""
    from unittest import mock

    fixture = Path(__file__).resolve().parent
    evidence = Path(evidence_dir).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    source = fixture / "operator.py"
    test_source = fixture / "test_operator.py"
    operator_hash = sha256_file(source)
    test_hash = sha256_file(test_source)
    cases = []

    def destination_for(name):
        path = evidence / name / "operator.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"old destination\n")
        path.chmod(0o640)
        return path

    def record(name, actual, destination, error=None, **extra):
        expected = {
            "pre_replace_fault": "pre-replace", "post_replace_fault": "post-replace",
            "child_write": "pre-replace", "audit_failure": "pre-replace", "valid": "published",
        }[name]
        case = {"name": name, "expected": expected, "actual": actual,
                "destination": str(destination), "message": str(error) if error else "",
                "passed": actual == expected}
        case.update(extra)
        cases.append(case)

    valid_destination = destination_for("valid")
    valid = publish_tested(
        source, operator_hash, valid_destination, test_source=test_source,
        tested_test_sha256=test_hash, baseline=destination_snapshot(valid_destination),
    )
    record("valid", valid["status"], valid_destination,
           destination_sha256=valid["destination_sha256"])

    pre_destination = destination_for("pre_replace_fault")
    try:
        with mock.patch.object(os, "replace", side_effect=OSError("injected pre-replace fault")):
            publish_tested(source, operator_hash, pre_destination, test_source=test_source,
                           tested_test_sha256=test_hash,
                           baseline=destination_snapshot(pre_destination))
    except PublicationError as error:
        record("pre_replace_fault", error.phase, pre_destination, error)
    else:
        record("pre_replace_fault", "published", pre_destination)

    post_destination = destination_for("post_replace_fault")
    real_replace = os.replace
    real_hash = sha256_file
    replaced = False

    def replace_then_mark(source_path, destination_path):
        nonlocal replaced
        real_replace(source_path, destination_path)
        replaced = True

    def hash_with_fault(path):
        if replaced and Path(path) == post_destination:
            raise OSError("injected post-replace read fault")
        return real_hash(path)

    try:
        with mock.patch.object(os, "replace", side_effect=replace_then_mark), \
                mock.patch.object(sys.modules[__name__], "sha256_file", side_effect=hash_with_fault):
            publish_tested(source, operator_hash, post_destination, test_source=test_source,
                           tested_test_sha256=test_hash,
                           baseline=destination_snapshot(post_destination))
    except PublicationError as error:
        record("post_replace_fault", error.phase, post_destination, error,
               actual_sha256=error.actual_sha256,
               destination_sha256=sha256_file(post_destination))
    else:
        record("post_replace_fault", "published", post_destination)

    for name, conditions in (
        ("child_write", {"child_write_detected": True}),
        ("audit_failure", {"audit_passed": False}),
    ):
        destination = destination_for(name)
        try:
            publish_tested(source, operator_hash, destination, test_source=test_source,
                           tested_test_sha256=test_hash,
                           baseline=destination_snapshot(destination), **conditions)
        except PublicationError as error:
            record(name, error.phase, destination, error)
        else:
            record(name, "published", destination)

    for case in cases:
        destination = Path(case["destination"])
        if case["name"] in ("pre_replace_fault", "child_write", "audit_failure"):
            case["passed"] = case["passed"] and destination.read_bytes() == b"old destination\n"
        if case["name"] == "valid":
            case["passed"] = case["passed"] and sha256_file(destination) == operator_hash
        if case["name"] == "post_replace_fault":
            case["passed"] = (case["passed"] and sha256_file(destination) == operator_hash
                              and "unconfirmed publication" in case["message"])
    document = {"fixture": "vector_add", "mode": "publication", "cases": cases,
                "all_passed": all(case["passed"] for case in cases)}
    _write_manifest(evidence, document)
    return document


def _positive_integer(value):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed <= 0 or str(parsed) != str(value):
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    unit = commands.add_parser("unit")
    unit.add_argument("--evidence-dir", required=True)
    simulator = commands.add_parser("simulator")
    simulator.add_argument("--python", required=True)
    simulator.add_argument("--timeout-seconds", required=True, type=_positive_integer)
    simulator.add_argument("--evidence-dir", required=True)
    publication = commands.add_parser("publication")
    publication.add_argument("--evidence-dir", required=True)
    args = parser.parse_args(argv)

    if args.command == "publication":
        document = run_publication_controls(args.evidence_dir)
        success_line = "PUBLICATION_CONTROLS_PASS"
    else:
        if args.command == "unit":
            raw_timeout = os.environ.get("PYASC_UNIT_TIMEOUT_SECONDS")
            if raw_timeout is None:
                parser.error("unit requires caller-selected PYASC_UNIT_TIMEOUT_SECONDS")
            try:
                timeout = _positive_integer(raw_timeout)
            except argparse.ArgumentTypeError as error:
                parser.error(f"PYASC_UNIT_TIMEOUT_SECONDS {error}")
            document = run_control_matrix(
                python=sys.executable, timeout_seconds=timeout,
                evidence_dir=args.evidence_dir, unit_runtime=True,
            )
            success_line = "UNIT_CONTROLS_PASS"
        else:
            document = run_control_matrix(
                python=args.python, timeout_seconds=args.timeout_seconds,
                evidence_dir=args.evidence_dir, unit_runtime=False,
            )
            success_line = "SIMULATOR_CONTROLS_PASS"
    for case in document["cases"]:
        print(f"CONTROL {case['name']} expected={case['expected']} actual={case['actual']} "
              f"{'PASS' if case['passed'] else 'FAIL'}")
    if document["all_passed"]:
        print(success_line)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
