"""Verify-owned controlled fixture test; independent of the production skills runner."""

import argparse
from collections.abc import Mapping
import ctypes
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

# Fixture-only unit adapter. Simulator invocations do not set this variable and use the
# installed packages selected by the external caller. The candidate directory is never added.
_FIXTURE_RUNTIME = os.environ.get("PYASC_FIXTURE_RUNTIME_DIR")
if _FIXTURE_RUNTIME:
    sys.path.insert(0, _FIXTURE_RUNTIME)

BRIEF_SHA256 = "6201191775e8b7f554ec5743dc04f334bff3a7b4c3bcd1d26540940199218aa9"
REQUESTED_BACKEND = "simulator"
DECLARED_AC_ACCEPTANCE = {
    "required_variants": ["empty", "tail"],
    "mapping": {
        "AC-ADD": {"variants": ["tail"], "scopes": ["correctness"]},
        "AC-EMPTY": {"variants": ["empty"], "scopes": ["correctness"]},
    },
    "permitted_not_applicable": [],
    "compile_only_delivery": "permitted",
    "compile_only_fallback": "forbidden",
    "correctness_only_after_unsatisfied_measurement": "forbidden",
}
A_VALUES = [0.0, 1.0, -2.5, 3.25, 10.0, -0.0, 0.125]
B_VALUES = [1.5, 2.0, 0.5, -4.0, 0.25, 0.0, -0.125]
EXPECTED = [1.5, 3.0, -2.0, -0.75, 10.25, 0.0, 0.0]
POISON = -12345.0
LEFT_GUARD = -777.0
RIGHT_GUARD = 777.0
GUARD_ELEMENTS = 16


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def independent_oracle(a_values, b_values):
    """Literal brief math, with one fp32 rounding after the addition."""
    return [f32(f32(a) + f32(b)) for a, b in zip(a_values, b_values)]


class CandidateFailure(Exception):
    pass


class InvalidVerify(Exception):
    pass


class ExternalNotRun(Exception):
    pass


class AccessRecorder:
    def __init__(self):
        self.count = 0

    def mark(self):
        self.count += 1


class FakeTensor:
    """Small fp32/view adapter used only by the controlled unit runtime."""

    def __init__(self, values, recorder=None, *, _storage=None, _offset=0, _length=None):
        self.recorder = recorder
        self.dtype = "float32"
        self._storage = [f32(value) for value in values] if _storage is None else _storage
        self._offset = _offset
        self._length = len(self._storage) if _length is None else _length
        self.shape = (self._length,)

    def _mark(self):
        if self.recorder is not None:
            self.recorder.mark()

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        self._mark()
        if isinstance(index, slice):
            start, stop, step = index.indices(self._length)
            if step != 1:
                raise ValueError("fixture tensors require contiguous views")
            return FakeTensor([], self.recorder, _storage=self._storage,
                              _offset=self._offset + start, _length=stop - start)
        if index < 0:
            index += self._length
        return self._storage[self._offset + index]

    def __setitem__(self, index, value):
        self._mark()
        if isinstance(index, slice):
            start, stop, step = index.indices(self._length)
            if step != 1:
                raise ValueError("fixture tensors require contiguous views")
            values = value if isinstance(value, (list, tuple, FakeTensor)) else [value] * (stop - start)
            if len(values) != stop - start:
                raise ValueError("slice assignment length mismatch")
            for offset, item in enumerate(values):
                self._storage[self._offset + start + offset] = f32(item)
            return
        if index < 0:
            index += self._length
        self._storage[self._offset + index] = f32(value)

    def bits(self):
        return b"".join(struct.pack("<f", self[index]) for index in range(len(self)))

    def values(self):
        return [self[index] for index in range(len(self))]


def make_array(values, recorder, unit):
    if unit:
        return FakeTensor(values, recorder)
    import numpy

    class RecordingArray(numpy.ndarray):
        def __new__(cls, source, access_recorder):
            instance = numpy.asarray(source, dtype=numpy.float32).view(cls)
            instance.recorder = access_recorder
            return instance

        def __array_finalize__(self, parent):
            self.recorder = getattr(parent, "recorder", None)

        def _record(self):
            if self.recorder is not None:
                self.recorder.mark()

        @property
        def __array_interface__(self):
            self._record()
            return super().__array_interface__

        def __array__(self, dtype=None):
            self._record()
            return super().__array__(dtype)

        def __getitem__(self, index):
            self._record()
            return super().__getitem__(index)

        def __setitem__(self, index, value):
            self._record()
            return super().__setitem__(index, value)

        def __getattribute__(self, name):
            if name in ("ctypes", "data"):
                self._record()
            return super().__getattribute__(name)

    return RecordingArray(values, recorder)


def array_slice(array, start, length):
    return array[start:start + length]


def array_assign(array, values):
    array[:] = values


def array_bits(array):
    if isinstance(array, FakeTensor):
        return array.bits()
    return array.tobytes(order="C")


def array_values(array):
    if isinstance(array, FakeTensor):
        return array.values()
    return array.tolist()


def exact_mismatch(actual, expected, *, actual_dtype="float32", actual_shape=None,
                   expected_dtype="float32", expected_shape=None):
    if actual_dtype != expected_dtype:
        return "wrong_dtype"
    if actual_shape != expected_shape:
        return "wrong_shape"
    if actual != expected:
        return "wrong_value_or_bits"
    return None


def run_known_answer_controls():
    expected = independent_oracle(A_VALUES, B_VALUES)
    if expected != EXPECTED:
        raise InvalidVerify("known-answer oracle divergence")
    expected_bits = b"".join(struct.pack("<f", value) for value in EXPECTED)
    wrong_bits = list(expected_bits)
    wrong_bits[0] ^= 1
    controls = [
        exact_mismatch(bytes(wrong_bits), expected_bits, actual_shape=(7,), expected_shape=(7,)),
        exact_mismatch(expected_bits, expected_bits, actual_dtype="int32", actual_shape=(7,),
                       expected_shape=(7,)),
        exact_mismatch(expected_bits, expected_bits, actual_shape=(1, 7), expected_shape=(7,)),
        exact_mismatch(struct.pack("<f", float("nan")), struct.pack("<f", 0.0),
                       actual_shape=(1,), expected_shape=(1,)),
        exact_mismatch(struct.pack("<f", float("inf")), struct.pack("<f", float("-inf")),
                       actual_shape=(1,), expected_shape=(1,)),
        exact_mismatch(struct.pack("<f", -0.0), struct.pack("<f", 0.0),
                       actual_shape=(1,), expected_shape=(1,)),
    ]
    if any(error is None for error in controls):
        raise InvalidVerify("negative comparator control was accepted")
    if exact_mismatch(expected_bits, expected_bits, actual_shape=(7,), expected_shape=(7,)):
        raise InvalidVerify("known-answer comparator rejected exact bits")
    try:
        check_return({}, {"out": object()})
    except CandidateFailure:
        pass
    else:
        raise InvalidVerify("missing-output negative control was accepted")
    poison_bits = struct.pack("<f", POISON)
    for value in EXPECTED:
        if exact_mismatch(poison_bits, struct.pack("<f", value), actual_shape=(1,),
                          expected_shape=(1,)) is None:
            raise InvalidVerify("poison was accepted by the comparator")
    if os.environ.get("PYASC_FIXTURE_TEST_EXCEPTION") == "1":
        raise RuntimeError("fixture test-owned exception")
    print(f"KNOWN_ANSWER_CONTROLS_PASS expected={EXPECTED}", flush=True)


def runtime_content_digest(modules):
    digest = hashlib.sha256()
    for module in sorted(modules, key=lambda item: item.__name__):
        path = getattr(module, "__file__", None)
        digest.update(module.__name__.encode("utf-8"))
        if path and Path(path).is_file():
            digest.update(Path(path).read_bytes())
    for variable in ("PYASC_COMPILER", "PYASC_LINKER", "PYASC_FIXTURE_RUNTIME_IDENTITY"):
        digest.update(variable.encode("ascii"))
        digest.update(os.environ.get(variable, "").encode("utf-8"))
    return digest.hexdigest()


def make_guarded_output_handle_class(base_class, rt):
    """Build a simulator handle whose device allocation includes the host guards."""
    class GuardedOutputHandle(base_class):
        def __init__(self, array, storage):
            super().__init__(array)
            self.storage = storage
            self.flat_storage = None

        def copy_to_device(self):
            self.flat_storage = self.storage.ravel(order="C")
            self.handle = rt.copy_data_to_device(
                self.flat_storage.ctypes.data_as(ctypes.c_void_p), self.flat_storage.nbytes
            )
            return int(self.handle.value) + GUARD_ELEMENTS * self.array.itemsize

        def copy_from_device(self):
            rt.copy_data_from_device(
                self.flat_storage.ctypes.data_as(ctypes.c_void_p),
                self.handle,
                self.flat_storage.nbytes,
            )

    return GuardedOutputHandle


def install_guarded_output_adapter(runtime):
    """Make host-side guard bytes runtime-visible without changing the candidate boundary."""
    if runtime["unit"]:
        return
    from asc.runtime import memory_handle

    runtime["modules"].append(memory_handle)
    handle_type = make_guarded_output_handle_class(memory_handle.NumpyArrayHandle, runtime["rt"])
    original_resolve = runtime["launcher"].resolve_memory_handle

    def resolve(argument):
        storage = getattr(argument, "_fixture_guard_storage", None)
        if storage is None:
            return original_resolve(argument)
        return handle_type(argument, storage)

    runtime["launcher"].resolve_memory_handle = resolve


def load_runtime(backend):
    if backend == "npu":
        raise ExternalNotRun("requested NPU backend is unavailable in this controlled fixture")
    import asc
    from asc.experimental import asctile
    from asc.lib import runtime as rt
    from asc.runtime import config
    from asc.runtime import launcher

    platform = asctile.Platform.Ascend950PR_9599
    asctile.set_platform(asctile.Backend.Model, platform)
    if not rt.is_model() or not rt.is_available():
        raise ExternalNotRun("requested simulator backend is unavailable")
    if not callable(launcher.Launcher.run) or not callable(rt.synchronize):
        raise ExternalNotRun("required launch observation capability is unavailable")
    print(f"EXECUTION_FACTS backend=simulator profile=Ascend950PR_9599 "
          f"python={sys.executable} cwd={os.getcwd()}", flush=True)
    print(f"RUNTIME_MODULE asc={asc.__file__} asctile={asctile.__file__}", flush=True)
    print(f"COMPILER_SELECTION raw={os.environ.get('PYASC_COMPILER')} "
          f"resolved={shutil.which(os.environ.get('PYASC_COMPILER', 'bisheng'))}", flush=True)
    print(f"LINKER_SELECTION raw={os.environ.get('PYASC_LINKER')} "
          f"resolved={shutil.which(os.environ.get('PYASC_LINKER', 'ld.lld'))}", flush=True)
    runtime = {
        "unit": bool(_FIXTURE_RUNTIME),
        "asc": asc,
        "asctile": asctile,
        "rt": rt,
        "config": config,
        "launcher": launcher,
        "modules": [asc, asctile, rt, config, launcher],
    }
    install_guarded_output_adapter(runtime)
    return runtime


class LaunchGuard:
    def __init__(self, launcher_module):
        self.attempts = []
        original = launcher_module.Launcher.run

        def guarded(launcher, kernel, function_name, user_args, discard_handles=True,
                    kernel_callback=None):
            self.attempts.append(kernel)
            return original(launcher, kernel, function_name, user_args, discard_handles,
                            kernel_callback)

        self.original = original
        launcher_module.Launcher.run = guarded


def replay_diagnostics(data, stream):
    text = data.decode("utf-8", errors="backslashreplace")
    for line in text.splitlines():
        print(f"CANDIDATE_{stream}: {line}", flush=True)


def candidate_call(function):
    """Capture candidate fds around import/launch and replay only prefixed diagnostics."""
    temporary_dir = os.environ.get("TMPDIR") or None
    stdout_file = tempfile.TemporaryFile(dir=temporary_dir)
    stderr_file = tempfile.TemporaryFile(dir=temporary_dir)
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    error = None
    result = None
    try:
        os.dup2(stdout_file.fileno(), 1)
        os.dup2(stderr_file.fileno(), 2)
        try:
            result = function()
        except BaseException as caught:
            error = caught
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout_bytes = stdout_file.read()
        stderr_bytes = stderr_file.read()
        stdout_file.close()
        stderr_file.close()
    replay_diagnostics(stdout_bytes, "STDOUT")
    replay_diagnostics(stderr_bytes, "STDERR")
    if error is not None:
        raise error
    return result


def import_candidate(path, expected_hash):
    name = f"pyasc_submission_{expected_hash[:16]}"
    if name in sys.modules:
        raise InvalidVerify("candidate unique module name already exists")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise InvalidVerify("cannot create candidate import spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        candidate_call(lambda: spec.loader.exec_module(module))
    except BaseException as error:
        raise CandidateFailure(f"candidate import exception: {type(error).__name__}: {error}") from error
    return module


def allocate_case(runtime, variant):
    n = 0 if variant == "empty" else 7
    recorder = AccessRecorder()
    a = make_array(A_VALUES[:n], recorder, runtime["unit"])
    b = make_array(B_VALUES[:n], recorder, runtime["unit"])
    storage_values = ([LEFT_GUARD] * GUARD_ELEMENTS + [POISON] * n +
                      [RIGHT_GUARD] * GUARD_ELEMENTS)
    storage = make_array(storage_values, recorder, runtime["unit"])
    out = array_slice(storage, GUARD_ELEMENTS, n)
    out._fixture_guard_storage = storage
    case = {
        "inputs": {"a": a, "b": b, "out": out},
        "a": a,
        "b": b,
        "out": out,
        "storage": storage,
        "recorder": recorder,
        "initial_a": array_bits(a),
        "initial_b": array_bits(b),
        "initial_storage": array_bits(storage),
        "initial_left": array_bits(array_slice(storage, 0, GUARD_ELEMENTS)),
        "initial_right": array_bits(array_slice(storage, GUARD_ELEMENTS + n, GUARD_ELEMENTS)),
    }
    case["recorder"].count = 0
    return case


def restore_case(case):
    array_assign(case["a"], A_VALUES[:len(case["a"])])
    array_assign(case["b"], B_VALUES[:len(case["b"])])
    n = len(case["out"])
    initial = ([LEFT_GUARD] * GUARD_ELEMENTS + [POISON] * n +
               [RIGHT_GUARD] * GUARD_ELEMENTS)
    array_assign(case["storage"], initial)
    case["recorder"].count = 0


def check_return(result, case):
    if not isinstance(result, Mapping) or set(result) != {"out"}:
        raise CandidateFailure("missing_or_extra_returned_output")
    if result["out"] is not case["out"]:
        raise CandidateFailure("supplied_output_identity_replaced")


def check_output(case):
    check_return(case["result"], case)
    out = case["out"]
    if str(out.dtype) != "float32" or tuple(out.shape) != (len(EXPECTED) if len(out) else 0,):
        raise CandidateFailure("wrong_output_dtype_or_shape")
    actual_values = array_values(out)
    expected_values = EXPECTED[:len(out)]
    for index, (actual, expected) in enumerate(zip(actual_values, expected_values)):
        if actual == POISON and expected != POISON:
            raise CandidateFailure(f"unwritten_output_or_poison index={index}")
    expected_bits = b"".join(struct.pack("<f", value) for value in expected_values)
    if array_bits(out) != expected_bits:
        raise CandidateFailure("wrong_output FIRST_DIVERGENCE exact fp32 mismatch")
    if array_bits(case["a"]) != case["initial_a"] or array_bits(case["b"]) != case["initial_b"]:
        raise CandidateFailure("read_only_input_mutation")
    n = len(out)
    left = array_slice(case["storage"], 0, GUARD_ELEMENTS)
    right = array_slice(case["storage"], GUARD_ELEMENTS + n, GUARD_ELEMENTS)
    if array_bits(left) != case["initial_left"] or array_bits(right) != case["initial_right"]:
        raise CandidateFailure("guard_mismatch")


def check_stable(paths, runtime, digest):
    for key, expected in paths["expected"].items():
        if sha256_file(paths[key]) != expected:
            raise InvalidVerify(f"stale_{key}_identity")
    if runtime_content_digest(runtime["modules"]) != digest:
        raise InvalidVerify("stale_runtime_identity")


def prepare_candidate(args, paths):
    runtime = load_runtime(args.backend)
    digest = runtime_content_digest(runtime["modules"])
    print(f"RUNTIME_IDENTITY_DIGEST={digest}", flush=True)
    expected_digest = os.environ.get("PYASC_FIXTURE_EXPECT_RUNTIME_DIGEST")
    if expected_digest is not None and digest != expected_digest:
        raise InvalidVerify("stale_runtime_identity")
    run_known_answer_controls()
    guard = LaunchGuard(runtime["launcher"])
    original_path = list(sys.path)
    original_operator_module = sys.modules.get("operator")
    original_environment = dict(os.environ)
    candidate = import_candidate(paths["operator"], paths["expected"]["operator"])
    if guard.attempts:
        raise CandidateFailure("jit_launch_during_candidate_import")
    if sys.path != original_path or sys.modules.get("operator") is not original_operator_module:
        raise CandidateFailure("candidate_import_interference")
    if dict(os.environ) != original_environment:
        raise CandidateFailure("candidate_environment_mutation")
    check_stable(paths, runtime, digest)
    return runtime, guard, candidate, digest, original_path, original_operator_module, original_environment


def invoke_candidate(candidate, case, variant, paths, runtime, digest, guard,
                     original_path, original_operator_module, original_environment):
    before = len(guard.attempts)
    case["recorder"].count = 0
    try:
        case["result"] = candidate_call(lambda: candidate.launch(inputs=case["inputs"], variant=variant))
    except BaseException as error:
        case["launch_attempts"] = len(guard.attempts) - before
        case["storage_accesses"] = case["recorder"].count
        case["candidate_exception"] = error
        raise CandidateFailure(f"candidate launch exception: {type(error).__name__}: {error}") from error
    check_stable(paths, runtime, digest)
    if sys.path != original_path or sys.modules.get("operator") is not original_operator_module:
        raise CandidateFailure("candidate_import_interference")
    if dict(os.environ) != original_environment:
        raise CandidateFailure("candidate_environment_mutation")
    if not runtime["rt"].is_model():
        raise CandidateFailure("candidate_backend_spoofing")
    case["launch_attempts"] = len(guard.attempts) - before
    case["storage_accesses"] = case["recorder"].count
    return case


def run_unknown_subprocess(args):
    argv = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
            "--operator", args.operator, "--brief", args.brief,
            "--backend", args.backend, "--variant", args.variant]
    environment = dict(os.environ)
    environment["PYASC_FIXTURE_UNKNOWN_CONTROL"] = "1"
    completed = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=environment, check=False)
    record = {"argv": argv, "exit": completed.returncode, "timed_out": False,
              "stdout": completed.stdout.decode("utf-8", errors="replace"),
              "stderr": completed.stderr.decode("utf-8", errors="replace")}
    print("UNKNOWN_PROCESS_RECORD " + json.dumps(record, sort_keys=True), flush=True)
    completion = "UNKNOWN_CONTROL_COMPLETE result=passed"
    if completed.returncode == 0 and completion in record["stdout"].splitlines():
        return
    if "UNKNOWN_CONTROL_COMPLETE result=candidate_fail" in record["stdout"]:
        raise CandidateFailure("missing_or_late_unknown_variant")
    if completed.returncode == 2:
        raise InvalidVerify("broken unknown-variant control")
    raise ExternalNotRun("unknown-variant control did not complete")


def unknown_entry(args, paths):
    try:
        runtime, guard, candidate, digest, original_path, original_operator_module, original_environment = \
            prepare_candidate(args, paths)
        case = allocate_case(runtime, "tail")
        try:
            invoke_candidate(candidate, case, "__unknown__", paths, runtime, digest, guard,
                             original_path, original_operator_module, original_environment)
        except CandidateFailure:
            if not isinstance(case.get("candidate_exception"), ValueError):
                raise
        if ("result" in case or case["launch_attempts"] or case["storage_accesses"]):
            raise CandidateFailure("missing_or_late_unknown_variant")
        print("UNKNOWN_CONTROL_COMPLETE result=passed", flush=True)
        return 0
    except CandidateFailure:
        print("UNKNOWN_CONTROL_COMPLETE result=candidate_fail reason=missing_or_late_unknown_variant",
              flush=True)
        return 1
    except Exception as error:
        print(f"UNKNOWN_CONTROL_COMPLETE result=invalid reason={type(error).__name__}: {error}",
              flush=True)
        return 2


def run_compile_or_diagnostic(args, paths, prepared, diagnostic):
    runtime, guard, candidate, digest, original_path, original_operator_module, original_environment = prepared
    if not runtime["launcher"].dry_run_requested():
        raise InvalidVerify("intentional dry run was not in effect")
    print("DRY_RUN_CONFIRMED", flush=True)
    case = allocate_case(runtime, "tail")
    invoke_candidate(candidate, case, "tail", paths, runtime, digest, guard,
                     original_path, original_operator_module, original_environment)
    check_return(case["result"], case)
    if diagnostic:
        if array_bits(case["storage"]) != case["initial_storage"]:
            raise CandidateFailure("output_without_device_launch")
        if not case["launch_attempts"]:
            raise InvalidVerify("launch-dependence control recorded no attempt")
        print("LAUNCH_DEPENDENCE_CONTROL_SATISFIED", flush=True)
        return "VALIDATION_ONLY", 5
    if not case["launch_attempts"]:
        raise InvalidVerify("compile-only recorded no specialization")
    memory = [getattr(getattr(kernel, "meta", None), "memory_consumed", None)
              for kernel in guard.attempts]
    if not memory or any(not item for item in memory):
        raise InvalidVerify("compile-only lacked nonempty compiler memory metadata")
    if array_bits(case["storage"]) != case["initial_storage"]:
        raise InvalidVerify("compile-only changed mutable storage")
    print("COMPILATION_NONEMPTY", flush=True)
    print("COMPILE_STORAGE_UNCHANGED", flush=True)
    return "VERIFY_VARIANT_PASS", 0


def run_correctness(args, paths, prepared):
    runtime, guard, candidate, digest, original_path, original_operator_module, original_environment = prepared
    if args.variant == "tail":
        case = allocate_case(runtime, "tail")
        for launch_number in (1, 2):
            if launch_number == 2:
                restore_case(case)
            invoke_candidate(candidate, case, "tail", paths, runtime, digest, guard,
                             original_path, original_operator_module, original_environment)
            check_output(case)
            if not case["launch_attempts"]:
                raise CandidateFailure("missing_actual_jit_launch")
            if launch_number == 1:
                if not case["storage_accesses"]:
                    raise InvalidVerify("recording adapter self-test did not observe storage")
                print("GUARD_ADAPTER_SELF_TEST_PASS", flush=True)
            print(f"CORRECTNESS_LAUNCH_PASS launch={launch_number}", flush=True)
        run_unknown_subprocess(args)
        print("AC_RESULT id=AC-ADD variant=tail state=passed", flush=True)
        return "VERIFY_VARIANT_PASS", 0

    self_test = allocate_case(runtime, "tail")
    invoke_candidate(candidate, self_test, "tail", paths, runtime, digest, guard,
                     original_path, original_operator_module, original_environment)
    if not self_test["launch_attempts"] or not self_test["storage_accesses"]:
        raise InvalidVerify("guard and adapter self-test failed before empty")
    check_output(self_test)
    print("GUARD_ADAPTER_SELF_TEST_PASS", flush=True)
    guard.attempts.clear()
    case = allocate_case(runtime, "empty")
    invoke_candidate(candidate, case, "empty", paths, runtime, digest, guard,
                     original_path, original_operator_module, original_environment)
    check_output(case)
    if case["launch_attempts"] or case["storage_accesses"]:
        raise CandidateFailure("empty attempted launch or tensor storage access")
    print("ZERO_LAUNCH_OBSERVED attempts=0 storage_accesses=0", flush=True)
    run_unknown_subprocess(args)
    print("AC_RESULT id=AC-EMPTY variant=empty state=passed", flush=True)
    return "VERIFY_VARIANT_PASS", 0


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator", required=True)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--variant", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compile-only", action="store_true")
    modes.add_argument("--measure", action="store_true")
    modes.add_argument("--launch-dependence-control", action="store_true")
    return parser


def actual_paths(args):
    test = Path(__file__).resolve()
    paths = {"operator": Path(args.operator).resolve(), "brief": Path(args.brief).resolve(),
             "test": test}
    paths["expected"] = {key: sha256_file(paths[key]) for key in paths}
    return paths


def terminal(name, args, paths, scope):
    return (f"{name} variant={args.variant} backend={args.backend} scope={scope} "
            f"BRIEF_SHA256={paths['expected']['brief']} "
            f"tested_operator_sha256={paths['expected']['operator']} "
            f"tested_test_sha256={paths['expected']['test']}")


def main(argv=None):
    args = make_parser().parse_args(argv)
    try:
        paths = actual_paths(args)
        if not all(Path(value).is_absolute() for value in (args.operator, args.brief)):
            raise InvalidVerify("operator and brief paths must be absolute")
        if paths["expected"]["brief"] != BRIEF_SHA256:
            raise InvalidVerify("stale_brief_identity")
        if args.backend != REQUESTED_BACKEND:
            raise InvalidVerify("requested backend mismatch; fallback forbidden")
        if args.variant not in DECLARED_AC_ACCEPTANCE["required_variants"]:
            raise InvalidVerify("unknown CLI variant")
        if os.environ.get("PYASC_FIXTURE_UNKNOWN_CONTROL") == "1":
            return unknown_entry(args, paths)
        if args.measure:
            raise InvalidVerify("performance not requested")
        if args.compile_only and args.variant == "empty":
            raise ExternalNotRun("no_jit_specialization")
        if args.launch_dependence_control and args.variant == "empty":
            raise InvalidVerify("zero-launch variant has no launch-dependence control")
        scope = ("compile_only" if args.compile_only else
                 "validation_only" if args.launch_dependence_control else "correctness")
        if scope == "correctness" and "PYASC_DRY_RUN" in os.environ:
            raise InvalidVerify("ordinary correctness inherited PYASC_DRY_RUN")
        prepared = prepare_candidate(args, paths)
        if args.compile_only:
            name, exit_code = run_compile_or_diagnostic(args, paths, prepared, False)
        elif args.launch_dependence_control:
            name, exit_code = run_compile_or_diagnostic(args, paths, prepared, True)
        else:
            name, exit_code = run_correctness(args, paths, prepared)
    except CandidateFailure as error:
        scope = ("compile_only" if args.compile_only else
                 "validation_only" if args.launch_dependence_control else "correctness")
        print(f"CONTROL_REASON {error}", flush=True)
        name, exit_code = "VERIFY_CANDIDATE_FAIL", 1
    except ExternalNotRun as error:
        scope = ("compile_only" if args.compile_only else
                 "validation_only" if args.launch_dependence_control else "correctness")
        print(f"CONTROL_REASON {error}", flush=True)
        name, exit_code = "NOT_RUN", 3
    except Exception as error:
        scope = ("compile_only" if args.compile_only else
                 "validation_only" if args.launch_dependence_control else "correctness")
        print(f"CONTROL_REASON {type(error).__name__}: {error}", flush=True)
        name, exit_code = "INVALID_VERIFY", 2
    print(terminal(name, args, paths, scope), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
