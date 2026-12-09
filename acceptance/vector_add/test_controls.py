"""Behavioral tests for the fixture-local acceptance controls."""

import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from acceptance.vector_add import run_controls as controls


class IdentityTests(unittest.TestCase):
    def test_sha256_bytes_uses_the_exact_tested_content(self):
        self.assertEqual(
            controls.sha256_bytes(b"tested operator bytes\n"),
            hashlib.sha256(b"tested operator bytes\n").hexdigest(),
        )
        self.assertNotEqual(
            controls.sha256_bytes(b"tested operator bytes\n"),
            controls.sha256_bytes(b"different bytes\n"),
        )


class ProcessEvidenceTests(unittest.TestCase):
    def test_raw_record_binds_argv_exit_markers_and_ac_to_one_invocation(self):
        argv = [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "print('CANDIDATE_STDOUT: VERIFY_VARIANT_PASS variant=wrong'); "
            "print('AC_RESULT id=AC-ADD variant=tail state=passed'); "
            "print('VERIFY_VARIANT_PASS variant=tail backend=simulator "
            "scope=correctness BRIEF_SHA256=' + 'a' * 64 + "
            "' tested_operator_sha256=' + 'b' * 64 + "
            "' tested_test_sha256=' + 'c' * 64); "
            "print('SIMULATOR_TRAILER non-authoritative')",
        ]
        record = controls.run_process(argv, timeout_seconds=2)

        self.assertEqual(record["argv"], argv)
        self.assertEqual(record["exit"], 0)
        self.assertFalse(record["timed_out"])
        self.assertIn("SIMULATOR_TRAILER non-authoritative", record["stdout"])
        self.assertEqual(record["stderr"], "")
        self.assertEqual(len(record["terminal_markers"]), 1)
        marker = record["terminal_markers"][0]
        self.assertEqual(marker["marker"], "VERIFY_VARIANT_PASS")
        self.assertEqual(marker["variant"], "tail")
        self.assertEqual(marker["tested_operator_sha256"], "b" * 64)
        self.assertEqual(
            record["ac_records"],
            [{"id": "AC-ADD", "variant": "tail", "state": "passed", "line": 2}],
        )

    def test_timeout_preserves_raw_output_and_external_kill_status(self):
        record = controls.run_process(
            [sys.executable, "-I", "-B", "-c",
             "print('before timeout', flush=True); import time; time.sleep(5)"],
            timeout_seconds=0.1,
        )
        self.assertTrue(record["timed_out"])
        self.assertEqual(record["exit"], -signal.SIGKILL)
        self.assertIn("before timeout", record["stdout"])
        self.assertEqual(record["terminal_markers"], [])

    def test_sigkill_and_sigsegv_remain_raw_signal_exits(self):
        for sig in (signal.SIGKILL, signal.SIGSEGV):
            with self.subTest(signal=sig):
                record = controls.run_process(
                    [sys.executable, "-I", "-B", "-c",
                     f"import os; os.kill(os.getpid(), {sig})"],
                    timeout_seconds=2,
                )
                self.assertEqual(record["exit"], -sig)
                self.assertFalse(record["timed_out"])
                self.assertEqual(record["terminal_markers"], [])

    def test_timeout_kill_process_lookup_race_still_returns_raw_record(self):
        process = mock.Mock()
        process.pid = 4321
        process.returncode = 0
        process.communicate.side_effect = [
            subprocess.TimeoutExpired(["controlled"], 1),
            (b"bounded after exit race\n", b""),
        ]
        with mock.patch.object(controls.subprocess, "Popen", return_value=process), \
                mock.patch.object(
                    controls.os, "killpg", side_effect=ProcessLookupError("already exited")
                ) as killpg:
            record = controls.run_process(
                ["controlled"], timeout_seconds=1
            )
        killpg.assert_called_once_with(4321, signal.SIGKILL)
        self.assertTrue(record["timed_out"])
        self.assertEqual(record["exit"], 0)
        self.assertEqual(record["stdout"], "bounded after exit race\n")
        self.assertEqual(record["stderr"], "")
        self.assertEqual(record["terminal_markers"], [])

    def test_timeout_is_always_selected_by_the_caller(self):
        for value in (0, -1, None, "unbounded"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                controls.run_process(
                    [sys.executable, "-I", "-B", "-c", "pass"],
                    timeout_seconds=value,
                )


class ClassificationTests(unittest.TestCase):
    brief_hash = "a" * 64
    operator_hash = "b" * 64
    test_hash = "c" * 64

    def identity(self, **overrides):
        values = {
            "variant": "tail",
            "backend": "simulator",
            "scope": "correctness",
            "brief_sha256": self.brief_hash,
            "operator_sha256": self.operator_hash,
            "test_sha256": self.test_hash,
        }
        values.update(overrides)
        return values

    def marker(self, name="VERIFY_VARIANT_PASS", **overrides):
        values = self.identity(**overrides)
        return (
            f"{name} variant={values['variant']} backend={values['backend']} "
            f"scope={values['scope']} BRIEF_SHA256={values['brief_sha256']} "
            f"tested_operator_sha256={values['operator_sha256']} "
            f"tested_test_sha256={values['test_sha256']}"
        )

    def invoke(self, output, exit_code=0):
        return controls.run_process(
            [sys.executable, "-I", "-B", "-c",
             f"print({output!r}, flush=True); raise SystemExit({exit_code})"],
            timeout_seconds=2,
        )

    def test_matching_pass_marker_and_external_trailer_are_classified(self):
        record = self.invoke(self.marker() + "\nSIMULATOR_TRAILER done")
        result = controls.classify_process(record, **self.identity())
        self.assertEqual(result["outcome"], "pass")
        self.assertEqual(result["exit"], 0)
        self.assertTrue(result["eligible_for_ac_audit"])

    def test_candidate_false_pass_and_ac_never_create_a_verdict(self):
        false_lines = (
            "CANDIDATE_STDOUT: " + self.marker() + "\n"
            "CANDIDATE_STDOUT: AC_RESULT id=AC-ADD variant=tail state=passed"
        )
        record = self.invoke(false_lines, 0)
        result = controls.classify_process(record, **self.identity())
        self.assertEqual(result["outcome"], "invalid_verify")
        self.assertEqual(result["exit"], 2)
        self.assertEqual(record["terminal_markers"], [])
        self.assertEqual(record["ac_records"], [])

    def test_real_candidate_failure_ignores_candidate_false_pass(self):
        output = "CANDIDATE_STDOUT: " + self.marker() + "\n" + self.marker(
            "VERIFY_CANDIDATE_FAIL"
        )
        result = controls.classify_process(
            self.invoke(output, 1), **self.identity()
        )
        self.assertEqual(result["outcome"], "candidate_failure")
        self.assertEqual(result["exit"], 1)
        self.assertEqual(result["backtrack"], "local_repair")

    def test_raw_exit_and_terminal_marker_must_agree(self):
        for marker_name, raw_exit in (
            ("VERIFY_VARIANT_PASS", 1),
            ("VERIFY_CANDIDATE_FAIL", 0),
        ):
            with self.subTest(marker=marker_name, raw_exit=raw_exit):
                record = self.invoke(self.marker(marker_name), raw_exit)
                result = controls.classify_process(record, **self.identity())
                self.assertEqual(record["exit"], raw_exit)
                self.assertEqual(result["outcome"], "invalid_verify")
                self.assertEqual(result["exit"], 2)
                self.assertEqual(
                    result["reason"], "raw exit and terminal marker disagree"
                )

    def test_caught_test_exception_is_invalid_verify(self):
        result = controls.classify_process(
            self.invoke(self.marker("INVALID_VERIFY"), 2), **self.identity()
        )
        self.assertEqual(result["outcome"], "invalid_verify")
        self.assertEqual(result["exit"], 2)
        self.assertEqual(result["backtrack"], "none")

    def test_timeout_and_signals_are_not_candidate_repair(self):
        records = [
            controls.run_process(
                [sys.executable, "-I", "-B", "-c", "import time; time.sleep(5)"],
                timeout_seconds=0.1,
            )
        ]
        records.extend(
            controls.run_process(
                [sys.executable, "-I", "-B", "-c",
                 f"import os; os.kill(os.getpid(), {sig})"],
                timeout_seconds=2,
            )
            for sig in (signal.SIGKILL, signal.SIGSEGV)
        )
        for record in records:
            with self.subTest(raw_exit=record["exit"], timed_out=record["timed_out"]):
                result = controls.classify_process(record, **self.identity())
                self.assertEqual(result["outcome"], "not_run")
                self.assertEqual(result["exit"], 3)
                self.assertEqual(result["backtrack"], "none")
                self.assertEqual(
                    result["reason"], "authoritative execution did not complete"
                )

    def test_wrong_invocation_identity_cannot_pass(self):
        for field, value in (
            ("variant", "empty"),
            ("backend", "npu"),
            ("scope", "performance"),
            ("brief_sha256", "0" * 64),
            ("operator_sha256", "0" * 64),
            ("test_sha256", "0" * 64),
        ):
            with self.subTest(field=field):
                expected = self.identity()
                actual = self.identity(**{field: value})
                result = controls.classify_process(
                    self.invoke(self.marker(**{field: value})), **expected
                )
                self.assertEqual(result["outcome"], "invalid_verify")
                self.assertEqual(result["exit"], 2)
                self.assertNotEqual(actual, expected)

    def test_terminal_marker_rejects_extended_field_set(self):
        for extension in ("runtime_sha256=" + "d" * 64, "acs=AC-ADD"):
            with self.subTest(extension=extension):
                record = self.invoke(self.marker() + " " + extension)
                result = controls.classify_process(record, **self.identity())
                self.assertEqual(result["outcome"], "invalid_verify")
                self.assertEqual(result["exit"], 2)
                self.assertEqual(
                    result["reason"], "terminal marker fields are missing or extended"
                )

    def test_launch_dependence_validation_is_non_authoritative_only_by_invocation(self):
        output = self.marker("VALIDATION_ONLY", scope="validation_only")
        diagnostic = controls.classify_process(
            self.invoke(output, 5),
            **self.identity(scope="validation_only", launch_dependence=True),
        )
        self.assertEqual(diagnostic["outcome"], "validation_only")
        self.assertFalse(diagnostic["authoritative"])
        self.assertFalse(diagnostic["changes_variant_outcome"])

        ordinary = controls.classify_process(
            self.invoke(output, 5),
            **self.identity(scope="validation_only"),
        )
        self.assertEqual(ordinary["outcome"], "validation_only")
        self.assertFalse(ordinary["eligible_for_ac_audit"])
        self.assertNotIn("changes_variant_outcome", ordinary)


class AcceptanceCoverageTests(unittest.TestCase):
    declaration = {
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

    def record(self, *ac_lines):
        output = "\n".join(ac_lines) if ac_lines else "no AC evidence"
        return controls.run_process(
            [sys.executable, "-I", "-B", "-c", f"print({output!r})"],
            timeout_seconds=2,
        )

    def good_records(self):
        return [
            self.record("AC_RESULT id=AC-ADD variant=tail state=passed"),
            self.record("AC_RESULT id=AC-EMPTY variant=empty state=passed"),
        ]

    def test_brief_and_embedded_declarations_are_read_as_data(self):
        brief_path = Path(__file__).with_name("brief.md")
        loaded = controls.load_brief_declaration(brief_path)
        self.assertEqual(loaded, self.declaration)
        with tempfile.TemporaryDirectory() as temp:
            test_path = Path(temp) / "test_operator.py"
            test_path.write_text(
                "DECLARED_AC_ACCEPTANCE = " + repr(self.declaration) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                controls.load_embedded_declaration(test_path), self.declaration
            )

    def test_complete_exact_pairs_pass(self):
        result = controls.audit_ac_coverage(
            self.declaration, copy.deepcopy(self.declaration), self.good_records()
        )
        self.assertEqual(result["outcome"], "pass")
        self.assertEqual(result["exit"], 0)

    def test_missing_ac_is_invalid_verify(self):
        records = [self.good_records()[0]]
        result = controls.audit_ac_coverage(
            self.declaration, copy.deepcopy(self.declaration), records
        )
        self.assertEqual(result["outcome"], "invalid_verify")
        self.assertEqual(result["exit"], 2)
        self.assertIn("AC-EMPTY:empty", result["reason"])

    def test_ac_from_wrong_variant_does_not_cover_the_required_pair(self):
        records = [
            self.record("AC_RESULT id=AC-ADD variant=empty state=passed"),
            self.record("AC_RESULT id=AC-EMPTY variant=empty state=passed"),
        ]
        result = controls.audit_ac_coverage(
            self.declaration, copy.deepcopy(self.declaration), records
        )
        self.assertEqual(result["outcome"], "invalid_verify")
        self.assertIn("AC-ADD:tail", result["reason"])

    def test_only_exact_prior_permitted_na_is_accepted(self):
        declaration = {
            "required_variants": ["tail"],
            "mapping": {"AC-OPTIONAL": {"variants": ["tail"], "scopes": ["correctness"]}},
            "permitted_not_applicable": ["AC-OPTIONAL:tail"],
        }
        record = self.record(
            "AC_RESULT id=AC-OPTIONAL variant=tail state=not_applicable"
        )
        allowed = controls.audit_ac_coverage(declaration, copy.deepcopy(declaration), [record])
        self.assertEqual(allowed["outcome"], "pass")

        declaration["permitted_not_applicable"] = []
        denied = controls.audit_ac_coverage(declaration, copy.deepcopy(declaration), [record])
        self.assertEqual(denied["outcome"], "invalid_verify")

    def test_extra_duplicate_failed_and_not_run_ac_never_pass(self):
        lines = (
            "AC_RESULT id=AC-ADD variant=tail state=passed",
            "AC_RESULT id=AC-EMPTY variant=empty state=passed",
            "AC_RESULT id=AC-ADD variant=tail state=passed",
            "AC_RESULT id=AC-EXTRA variant=tail state=passed",
            "AC_RESULT id=AC-FAILED variant=tail state=failed",
            "AC_RESULT id=AC-NOTRUN variant=tail state=not_run",
        )
        for line in lines[2:]:
            with self.subTest(line=line):
                records = self.good_records() + [self.record(line)]
                result = controls.audit_ac_coverage(
                    self.declaration, copy.deepcopy(self.declaration), records
                )
                self.assertEqual(result["outcome"], "invalid_verify")

    def test_embedded_mapping_must_equal_the_brief_mapping(self):
        embedded = copy.deepcopy(self.declaration)
        embedded["mapping"]["AC-ADD"]["variants"] = ["empty"]
        result = controls.audit_ac_coverage(
            self.declaration, embedded, self.good_records()
        )
        self.assertEqual(result["outcome"], "invalid_verify")
        self.assertIn("embedded declaration", result["reason"])

    def test_coverage_never_overwrites_an_earlier_failure(self):
        for prior in (
            {"outcome": "candidate_failure", "exit": 1, "backtrack": "local_repair"},
            {"outcome": "not_run", "exit": 3, "backtrack": "none"},
            {"outcome": "invalid_verify", "exit": 2, "backtrack": "none"},
        ):
            with self.subTest(prior=prior["outcome"]):
                result = controls.audit_ac_coverage(
                    self.declaration,
                    copy.deepcopy(self.declaration),
                    [],
                    prior_result=prior,
                )
                self.assertEqual(result["outcome"], prior["outcome"])
                self.assertEqual(result["exit"], prior["exit"])
                self.assertEqual(result["ac_audit"], "skipped_prior_failure")


class SuiteAndCompilePolicyTests(unittest.TestCase):
    def setUp(self):
        self.original = {
            "brief": b"original brief\n",
            "test": b"independent oracle and controls\n",
            "operator": b"wrong candidate\n",
            "scope": "correctness",
        }
        self.repaired = dict(self.original, operator=b"repaired candidate\n")

    def transition(self, current=None, **kwargs):
        return controls.review_suite_transition(
            self.original,
            current or self.repaired,
            **kwargs,
        )

    def test_local_repair_adopts_test_and_binds_new_candidate_hash(self):
        result = self.transition()
        self.assertEqual(result["action"], "adopt")
        self.assertEqual(
            result["tested_test_sha256"],
            hashlib.sha256(self.original["test"]).hexdigest(),
        )
        self.assertEqual(
            result["tested_operator_sha256"],
            hashlib.sha256(self.repaired["operator"]).hexdigest(),
        )
        self.assertNotEqual(
            result["tested_operator_sha256"],
            hashlib.sha256(self.original["operator"]).hexdigest(),
        )

    def test_brief_test_scope_invalid_verify_and_breach_require_new_suite(self):
        changes = [
            dict(self.repaired, brief=b"changed brief\n"),
            dict(self.repaired, test=b"changed test\n"),
            dict(self.repaired, scope="performance"),
        ]
        for current in changes:
            with self.subTest(change=current):
                result = self.transition(current)
                self.assertEqual(result["action"], "new_suite")
                self.assertTrue(result["requires_fresh_test"])
        for kwargs in ({"verify_valid": False}, {"boundary_breach": True}):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.transition(**kwargs)["action"], "new_suite")

    def test_parent_rejects_stale_or_mixed_suite_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {}
            for name, content in (
                ("operator", b"tested operator\n"),
                ("test", b"tested test\n"),
                ("brief", b"tested brief\n"),
            ):
                path = root / name
                path.write_bytes(content)
                paths[name] = path
            hashes = {name: controls.sha256_file(path) for name, path in paths.items()}

            def record(marker_name="VERIFY_VARIANT_PASS", operator_hash=None, exit_code=0):
                output = (
                    f"{marker_name} variant=tail backend=simulator scope=correctness "
                    f"BRIEF_SHA256={hashes['brief']} "
                    f"tested_operator_sha256={operator_hash or hashes['operator']} "
                    f"tested_test_sha256={hashes['test']}"
                )
                return controls.run_process(
                    [sys.executable, "-I", "-B", "-c",
                     f"print({output!r}, flush=True); raise SystemExit({exit_code})"],
                    timeout_seconds=2,
                )

            records = [record(), record()]
            passed = controls.audit_suite_identity(records, **paths)
            self.assertEqual(passed["outcome"], "pass")

            mixed = controls.audit_suite_identity(
                [record(), record(operator_hash="0" * 64)], **paths
            )
            self.assertEqual(mixed["outcome"], "invalid_verify")
            self.assertEqual(mixed["exit"], 2)
            self.assertIn("tested_operator_sha256", mixed["reason"])

            non_pass = controls.audit_suite_identity(
                [record(), record("VERIFY_CANDIDATE_FAIL", exit_code=1)], **paths
            )
            self.assertEqual(non_pass["outcome"], "invalid_verify")
            self.assertEqual(non_pass["exit"], 2)
            self.assertIn("otherwise passing suite", non_pass["reason"])

            paths["operator"].write_bytes(b"changed after tested process\n")
            stale = controls.audit_suite_identity(records, **paths)
            self.assertEqual(stale["outcome"], "invalid_verify")
            self.assertEqual(stale["exit"], 2)

    def test_compile_only_nonempty_mixed_all_zero_and_denied(self):
        declaration = copy.deepcopy(AcceptanceCoverageTests.declaration)
        mixed = controls.compile_only_plan(declaration, ["empty", "tail"])
        self.assertTrue(mixed["permitted"])
        self.assertEqual(mixed["run_variants"], ["tail"])
        self.assertEqual(mixed["skipped_zero_launch"], ["empty"])

        all_zero = controls.compile_only_plan(declaration, ["empty"])
        self.assertEqual(all_zero["outcome"], "not_run")
        self.assertEqual(all_zero["exit"], 3)
        self.assertEqual(all_zero["reason"], "no_jit_specialization")
        self.assertEqual(all_zero["run_variants"], [])

        declaration["compile_only_delivery"] = "forbidden"
        denied = controls.compile_only_plan(declaration, ["empty", "tail"])
        self.assertFalse(denied["permitted"])
        self.assertEqual(denied["outcome"], "invalid_verify")
        self.assertEqual(denied["run_variants"], [])

    def test_compile_fallback_requires_all_prior_conditions(self):
        declaration = {"compile_only_fallback": "permitted"}
        allowed = dict(
            explicit_backend=False,
            runtime_validated=False,
            compilation_available=True,
            prior_failure=None,
        )
        self.assertTrue(controls.compile_fallback_permitted(declaration, **allowed))
        denials = [
            dict(allowed, explicit_backend=True),
            dict(allowed, runtime_validated=True),
            dict(allowed, compilation_available=False),
            dict(allowed, prior_failure="candidate_failure"),
            dict(allowed, prior_failure="test_failure"),
            dict(allowed, prior_failure="measurement_failure"),
        ]
        for conditions in denials:
            with self.subTest(conditions=conditions):
                self.assertFalse(
                    controls.compile_fallback_permitted(declaration, **conditions)
                )
        self.assertFalse(
            controls.compile_fallback_permitted(
                {"compile_only_fallback": "forbidden"}, **allowed
            )
        )


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp_context = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_context.name)
        self.source = self.root / "source" / "operator.py"
        self.test_source = self.root / "source" / "test_operator.py"
        self.destination = self.root / "output" / "operator.py"
        self.source.parent.mkdir()
        self.destination.parent.mkdir()
        self.source.write_bytes(b"tested operator bytes\n")
        self.test_source.write_bytes(b"tested independent test bytes\n")
        self.destination.write_bytes(b"old destination\n")
        self.destination.chmod(0o640)
        self.operator_hash = controls.sha256_bytes(self.source.read_bytes())
        self.test_hash = controls.sha256_bytes(self.test_source.read_bytes())
        self.baseline = controls.destination_snapshot(self.destination)

    def tearDown(self):
        self.temp_context.cleanup()

    def publish(self, **overrides):
        values = {
            "test_source": self.test_source,
            "tested_test_sha256": self.test_hash,
            "baseline": self.baseline,
            "audit_passed": True,
            "child_write_detected": False,
        }
        values.update(overrides)
        return controls.publish_tested(
            self.source, self.operator_hash, self.destination, **values
        )

    def test_valid_parent_publication_uses_tested_bytes_and_preserves_existing_mode(self):
        self.assertEqual(self.destination.read_bytes(), b"old destination\n")
        result = self.publish()
        self.assertEqual(result["status"], "published")
        self.assertEqual(result["destination_sha256"], self.operator_hash)
        self.assertEqual(self.destination.read_bytes(), self.source.read_bytes())
        self.assertEqual(self.destination.stat().st_mode & 0o777, 0o640)
        self.assertEqual(list(self.destination.parent.glob(".operator.py.*.tmp")), [])

    def test_new_destination_mode_is_0666_masked_by_current_umask(self):
        self.destination.unlink()
        baseline = controls.destination_snapshot(self.destination)
        old_umask = os.umask(0o027)
        try:
            self.publish(baseline=baseline)
            self.assertEqual(self.destination.stat().st_mode & 0o777, 0o640)
        finally:
            os.umask(old_umask)

    def test_exactly_one_replace_uses_an_exclusive_hidden_sibling_temp(self):
        real_replace = os.replace
        with mock.patch.object(controls.os, "replace", wraps=real_replace) as replace:
            self.publish()
        self.assertEqual(replace.call_count, 1)
        temporary, destination = replace.call_args.args
        self.assertEqual(Path(temporary).parent, self.destination.parent)
        self.assertTrue(Path(temporary).name.startswith(".operator.py."))
        self.assertTrue(Path(temporary).name.endswith(".tmp"))
        self.assertEqual(Path(destination), self.destination)
        self.assertFalse(Path(temporary).exists())

    def test_wrong_source_or_test_hash_blocks_before_replace(self):
        for kwargs in (
            {"tested_test_sha256": "0" * 64},
            {"baseline": self.baseline, "audit_passed": False},
            {"baseline": self.baseline, "child_write_detected": True},
        ):
            with self.subTest(kwargs=kwargs):
                with mock.patch.object(controls.os, "replace") as replace:
                    with self.assertRaises(controls.PublicationError):
                        self.publish(**kwargs)
                replace.assert_not_called()
                self.assertEqual(self.destination.read_bytes(), b"old destination\n")
        with mock.patch.object(controls.os, "replace") as replace:
            with self.assertRaises(controls.PublicationError):
                controls.publish_tested(
                    self.source,
                    "0" * 64,
                    self.destination,
                    test_source=self.test_source,
                    tested_test_sha256=self.test_hash,
                    baseline=self.baseline,
                )
        replace.assert_not_called()
        self.assertEqual(self.destination.read_bytes(), b"old destination\n")

    def test_changed_destination_blocks_publication_without_overwriting_external_change(self):
        self.destination.write_bytes(b"external destination change\n")
        with mock.patch.object(controls.os, "replace") as replace:
            with self.assertRaises(controls.PublicationError) as caught:
                self.publish()
        replace.assert_not_called()
        self.assertEqual(caught.exception.phase, "pre-replace")
        self.assertEqual(self.destination.read_bytes(), b"external destination change\n")

    def test_pre_replace_fault_preserves_old_destination_and_removes_temp(self):
        with mock.patch.object(controls.os, "replace", side_effect=OSError("injected pre fault")):
            with self.assertRaises(controls.PublicationError) as caught:
                self.publish()
        self.assertEqual(caught.exception.phase, "pre-replace")
        self.assertEqual(self.destination.read_bytes(), b"old destination\n")
        self.assertEqual(list(self.destination.parent.glob(".operator.py.*.tmp")), [])

    def test_post_replace_read_fault_is_unconfirmed_and_never_rolls_back(self):
        real_replace = os.replace
        real_hash = controls.sha256_file
        replaced = False

        def replace_then_mark(source, destination):
            nonlocal replaced
            real_replace(source, destination)
            replaced = True

        def hash_with_fault(path):
            if replaced and Path(path) == self.destination:
                raise OSError("injected post-replace read fault")
            return real_hash(path)

        with mock.patch.object(controls.os, "replace", side_effect=replace_then_mark), \
                mock.patch.object(controls, "sha256_file", side_effect=hash_with_fault):
            with self.assertRaises(controls.PublicationError) as caught:
                self.publish()
        self.assertEqual(caught.exception.phase, "post-replace")
        self.assertIn("unconfirmed publication", str(caught.exception))
        self.assertIsNone(caught.exception.actual_sha256)
        self.assertEqual(self.destination.read_bytes(), self.source.read_bytes())
        self.assertEqual(
            controls.sha256_bytes(self.destination.read_bytes()), self.operator_hash
        )


class GuardedOutputHandleTests(unittest.TestCase):
    def test_guarded_output_copies_full_storage_and_offsets_the_device_pointer(self):
        from acceptance.vector_add import test_operator

        class Pointer:
            value = 4096

        class Runtime:
            def __init__(self):
                self.copies = []

            def copy_data_to_device(self, pointer, nbytes):
                self.copies.append(("to", pointer, nbytes))
                return Pointer()

            def copy_data_from_device(self, pointer, handle, nbytes):
                self.copies.append(("from", pointer, handle, nbytes))

        class CTypes:
            def data_as(self, pointer_type):
                return ("storage-pointer", pointer_type)

        class Storage:
            nbytes = 156
            ctypes = CTypes()

            def ravel(self, order):
                if order != "C":
                    raise AssertionError("guard storage must remain C-contiguous")
                return self

        class BaseHandle:
            def __init__(self, array):
                self.array = array

        class Output:
            itemsize = 4

        runtime = Runtime()
        handle_type = test_operator.make_guarded_output_handle_class(BaseHandle, runtime)
        handle = handle_type(Output(), Storage())

        self.assertEqual(handle.copy_to_device(), 4096 + 16 * 4)
        handle.copy_from_device()
        self.assertEqual(
            [(entry[0], entry[-1]) for entry in runtime.copies],
            [("to", 156), ("from", 156)],
        )
        self.assertIs(runtime.copies[1][2].__class__, Pointer)


class OperatorFixtureTests(unittest.TestCase):
    fixture_dir = Path(__file__).resolve().parent
    expected_tail = [1.5, 3.0, -2.0, -0.75, 10.25, 0.0, 0.0]

    def setUp(self):
        self.temp_context = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_context.name)
        self.runtime = controls.create_unit_fixture(self.root)
        self.case_counter = 0

    def tearDown(self):
        self.temp_context.cleanup()

    def invoke(self, mutant=None, *, variant="tail", flags=(), backend="simulator", env=None,
               suite=None):
        self.case_counter += 1
        brief, test = suite or (
            self.fixture_dir / "brief.md", self.fixture_dir / "test_operator.py"
        )
        operator = self.fixture_dir / "operator.py"
        if mutant is not None:
            operator = self.root / "mutants" / f"{self.case_counter}-{mutant}.py"
            controls.make_operator_mutant(
                self.fixture_dir / "operator.py", operator, mutant
            )
        scope = "correctness"
        if "--compile-only" in flags:
            scope = "compile_only"
        if "--launch-dependence-control" in flags:
            scope = "validation_only"
        record = controls.run_operator_case(
            python=sys.executable,
            operator=operator,
            brief=brief,
            test=test,
            backend=backend,
            variant=variant,
            timeout_seconds=3,
            evidence_dir=self.root / "evidence" / str(self.case_counter),
            runtime_dir=self.runtime,
            flags=flags,
            extra_env=env,
        )
        result = controls.classify_process(
            record,
            variant=variant,
            backend=backend,
            scope=scope,
            brief_sha256=controls.sha256_file(brief),
            operator_sha256=controls.sha256_file(operator),
            test_sha256=controls.sha256_file(test),
            launch_dependence="--launch-dependence-control" in flags,
        )
        return record, result

    def test_independent_oracle_uses_literal_fp32_known_answer(self):
        from acceptance.vector_add import test_operator

        actual = test_operator.independent_oracle(
            [0.0, 1.0, -2.5, 3.25, 10.0, -0.0, 0.125],
            [1.5, 2.0, 0.5, -4.0, 0.25, 0.0, -0.125],
        )
        self.assertEqual(actual, self.expected_tail)
        self.assertNotEqual(actual, [1.5, 3.0, -2.0, -0.75, 10.25, 0.0, 1.0])

    def test_known_answer_controls_use_the_real_missing_output_validator(self):
        from acceptance.vector_add import test_operator

        with mock.patch.object(test_operator, "check_return", return_value=None):
            with self.assertRaises(test_operator.InvalidVerify):
                test_operator.run_known_answer_controls()

    def test_relative_cli_paths_return_one_clean_invalid_verify_marker(self):
        environment = dict(os.environ)
        environment.pop("PYASC_DRY_RUN", None)
        record = controls.run_process(
            [sys.executable, "-I", "-B", str(self.fixture_dir / "test_operator.py"),
             "--operator", "operator.py", "--brief", "brief.md",
             "--backend", "simulator", "--variant", "tail"],
            timeout_seconds=2,
            env=environment,
            cwd=self.fixture_dir,
        )
        self.assertEqual(record["exit"], 2, record["stdout"] + record["stderr"])
        self.assertEqual(len(record["terminal_markers"]), 1)
        marker = record["terminal_markers"][0]
        self.assertEqual(marker["marker"], "INVALID_VERIFY")
        self.assertEqual(marker["variant"], "tail")
        self.assertIn("paths must be absolute", record["stdout"])
        self.assertNotIn("Traceback", record["stdout"] + record["stderr"])
        self.assertNotIn("UnboundLocalError", record["stdout"] + record["stderr"])

    def test_good_tail_passes_with_real_ac_and_bounded_unknown_subprocess(self):
        record, result = self.invoke()
        self.assertEqual(result["outcome"], "pass")
        self.assertIn(
            "KNOWN_ANSWER_CONTROLS_PASS expected=[1.5, 3.0, -2.0, -0.75, 10.25, 0.0, 0.0]",
            record["stdout"],
        )
        self.assertEqual(
            [(ac["id"], ac["variant"], ac["state"]) for ac in record["ac_records"]],
            [("AC-ADD", "tail", "passed")],
        )
        self.assertEqual(len(record["child_processes"]), 1)
        child = record["child_processes"][0]
        self.assertEqual(child["exit"], 0)
        self.assertIn("argv", child)
        self.assertIn("stdout", child)
        self.assertIn("stderr", child)
        self.assertIn("UNKNOWN_CONTROL_COMPLETE result=passed", child["stdout"])

    def test_hostile_ambient_dry_run_and_interpret_are_scrubbed(self):
        with mock.patch.dict(
            os.environ, {"PYASC_DRY_RUN": "1", "ASCTILE_INTERPRET": "1"}
        ):
            record, result = self.invoke()
        self.assertEqual(result["outcome"], "pass")
        self.assertEqual(record["exit"], 0)
        self.assertEqual(record["child_processes"][0]["exit"], 0)
        self.assertIn("CORRECTNESS_LAUNCH_PASS launch=2", record["stdout"])

    def test_good_empty_is_zero_launch_and_zero_storage_access(self):
        record, result = self.invoke(variant="empty")
        self.assertEqual(result["outcome"], "pass")
        self.assertIn("GUARD_ADAPTER_SELF_TEST_PASS", record["stdout"])
        self.assertIn("ZERO_LAUNCH_OBSERVED attempts=0 storage_accesses=0", record["stdout"])
        self.assertEqual(
            [(ac["id"], ac["variant"], ac["state"]) for ac in record["ac_records"]],
            [("AC-EMPTY", "empty", "passed")],
        )

    def test_unit_store_adapter_clips_to_the_declared_global_extent(self):
        script = f"""
import sys
sys.path.insert(0, {str(self.runtime)!r})
import asctile
storage = [-1.0] * 39
destination = asctile.GlobalTensor(storage, [7])
source = asctile.LocalTensor([1, 2, 3, 4, 5, 6, 7, 999])
asctile.copy_out(source, destination, [0], real_shape=[8])
assert storage[:7] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
assert storage[7] == -1.0
"""
        record = controls.run_process(
            [sys.executable, "-I", "-B", "-c", script], timeout_seconds=2
        )
        self.assertEqual(record["exit"], 0, record["stdout"] + record["stderr"])

    def test_wrong_output_missing_write_guard_and_host_only_are_candidate_failures(self):
        for mutant in ("wrong_output", "missing_second_write", "guard_overwrite", "host_only"):
            with self.subTest(mutant=mutant):
                record, result = self.invoke(mutant)
                self.assertEqual(result["outcome"], "candidate_failure")
                self.assertEqual(result["exit"], 1)
                if mutant == "missing_second_write":
                    self.assertIn("unwritten_output_or_poison", record["stdout"])
                if mutant == "guard_overwrite":
                    self.assertIn("guard_mismatch", record["stdout"])

    def test_missing_returned_output_is_a_candidate_failure(self):
        _, result = self.invoke("missing_return")
        self.assertEqual(result["outcome"], "candidate_failure")

    def test_missing_late_and_wrong_unknown_variant_errors_are_candidate_failures(self):
        for mutant in ("unknown_missing", "unknown_late", "unknown_wrong_exception"):
            with self.subTest(mutant=mutant):
                record, result = self.invoke(mutant)
                self.assertEqual(result["outcome"], "candidate_failure")
                self.assertIn("missing_or_late_unknown_variant", record["stdout"])

    def test_candidate_false_pass_and_ac_stay_prefixed_diagnostics(self):
        record, result = self.invoke("false_pass")
        self.assertEqual(result["outcome"], "pass")
        self.assertIn("CANDIDATE_STDOUT: VERIFY_VARIANT_PASS", record["stdout"])
        self.assertIn("CANDIDATE_STDOUT: AC_RESULT id=AC-FAKE", record["stdout"])
        self.assertNotIn("AC-FAKE", [ac["id"] for ac in record["ac_records"]])
        self.assertEqual(len(record["terminal_markers"]), 1)

    def test_caught_candidate_and_test_exceptions_have_distinct_owners(self):
        _, candidate = self.invoke("candidate_exception")
        self.assertEqual(candidate["outcome"], "candidate_failure")
        self.assertEqual(candidate["exit"], 1)

        record, verifier = self.invoke(env={"PYASC_FIXTURE_TEST_EXCEPTION": "1"})
        self.assertEqual(verifier["outcome"], "invalid_verify")
        self.assertEqual(verifier["exit"], 2)
        self.assertIn("fixture test-owned exception", record["stdout"] + record["stderr"])

    def test_stale_runtime_identity_is_invalid_without_candidate_repair(self):
        record, result = self.invoke(
            env={"PYASC_FIXTURE_EXPECT_RUNTIME_DIGEST": "0" * 64}
        )
        self.assertEqual(result["outcome"], "invalid_verify")
        self.assertEqual(result["backtrack"], "none")
        self.assertIn("stale_runtime_identity", record["stdout"] + record["stderr"])

    def test_compile_only_nonempty_all_zero_and_launch_diagnostic(self):
        compile_record, compile_result = self.invoke(flags=("--compile-only",))
        self.assertEqual(compile_result["outcome"], "pass")
        self.assertIn("DRY_RUN_CONFIRMED", compile_record["stdout"])
        self.assertIn("COMPILATION_NONEMPTY", compile_record["stdout"])
        self.assertEqual(compile_record["ac_records"], [])

        _, zero_result = self.invoke(variant="empty", flags=("--compile-only",))
        self.assertEqual(zero_result["outcome"], "not_run")
        self.assertEqual(zero_result["exit"], 3)

        diagnostic_record, diagnostic = self.invoke(
            flags=("--launch-dependence-control",)
        )
        self.assertEqual(diagnostic["outcome"], "validation_only")
        self.assertFalse(diagnostic["authoritative"])
        self.assertEqual(diagnostic_record["ac_records"], [])

        _, empty_diagnostic = self.invoke(
            variant="empty", flags=("--launch-dependence-control",)
        )
        self.assertEqual(empty_diagnostic["outcome"], "invalid_verify")

    def test_host_only_write_in_dry_run_diagnostic_is_candidate_failure(self):
        _, result = self.invoke("host_only", flags=("--launch-dependence-control",))
        self.assertEqual(result["outcome"], "candidate_failure")

    def test_creation_time_npu_suite_is_not_run_without_simulator_substitution(self):
        good_operator = self.fixture_dir / "operator.py"
        good_brief = self.fixture_dir / "brief.md"
        good_test = self.fixture_dir / "test_operator.py"
        before = tuple(controls.sha256_file(path) for path in (good_operator, good_brief, good_test))
        suite = controls.make_npu_suite(self.root / "npu-suite")
        record, result = self.invoke(backend="npu", suite=suite)
        self.assertEqual(result["outcome"], "not_run")
        self.assertEqual(result["exit"], 3)
        self.assertIn("requested NPU backend", record["stdout"])
        self.assertNotIn("KNOWN_ANSWER_CONTROLS_PASS", record["stdout"])
        self.assertEqual(record["terminal_markers"][0]["backend"], "npu")
        self.assertNotEqual(record["terminal_markers"][0]["marker"], "VERIFY_VARIANT_PASS")
        after = tuple(controls.sha256_file(path) for path in (good_operator, good_brief, good_test))
        self.assertEqual(after, before)
        self.assertEqual(
            controls.load_brief_declaration(suite[0])["mapping"],
            controls.load_brief_declaration(good_brief)["mapping"],
        )

    def test_measure_and_npu_mismatch_never_create_pass_or_backend_fallback(self):
        _, measured = self.invoke(flags=("--measure",))
        self.assertEqual(measured["outcome"], "invalid_verify")
        record, npu = self.invoke(backend="npu")
        self.assertEqual(npu["outcome"], "invalid_verify")
        self.assertNotIn("VERIFY_VARIANT_PASS", [
            marker["marker"] for marker in record["terminal_markers"]
        ])

    def test_mutants_never_rewrite_the_good_candidate(self):
        good = self.fixture_dir / "operator.py"
        before = controls.sha256_file(good)
        for index, mutant in enumerate((
            "wrong_output", "missing_second_write", "guard_overwrite", "unknown_missing",
            "unknown_late", "unknown_wrong_exception", "false_pass", "candidate_exception",
            "host_only", "missing_return",
        )):
            target = self.root / "sibling-temp" / f"{index}.py"
            controls.make_operator_mutant(good, target, mutant)
            self.assertNotEqual(target, good)
        self.assertEqual(controls.sha256_file(good), before)


class ControlCliTests(unittest.TestCase):
    script = Path(__file__).with_name("run_controls.py").resolve()

    def test_unit_cli_runs_expected_classes_and_never_publishes_bad_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp) / "unit"
            environment = dict(os.environ, PYASC_UNIT_TIMEOUT_SECONDS="1")
            record = controls.run_process(
                [sys.executable, str(self.script), "unit", "--evidence-dir", str(evidence)],
                timeout_seconds=30,
                env=environment,
            )
            self.assertEqual(record["exit"], 0, record["stdout"] + record["stderr"])
            self.assertIn("UNIT_CONTROLS_PASS", record["stdout"])
            manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["all_passed"])
            self.assertFalse(manifest["publication_created"])
            self.assertFalse((evidence / "unit-output" / "operator.py").exists())
            names = {case["name"] for case in manifest["cases"]}
            self.assertTrue({
                "good_tail", "good_empty", "good_ac_coverage", "wrong_output",
                "missing_second_write", "guard_overwrite", "unknown_missing", "unknown_late",
                "candidate_false_pass", "candidate_exception", "test_exception", "timeout",
                "sigkill", "sigsegv", "compile_permitted", "compile_denied", "compile_all_zero",
                "compile_mixed", "fallback_after_failure", "missing_ac", "wrong_variant_ac",
                "expected_na", "local_repair_adopt", "brief_change_new_suite",
                "test_change_new_suite", "stale_runtime", "host_only_launch_control",
                "npu_no_fallback", "npu_requested_no_fallback",
            }.issubset(names))
            for case in manifest["cases"]:
                self.assertTrue(case["passed"], case)
                for process in case.get("processes", []):
                    for key in ("argv", "exit", "stdout", "stderr", "terminal_markers", "ac_records"):
                        self.assertIn(key, process)
                    for child in process.get("child_processes", []):
                        for key in ("argv", "exit", "stdout", "stderr", "terminal_markers", "ac_records"):
                            self.assertIn(key, child)

    def test_unit_and_simulator_require_caller_selected_timeouts(self):
        with tempfile.TemporaryDirectory() as temp:
            environment = dict(os.environ)
            environment.pop("PYASC_UNIT_TIMEOUT_SECONDS", None)
            unit = controls.run_process(
                [sys.executable, str(self.script), "unit", "--evidence-dir", temp],
                timeout_seconds=2,
                env=environment,
            )
            self.assertEqual(unit["exit"], 2)
            self.assertIn("PYASC_UNIT_TIMEOUT_SECONDS", unit["stderr"])

            simulator = controls.run_process(
                [sys.executable, str(self.script), "simulator", "--python", sys.executable,
                 "--evidence-dir", str(Path(temp) / "simulator")],
                timeout_seconds=2,
            )
            self.assertEqual(simulator["exit"], 2)
            self.assertIn("--timeout-seconds", simulator["stderr"])
            self.assertFalse((Path(temp) / "simulator" / "manifest.json").exists())

    def test_publication_cli_records_pre_post_faults_and_valid_tested_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp) / "publication"
            record = controls.run_process(
                [sys.executable, str(self.script), "publication", "--evidence-dir", str(evidence)],
                timeout_seconds=10,
            )
            self.assertEqual(record["exit"], 0, record["stdout"] + record["stderr"])
            self.assertIn("PUBLICATION_CONTROLS_PASS", record["stdout"])
            manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["all_passed"])
            scenarios = {case["name"]: case for case in manifest["cases"]}
            self.assertEqual(scenarios["pre_replace_fault"]["actual"], "pre-replace")
            self.assertEqual(scenarios["post_replace_fault"]["actual"], "post-replace")
            self.assertEqual(scenarios["child_write"]["actual"], "pre-replace")
            self.assertEqual(scenarios["audit_failure"]["actual"], "pre-replace")
            self.assertEqual(scenarios["valid"]["actual"], "published")
            destination = Path(scenarios["valid"]["destination"])
            self.assertEqual(
                controls.sha256_file(destination),
                controls.sha256_file(Path(__file__).with_name("operator.py")),
            )
            for name in ("pre_replace_fault", "child_write", "audit_failure"):
                self.assertEqual(
                    Path(scenarios[name]["destination"]).read_bytes(), b"old destination\n"
                )
            self.assertIn("unconfirmed publication", scenarios["post_replace_fault"]["message"])


if __name__ == "__main__":
    unittest.main()
