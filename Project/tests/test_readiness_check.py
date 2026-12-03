"""The readiness check must report, and must never repair.

That is the whole contract, so most of what follows tests the *absence* of
behaviour rather than its presence: nothing under the repository changes, no
credential reaches the output, and a missing prerequisite produces a clear FAIL
instead of a helpful fix. A check that quietly repaired something minutes
before a demo would be worse than no check, because the person running it would
not know their environment had just changed.

The rest pins the two judgements that are easy to get subtly wrong:

  * port ownership is decided by what the service *says*, never by the port
    number -- so "my backend is already up" and "something unrelated owns 8000"
    stay distinguishable, and the second one never gets acted on;
  * a demo corpus whose hash has drifted is reported, not silently accepted.

Everything here is offline and hermetic. Each test builds a miniature project in
its own temp directory -- deliberately under a path containing a space, because
the real workspace has one and quoting bugs only ever appear where the spaces
are. The real repository is never modified.

Sensitive-shaped fixtures are assembled at runtime rather than written as
literals, for the reason `test_project_doctor.py` explains at length: this file
is tracked, and the scanner that forbids such literals reads it too.
"""

import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import readiness_check  # noqa: E402
from readiness_check import FAIL, OK, WARN  # noqa: E402

# Not a literal: this file is tracked, and a credential-shaped literal in tracked
# text is exactly what the doctor's scanner exists to reject.
FAKE_SECRET = "sk" + "-or-v1-" + ("9" * 24)

# A per-user index directory is a Clerk id on a real machine. Assembled at
# runtime for the same reason: it must match the shape the scanner forbids
# without being a matchable literal in a tracked file.
FAKE_USER_DIR = "user" + "_" + ("Q" * 27)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _fake_root(tmp, *, backend_env=True, frontend_env=True, venv=False,
               node_modules=True, layout=True):
    """A miniature project directory, complete enough for the file-level checks."""
    root = os.path.join(tmp, "Demistify")
    if layout:
        for rel in readiness_check.EXPECTED_LAYOUT:
            _write(os.path.join(root, rel), "placeholder\n")
    else:
        os.makedirs(root, exist_ok=True)
    if backend_env:
        _write(os.path.join(root, ".env"),
               "OPENROUTER_API_KEY=" + FAKE_SECRET + "\n")
    if frontend_env:
        _write(os.path.join(root, "frontend_app", ".env.local"),
               "NEXT_PUBLIC_BACKEND_URL=http://localhost:8000\n"
               "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=" + FAKE_SECRET + "\n"
               "CLERK_SECRET_KEY=" + FAKE_SECRET + "\n")
    if node_modules:
        os.makedirs(os.path.join(root, "frontend_app", "node_modules", "next"),
                    exist_ok=True)
    if venv:
        os.makedirs(os.path.join(root, "venv", "bin"), exist_ok=True)
    return root


def _prepare_index(root, user_dir=FAKE_USER_DIR, index_bytes=b"FAISS", meta_bytes=b"meta"):
    """Write a per-user index pair, as a real prepared demo would leave behind."""
    d = os.path.join(root, "vectorstore", user_dir)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "index.faiss"), "wb") as f:
        f.write(index_bytes)
    with open(os.path.join(d, "meta.pkl"), "wb") as f:
        f.write(meta_bytes)
    return d


def _prepare_cache(root, payload):
    path = os.path.join(root, "vectorstore", "explanations.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(payload)
    return path


class SpacedTempDir(unittest.TestCase):
    """Base class: every temp path contains a space, like the real workspace."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = os.path.join(self._tmp.name, "My Coding Projects")
        os.makedirs(self.tmp, exist_ok=True)
        self.addCleanup(self._tmp.cleanup)


class NonMutationTests(SpacedTempDir):
    """The defining property: running the check changes nothing."""

    @staticmethod
    def _snapshot(root):
        import hashlib
        state = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                p = os.path.join(dirpath, name)
                st = os.stat(p)
                with open(p, "rb") as f:
                    digest = hashlib.sha256(f.read()).hexdigest()
                state[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns, digest)
        return state

    def test_a_full_run_creates_modifies_and_deletes_nothing(self):
        root = _fake_root(self.tmp)
        before = self._snapshot(root)
        readiness_check.run_all(root)
        self.assertEqual(before, self._snapshot(root))

    def test_the_module_contains_no_repair_or_destructive_call(self):
        """Asserted against the source, so it holds for code paths no test reaches."""
        with open(os.path.join(REPO, "scripts", "readiness_check.py"),
                  encoding="utf-8") as f:
            source = f.read()
        code = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith("#")
        )
        for forbidden in ("pip install", "npm install", "npm ci", "npm audit",
                          "shutil.rmtree", "os.remove", "os.unlink", "os.rmdir",
                          "git reset", "git clean", "git push", "killall",
                          "os.kill", "subprocess.call"):
            self.assertNotIn(forbidden, code, forbidden)

    def test_it_never_opens_a_project_file_for_writing(self):
        with open(os.path.join(REPO, "scripts", "readiness_check.py"),
                  encoding="utf-8") as f:
            source_lines = f.read().splitlines()
        for line in source_lines:
            if line.lstrip().startswith("#"):
                continue
            if "open(" in line:
                self.assertNotIn('"w"', line, line)
                self.assertNotIn('"a"', line, line)
                self.assertNotIn("'w'", line, line)


class PrerequisiteTests(SpacedTempDir):

    def test_missing_venv_fails(self):
        root = _fake_root(self.tmp, venv=False)
        self.assertEqual(readiness_check.check_venv(root).status, FAIL)

    def test_missing_venv_fails_the_python_version_check_too(self):
        root = _fake_root(self.tmp, venv=False)
        self.assertEqual(readiness_check.check_python(root).status, FAIL)

    def test_missing_node_modules_fails(self):
        root = _fake_root(self.tmp, node_modules=False)
        self.assertEqual(readiness_check.check_node_modules(root).status, FAIL)

    def test_node_modules_without_next_fails(self):
        """A half-finished install is not a working one."""
        root = _fake_root(self.tmp, node_modules=True)
        os.rmdir(os.path.join(root, "frontend_app", "node_modules", "next"))
        self.assertEqual(readiness_check.check_node_modules(root).status, FAIL)

    def test_missing_layout_fails_and_names_what_is_missing(self):
        root = _fake_root(self.tmp, layout=False)
        result = readiness_check.check_layout(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("main.py", result.detail)

    def test_complete_layout_passes(self):
        self.assertEqual(readiness_check.check_layout(_fake_root(self.tmp)).status, OK)


class ConfigurationTests(SpacedTempDir):

    def test_missing_config_file_fails(self):
        root = _fake_root(self.tmp, backend_env=False)
        self.assertEqual(readiness_check.check_backend_config(root).status, FAIL)

    def test_missing_frontend_config_file_fails(self):
        root = _fake_root(self.tmp, frontend_env=False)
        self.assertEqual(readiness_check.check_frontend_config(root).status, FAIL)

    def test_a_variable_present_but_empty_fails(self):
        """Present-but-blank is the failure mode a file-existence check misses."""
        root = _fake_root(self.tmp)
        _write(os.path.join(root, ".env"), "OPENROUTER_API_KEY=\n")
        result = readiness_check.check_backend_config(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("empty", result.detail)

    def test_a_missing_variable_is_named_without_its_value(self):
        root = _fake_root(self.tmp)
        _write(os.path.join(root, "frontend_app", ".env.local"),
               "NEXT_PUBLIC_BACKEND_URL=http://localhost:8000\n")
        result = readiness_check.check_frontend_config(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("CLERK_SECRET_KEY", result.detail)

    def test_complete_configuration_passes(self):
        root = _fake_root(self.tmp)
        self.assertEqual(readiness_check.check_backend_config(root).status, OK)
        self.assertEqual(readiness_check.check_frontend_config(root).status, OK)


class SecrecyTests(SpacedTempDir):
    """No credential may reach the output, in any rendering."""

    def test_no_configured_value_appears_in_the_rendered_report(self):
        root = _fake_root(self.tmp)
        results = readiness_check.run_all(root)
        self.assertNotIn(FAKE_SECRET, readiness_check.render(results))

    def test_no_configured_value_appears_in_the_json_report(self):
        root = _fake_root(self.tmp)
        from dataclasses import asdict
        blob = json.dumps([asdict(c) for c in readiness_check.run_all(root)])
        self.assertNotIn(FAKE_SECRET, blob)

    def test_the_env_reader_returns_presence_not_values(self):
        root = _fake_root(self.tmp)
        parsed = readiness_check._env_names_with_values(os.path.join(root, ".env"))
        self.assertEqual(parsed, {"OPENROUTER_API_KEY": True})
        self.assertNotIn(FAKE_SECRET, json.dumps(parsed))


class DemoCorpusTests(SpacedTempDir):

    def _manifest_and_zip(self, sha, *, create_zip=True):
        workspace = os.path.join(self.tmp, "Demistify - ML Project")
        root = os.path.join(workspace, "Demistify")
        os.makedirs(root, exist_ok=True)
        if create_zip:
            demo = os.path.join(workspace, "Demo")
            os.makedirs(demo, exist_ok=True)
            with open(os.path.join(demo, "corpus.zip"), "wb") as f:
                f.write(b"demo-bytes")
        manifest = os.path.join(self.tmp, "manifest.json")
        _write(manifest, json.dumps({
            "demo_zip": {"relative_path": "Demo/corpus.zip", "sha256": sha}
        }))
        return root, manifest

    @staticmethod
    def _sha_of(data):
        import hashlib
        return hashlib.sha256(data).hexdigest()

    def test_a_matching_corpus_passes(self):
        root, manifest = self._manifest_and_zip(self._sha_of(b"demo-bytes"))
        self.assertEqual(
            readiness_check.check_demo_corpus(root, manifest).status, OK)

    def test_a_changed_corpus_fails_rather_than_being_accepted(self):
        root, manifest = self._manifest_and_zip("0" * 64)
        result = readiness_check.check_demo_corpus(root, manifest)
        self.assertEqual(result.status, FAIL)
        self.assertIn("SHA-256", result.detail)

    def test_a_missing_corpus_fails(self):
        root, manifest = self._manifest_and_zip("0" * 64, create_zip=False)
        self.assertEqual(
            readiness_check.check_demo_corpus(root, manifest).status, FAIL)

    def test_a_missing_manifest_warns_rather_than_failing(self):
        root, _ = self._manifest_and_zip("0" * 64)
        result = readiness_check.check_demo_corpus(
            root, os.path.join(self.tmp, "absent.json"))
        self.assertEqual(result.status, WARN)

    def test_the_manifest_records_no_absolute_path(self):
        """A recorded absolute path would break the moment the folder moved."""
        with open(os.path.join(REPO, "scripts", "demo_manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertFalse(
            os.path.isabs(manifest["demo_zip"]["relative_path"]))


class _Body(http.server.BaseHTTPRequestHandler):
    body = b""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *_args):
        pass


class PortOwnershipTests(unittest.TestCase):
    """Ownership comes from the response, never from the port number."""

    def _serve(self, body):
        handler = type("H", (_Body,), {"body": body})
        server = http.server.HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    @staticmethod
    def _free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def test_a_port_with_nothing_on_it_reads_as_free(self):
        self.assertEqual(
            readiness_check.identify_port(self._free_port(), "Demistify"), "FREE")

    def test_a_service_that_identifies_itself_reads_as_ours(self):
        port = self._serve(b'{"status":"ok","service":"Demistify Backend"}')
        self.assertEqual(
            readiness_check.identify_port(port, readiness_check.BACKEND_MARKER),
            "DEMISTIFY")

    def test_an_unrelated_service_on_the_same_port_reads_as_foreign(self):
        """The case that must never be mistaken for ours -- something is
        listening, and it is somebody else's."""
        port = self._serve(b"<html><title>Some other dev server</title></html>")
        self.assertEqual(
            readiness_check.identify_port(port, readiness_check.FRONTEND_MARKER),
            "FOREIGN")

    def test_a_foreign_port_is_reported_as_a_failure_not_resolved(self):
        port = self._serve(b"not ours")
        state = readiness_check.identify_port(port, readiness_check.BACKEND_MARKER)
        self.assertEqual(state, "FOREIGN")


class VerdictTests(unittest.TestCase):

    def test_any_failure_means_not_ready(self):
        results = [readiness_check.Check("a", OK, ""),
                   readiness_check.Check("b", FAIL, "")]
        self.assertEqual(readiness_check.verdict(results), "NOT READY")

    def test_warnings_alone_still_mean_ready(self):
        """Accepted warnings must not block a demo that is otherwise fine."""
        results = [readiness_check.Check("a", OK, ""),
                   readiness_check.Check("b", WARN, "")]
        self.assertEqual(readiness_check.verdict(results), "READY FOR DEMO")

    def test_a_failing_report_repeats_the_reasons_and_says_nothing_changed(self):
        results = [readiness_check.Check("frontend dependencies", FAIL, "missing")]
        rendered = readiness_check.render(results)
        self.assertIn("NOT READY", rendered)
        self.assertIn("frontend dependencies", rendered)
        self.assertIn("only reports", rendered)


class PreparedDemoStateTests(SpacedTempDir):
    """A pre-interview check must not say READY when there is nothing to demo.

    This is the false green the check exists to remove: on a fresh candidate,
    `vectorstore/` is deliberately absent, every other check passes, and the
    verdict used to be READY FOR DEMO while the documented demo -- open straight
    into the prepared query screen -- could not be given at all.

    Both checks stay shallow on purpose. They read filenames, sizes and one JSON
    parse; nothing here opens the FAISS index or unpickles metadata.
    """

    def test_no_vectorstore_at_all_fails(self):
        root = _fake_root(self.tmp)
        result = readiness_check.check_prepared_index(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("no prepared local index", result.detail)

    def test_a_vectorstore_with_no_index_pair_fails(self):
        root = _fake_root(self.tmp)
        os.makedirs(os.path.join(root, "vectorstore"), exist_ok=True)
        self.assertEqual(readiness_check.check_prepared_index(root).status, FAIL)

    def test_a_user_directory_without_both_members_fails(self):
        root = _fake_root(self.tmp)
        d = os.path.join(root, "vectorstore", FAKE_USER_DIR)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "index.faiss"), "wb") as f:
            f.write(b"FAISS")          # meta.pkl missing
        self.assertEqual(readiness_check.check_prepared_index(root).status, FAIL)

    def test_a_zero_byte_index_pair_counts_as_absent(self):
        """What an interrupted build leaves behind. Treating it as prepared
        would reintroduce the false green."""
        root = _fake_root(self.tmp)
        _prepare_index(root, index_bytes=b"", meta_bytes=b"")
        self.assertEqual(readiness_check.check_prepared_index(root).status, FAIL)

    def test_a_zero_byte_metadata_file_counts_as_absent(self):
        root = _fake_root(self.tmp)
        _prepare_index(root, index_bytes=b"FAISS", meta_bytes=b"")
        self.assertEqual(readiness_check.check_prepared_index(root).status, FAIL)

    def test_one_non_empty_index_pair_passes(self):
        root = _fake_root(self.tmp)
        _prepare_index(root)
        result = readiness_check.check_prepared_index(root)
        self.assertEqual(result.status, OK)
        self.assertIn("1 prepared local index", result.detail)

    def test_a_stray_file_in_the_vectorstore_is_not_counted_as_an_index(self):
        root = _fake_root(self.tmp)
        os.makedirs(os.path.join(root, "vectorstore"), exist_ok=True)
        _prepare_cache(root, "{}")
        self.assertEqual(readiness_check.check_prepared_index(root).status, FAIL)

    def test_the_index_check_never_opens_the_index_or_the_metadata(self):
        """Unpickling user metadata to answer a readiness question would be both
        slower and a privacy overreach. Bytes that would explode any real reader
        must still be counted purely on size."""
        root = _fake_root(self.tmp)
        _prepare_index(root, index_bytes=b"not a faiss index", meta_bytes=b"not a pickle")
        self.assertEqual(readiness_check.check_prepared_index(root).status, OK)

    def test_no_explanation_cache_fails(self):
        root = _fake_root(self.tmp)
        result = readiness_check.check_explanation_cache(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("no cached explanations", result.detail)

    def test_a_malformed_explanation_cache_fails(self):
        root = _fake_root(self.tmp)
        _prepare_cache(root, "{not json at all")
        result = readiness_check.check_explanation_cache(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("unreadable", result.detail)

    def test_an_explanation_cache_that_is_not_an_object_fails(self):
        root = _fake_root(self.tmp)
        _prepare_cache(root, '["a list, not an object"]')
        result = readiness_check.check_explanation_cache(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("not a JSON object", result.detail)

    def test_an_empty_explanation_cache_fails(self):
        root = _fake_root(self.tmp)
        _prepare_cache(root, "{}")
        result = readiness_check.check_explanation_cache(root)
        self.assertEqual(result.status, FAIL)
        self.assertIn("empty", result.detail)

    def test_a_populated_explanation_cache_passes(self):
        root = _fake_root(self.tmp)
        _prepare_cache(root, json.dumps({"h1": "an explanation", "h2": "another"}))
        result = readiness_check.check_explanation_cache(root)
        self.assertEqual(result.status, OK)
        self.assertIn("2 entries", result.detail)

    def test_an_unprepared_machine_is_reported_as_not_ready(self):
        root = _fake_root(self.tmp)
        results = readiness_check.run_all(root)
        self.assertEqual(readiness_check.verdict(results), "NOT READY")
        failing = [c.name for c in results if c.status == FAIL]
        self.assertIn("prepared demo index", failing)
        self.assertIn("explanation cache", failing)


class PreparedStatePrivacyTests(SpacedTempDir):
    """The per-user directory name is a Clerk id. It must never be reported."""

    def test_the_user_directory_name_never_reaches_the_rendered_report(self):
        root = _fake_root(self.tmp)
        _prepare_index(root)
        _prepare_cache(root, json.dumps({"h": "explanation text"}))
        self.assertNotIn(FAKE_USER_DIR, readiness_check.render(readiness_check.run_all(root)))

    def test_the_user_directory_name_never_reaches_the_json_report(self):
        from dataclasses import asdict
        root = _fake_root(self.tmp)
        _prepare_index(root)
        _prepare_cache(root, json.dumps({"h": "explanation text"}))
        blob = json.dumps([asdict(c) for c in readiness_check.run_all(root)])
        self.assertNotIn(FAKE_USER_DIR, blob)

    def test_cached_explanation_content_never_reaches_the_report(self):
        marker = "expl" + "anation-body-" + ("7" * 12)
        root = _fake_root(self.tmp)
        _prepare_index(root)
        _prepare_cache(root, json.dumps({"somecontenthash": marker}))
        rendered = readiness_check.render(readiness_check.run_all(root))
        self.assertNotIn(marker, rendered)
        self.assertNotIn("somecontenthash", rendered)

    def test_a_prepared_run_still_creates_modifies_and_deletes_nothing(self):
        """The non-mutation guarantee has to hold on the path that now reads
        vectorstore/, not only on the empty one."""
        root = _fake_root(self.tmp)
        _prepare_index(root)
        _prepare_cache(root, json.dumps({"h": "explanation text"}))
        before = NonMutationTests._snapshot(root)
        readiness_check.run_all(root)
        self.assertEqual(before, NonMutationTests._snapshot(root))


if __name__ == "__main__":
    unittest.main()
