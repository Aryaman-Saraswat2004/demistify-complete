"""The doctor must be able to fail.

A health script that always prints green is worse than no health script: it converts
"nobody checked" into "somebody checked and it was fine". So most of what follows is
negative testing -- scaffold a deliberately broken repository and assert the specific
check notices, and that the failure reaches the exit code.

The rest pins the properties the doctor's usefulness rests on:

  * quick mode stays quick -- it must not *newly* import the heavy ML stack, and must
    not open a socket. The moment `python scripts/project_doctor.py` costs thirty
    seconds, people stop running it;
  * a check that could not run reports SKIP, never PASS, and a run containing SKIPs is
    reported as incomplete rather than clean;
  * nothing the doctor prints can carry a secret;
  * the personal-data scan covers everything tracked, including source and tests.

Everything here is offline. Each test that needs a repository builds a miniature one in
its own temp directory, `git init`s it so the tracked-file scan has something to read,
and points the doctor's REPO_ROOT at it. The real repository is never modified and the
real `vectorstore/` is never touched.

A note on fixtures: every sensitive-shaped value below is BUILT AT RUNTIME from parts.
That is deliberate. The doctor now scans all tracked text, and this file is tracked --
committing a literal Clerk id or a real home path here to prove the scanner catches
them would mean committing exactly what the scanner exists to reject. Concatenation
keeps the runtime string realistic while leaving no matchable literal in the source.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import project_doctor  # noqa: E402
from project_doctor import FAIL, PASS, SKIP, WARN  # noqa: E402


# --- synthetic sensitive-shaped fixtures, assembled at runtime -----------------------
#
# None of these appears as a literal in this file. See the module docstring.

# Note the comments below deliberately do NOT spell out the assembled values: writing
# them out would put the very literal back into a tracked file.
_SYNTHETIC_PERSON = "e" + "xample" + "human"   # obviously not a real account name
_U = "/Users" + "/"                            # macOS home prefix
_H = "/home" + "/"                             # Linux home prefix
_W = "C:" + "\\" + "Users" + "\\"              # Windows home prefix

SYNTHETIC_MAC_HOME = _U + _SYNTHETIC_PERSON
SYNTHETIC_LINUX_HOME = _H + _SYNTHETIC_PERSON
SYNTHETIC_WINDOWS_HOME = _W + _SYNTHETIC_PERSON

# Clerk ids are "user_" followed by a long alphanumeric run. 27 identical characters is
# unmistakably synthetic and still matches the shape the scanner looks for.
SYNTHETIC_CLERK_ID = "user" + "_" + ("Z" * 27)

# Placeholder homes the scanner is supposed to ALLOW, so documentation can show the
# shape of the thing it forbids.
PLACEHOLDER_MAC_HOME = _U + "you"
PLACEHOLDER_LINUX_HOME = _H + "username"


# --- a minimal repository that passes every quick check ------------------------------

GOOD_REQUIREMENTS = "# comment\nfastapi==0.141.1\nnumpy==2.2.6\n"
GOOD_MODELS = "MAX_SEQUENCE_LENGTH = 512\nEMBEDDING_DIM = 384\n"
GOOD_BUDGET = "MODEL_CONTEXT_TOKENS = 512\n"
GOOD_RETRIEVER = 'EXAMPLE_QUERIES = [\n    "How is the FAISS index built and searched?",\n]\n'
GOOD_QUERY_UI = (
    "const exampleQueries = [\n"
    '    "How is the FAISS index built and searched?",\n'
    "  ];\n"
)
GOOD_GITIGNORE = "venv/\nnode_modules/\n.env\n.env.local\n*.pkl\nvectorstore/\n"
GOOD_ENV_EXAMPLE = (
    "SUPABASE_URL=\nSUPABASE_SERVICE_ROLE_KEY=\nOPENROUTER_API_KEY=\nALLOWED_ORIGINS=\n"
)
GOOD_NEXT_CONFIG = (
    "import type { NextConfig } from \"next\";\n"
    "const nextConfig: NextConfig = { agentRules: false };\n"
    "export default nextConfig;\n"
)

GOOD_FRONTEND_ENV_EXAMPLE = (
    "NEXT_PUBLIC_BACKEND_URL=http://localhost:8000\n"
    "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=\n"
    "CLERK_SECRET_KEY=\n"
)
GOOD_ADR = (
    "# ADR-001 — something\n\n**Status:** Accepted.\n\n## Decision\nA decision.\n\n"
    "## Revisit when\n- the constraint changes.\n"
)
GOOD_ADR_INDEX = (
    "# Decision records\n\n| ADR | Decision |\n|---|---|\n"
    "| [ADR-001](ADR-001-thing.md) | something |\n"
)


def build_repo(root: str, **overrides) -> bool:
    """Write a miniature repository that passes every quick check, and git-init it.

    Returns whether the git init succeeded — the tracked-content scan needs
    `git ls-files` to work, and a test that depends on it skips if git is absent.

    `overrides` replaces the content of a relative path; a value of None deletes it.
    """
    files = {
        "AGENTS.md": "# AGENTS\n\nSee [current state](docs/project/CURRENT_STATE.md).\n",
        "CLAUDE.md": "# CLAUDE\n\nSee [AGENTS.md](AGENTS.md).\n",
        "README.md": "# README\n",
        "PLAN.md": "# PLAN\n",
        "INTERVIEW_PREP.md": "# PREP\n",
        "docs/project/CURRENT_STATE.md": "# Current state\n",
        "docs/project/ARCHITECTURE.md": "# Architecture\n",
        "docs/project/KNOWN_ISSUES.md": "# Known issues\n",
        "docs/project/decisions/README.md": GOOD_ADR_INDEX,
        "docs/project/decisions/ADR-001-thing.md": GOOD_ADR,
        "main.py": "app = None\n",
        "core/models.py": GOOD_MODELS,
        "core/token_budget.py": GOOD_BUDGET,
        "core/retriever.py": GOOD_RETRIEVER,
        "frontend_app/src/components/QueryInterface.tsx": GOOD_QUERY_UI,
        "frontend_app/.env.local.example": GOOD_FRONTEND_ENV_EXAMPLE,
        "frontend_app/next.config.ts": GOOD_NEXT_CONFIG,
        "routers/__init__.py": "",
        "tests/test_example.py": (
            "import unittest\n\n\nclass T(unittest.TestCase):\n"
            "    def test_a(self):\n        pass\n"
        ),
        "requirements.txt": GOOD_REQUIREMENTS,
        ".gitignore": GOOD_GITIGNORE,
        ".env.example": GOOD_ENV_EXAMPLE,
        "rebuild-index.command": '#!/bin/bash\nif [ "$V" -ge 311 ]; then :; fi\n',
    }
    files.update(overrides)

    for rel, content in files.items():
        if content is None:
            continue
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)

    return _git_init(root)


def _git_init(root: str) -> bool:
    """Make `root` a git repository with everything staged, so `git ls-files` works.

    Fully local: no remote, no hooks, no user config required for `add`.
    """
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    try:
        for args in (["init", "-q"], ["add", "-A"]):
            done = subprocess.run(["git", *args], cwd=root, env=env,
                                  capture_output=True, timeout=60)
            if done.returncode != 0:
                return False
    except (OSError, subprocess.SubprocessError):
        return False
    return True


class DoctorTestCase(unittest.TestCase):
    """Base class: a scaffolded git repo, with REPO_ROOT redirected at it."""

    overrides: dict = {}

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="demistify-doctor-test-")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.git_ok = build_repo(self.root, **self.overrides)
        patcher = mock.patch.object(project_doctor, "REPO_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def restage(self):
        """Re-stage after a test mutates the scaffold, so `git ls-files` sees it."""
        if not self.git_ok:
            self.skipTest("git unavailable; the tracked-content scan cannot run")
        self._stage()

    def _stage(self):
        env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        subprocess.run(["git", "add", "-A"], cwd=self.root, env=env,
                       capture_output=True, timeout=60)

    def remove(self, rel):
        """Delete a scaffold file the way a real commit would: gone from disk AND index.

        Deleting on disk alone leaves the path staged, so the syntax check would find
        a tracked-but-unreadable file and FAIL for a reason the test is not about.
        """
        os.remove(os.path.join(self.root, rel))
        if self.git_ok:
            self._stage()

    def statuses(self, report):
        return {check.name: check.status for check in report.checks}

    def detail(self, report, name):
        for check in report.checks:
            if check.name == name:
                return check.detail
        raise AssertionError(f"no check named {name!r}")


class HealthyScaffoldTests(DoctorTestCase):
    def test_a_correct_repository_produces_no_failures(self):
        """The baseline. Every negative test below depends on this being clean."""
        report = project_doctor.run(full=False)
        failures = [c for c in report.checks if c.status == FAIL]
        self.assertEqual(failures, [], f"unexpected failures: {failures}")
        self.assertTrue(report.ok)

    def test_a_correct_repository_is_also_complete(self):
        """No check should silently sit out on a well-formed repository."""
        if not self.git_ok:
            self.skipTest("git unavailable")
        report = project_doctor.run(full=False)
        self.assertTrue(report.complete, f"unexpected skips: {report.skipped_names()}")

    def test_no_check_raised_into_the_doctor_group(self):
        report = project_doctor.run(full=False)
        internal = [c for c in report.checks if c.group == "doctor"]
        self.assertEqual(internal, [], "a check raised instead of reporting")


class RequiredKnowledgeFileTests(DoctorTestCase):
    def test_a_deleted_required_file_is_a_failure(self):
        self.remove("docs/project/CURRENT_STATE.md")
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["required project knowledge files exist"], FAIL
        )
        self.assertIn("CURRENT_STATE.md",
                      self.detail(report, "required project knowledge files exist"))
        self.assertFalse(report.ok)

    def test_a_broken_internal_link_is_a_failure(self):
        with open(os.path.join(self.root, "AGENTS.md"), "w", encoding="utf-8") as handle:
            handle.write("See [nothing](docs/project/DOES_NOT_EXIST.md).\n")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["internal doc links resolve"], FAIL)

    def test_a_missing_env_template_is_a_failure(self):
        self.remove("frontend_app/.env.local.example")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["environment templates exist"], FAIL)
        self.assertIn(".env.local.example",
                      self.detail(report, "environment templates exist"))


class AdrIndexTests(DoctorTestCase):
    def test_an_indexed_but_absent_adr_is_a_failure(self):
        self.remove("docs/project/decisions/ADR-001-thing.md")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["ADR index resolves"], FAIL)

    def test_an_unindexed_adr_is_a_warning_not_a_failure(self):
        path = os.path.join(self.root, "docs/project/decisions/ADR-002-other.md")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(GOOD_ADR)
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["ADR index resolves"], WARN)
        self.assertTrue(report.ok, "an unindexed ADR should not fail the run")

    def test_an_adr_without_a_revisit_trigger_is_flagged(self):
        """A decision record with no revisit condition reads as a prohibition."""
        path = os.path.join(self.root, "docs/project/decisions/ADR-001-thing.md")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("# ADR-001\n\n## Decision\nForever.\n")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["ADRs carry a revisit trigger"], WARN)


class TrackedContentPrivacyTests(DoctorTestCase):
    """The scan must cover every tracked text file, not just the prose documents.

    The earlier prose-only scan is exactly why this repository's own test source was
    able to carry the literals the scan exists to reject: the tool passed while the
    thing it checked for sat in the tree.
    """

    PATH_CHECK = "no personal home paths in tracked content"
    ID_CHECK = "no hardcoded Clerk ids in tracked content"

    def test_a_personal_path_in_a_prose_document_is_a_failure(self):
        with open(os.path.join(self.root, "README.md"), "a", encoding="utf-8") as handle:
            handle.write(f"\nBackup at {SYNTHETIC_MAC_HOME}/Downloads/thing.bundle\n")
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)[self.PATH_CHECK], FAIL)

    def test_a_personal_path_in_a_TRACKED_SOURCE_file_is_a_failure(self):
        """The regression this whole change exists for."""
        path = os.path.join(self.root, "core", "some_module.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f'CACHE = "{SYNTHETIC_LINUX_HOME}/.cache/demistify"\n')
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)[self.PATH_CHECK], FAIL)
        self.assertIn("core/some_module.py", self.detail(report, self.PATH_CHECK))

    def test_a_clerk_id_in_a_TRACKED_TEST_file_is_a_failure(self):
        """The exact shape of the finding an independent reviewer raised."""
        path = os.path.join(self.root, "tests", "test_fixture_leak.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f'FIXTURE = "{SYNTHETIC_CLERK_ID}"\n')
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)[self.ID_CHECK], FAIL)
        self.assertIn("tests/test_fixture_leak.py", self.detail(report, self.ID_CHECK))

    def test_a_windows_home_path_is_caught(self):
        with open(os.path.join(self.root, "PLAN.md"), "a", encoding="utf-8") as handle:
            handle.write(f"\nsee {SYNTHETIC_WINDOWS_HOME}\\projects\n")
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)[self.PATH_CHECK], FAIL)

    def test_placeholder_homes_are_allowed(self):
        """Docs must be able to show the shape of the thing they forbid."""
        with open(os.path.join(self.root, "README.md"), "a", encoding="utf-8") as handle:
            handle.write(f"\nPut it in {PLACEHOLDER_MAC_HOME}/Downloads or "
                         f"{PLACEHOLDER_LINUX_HOME}/downloads\n")
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)[self.PATH_CHECK], PASS)

    def test_a_placeholder_token_is_not_mistaken_for_a_clerk_id(self):
        with open(os.path.join(self.root, "PLAN.md"), "a", encoding="utf-8") as handle:
            handle.write("\nRun ./rebuild-index.command <clerk_user_id>\n")
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)[self.ID_CHECK], PASS)

    def test_an_untracked_file_is_not_scanned(self):
        """Only tracked content is published, and only tracked content is scanned."""
        path = os.path.join(self.root, "scratch_notes.md")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{SYNTHETIC_CLERK_ID} and {SYNTHETIC_MAC_HOME}\n")
        # deliberately NOT restaged
        report = project_doctor.run(full=False)
        if self.statuses(report)[self.ID_CHECK] == SKIP:
            self.skipTest("git unavailable")
        self.assertEqual(self.statuses(report)[self.ID_CHECK], PASS)
        self.assertEqual(self.statuses(report)[self.PATH_CHECK], PASS)

    def test_a_binary_tracked_file_is_skipped_not_fatal(self):
        path = os.path.join(self.root, "frontend_app", "icon.ico")
        with open(path, "wb") as handle:
            handle.write(b"\x00\x01\x02\xff\xfe" * 64)
        self.restage()
        report = project_doctor.run(full=False)
        self.assertIn(self.statuses(report)[self.PATH_CHECK], (PASS, SKIP))
        internal = [c for c in report.checks if c.group == "doctor"]
        self.assertEqual(internal, [], "the scan raised on a binary file")

    def test_the_offending_value_is_never_echoed(self):
        """Reporting a leak must not repeat it. The file name is enough."""
        with open(os.path.join(self.root, "PLAN.md"), "a", encoding="utf-8") as handle:
            handle.write(f"\n{SYNTHETIC_CLERK_ID}\n")
        self.restage()
        report = project_doctor.run(full=False)
        rendered = project_doctor.render_text(report, full=False)
        self.assertIn("PLAN.md", self.detail(report, self.ID_CHECK))
        self.assertNotIn(SYNTHETIC_CLERK_ID, rendered)
        self.assertNotIn(SYNTHETIC_CLERK_ID, project_doctor.render_json(report, False))

    def test_without_git_the_scan_reports_skip_rather_than_pass(self):
        with mock.patch.object(project_doctor, "git_tracked_files", lambda: None):
            report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)[self.PATH_CHECK], SKIP)
        self.assertIn("nothing was verified", self.detail(report, self.PATH_CHECK))
        self.assertFalse(report.complete)


class SecretHygieneTests(DoctorTestCase):
    def test_a_dotenv_in_the_repository_is_never_read(self):
        """The doctor must not open .env, let alone print from it."""
        marker = "SUPER-SECRET-CANARY-VALUE"
        with open(os.path.join(self.root, ".env"), "w", encoding="utf-8") as handle:
            handle.write(f"OPENROUTER_API_KEY={marker}\n")
        report = project_doctor.run(full=False)
        self.assertNotIn(marker, project_doctor.render_text(report, full=False))
        self.assertNotIn(marker, project_doctor.render_json(report, full=False))

    def test_environment_variable_values_are_never_printed(self):
        """Variable *names* are safe to report; values never are."""
        marker = "ENV-CANARY-9f3b"
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": marker}):
            report = project_doctor.run(full=False)
        self.assertNotIn(marker, project_doctor.render_text(report, full=False))
        self.assertNotIn(marker, project_doctor.render_json(report, full=False))

    def test_a_template_carrying_a_credential_is_a_failure(self):
        path = os.path.join(self.root, "frontend_app/.env.local.example")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(GOOD_FRONTEND_ENV_EXAMPLE.replace(
                "CLERK_SECRET_KEY=", "CLERK_SECRET_KEY=" + "sk" + "_test_notreal"))
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["env templates carry no credentials"], FAIL)

    def test_a_localhost_default_is_not_treated_as_a_credential(self):
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["env templates carry no credentials"], PASS)

    def test_a_gitignore_missing_dotenv_is_a_failure(self):
        with open(os.path.join(self.root, ".gitignore"), "w", encoding="utf-8") as handle:
            handle.write("venv/\nnode_modules/\n*.pkl\nvectorstore/\n")
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)[".gitignore covers secrets and generated state"], FAIL
        )


class EnvContractTests(DoctorTestCase):
    def test_a_missing_backend_service_variable_warns_and_names_it(self):
        with open(os.path.join(self.root, ".env.example"), "w", encoding="utf-8") as handle:
            handle.write("SUPABASE_URL=\nSUPABASE_SERVICE_ROLE_KEY=\nALLOWED_ORIGINS=\n")
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["backend service env contract documented"], WARN
        )
        self.assertIn("OPENROUTER_API_KEY",
                      self.detail(report, "backend service env contract documented"))

    def test_a_missing_frontend_service_variable_warns_and_names_it(self):
        path = os.path.join(self.root, "frontend_app/.env.local.example")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("NEXT_PUBLIC_BACKEND_URL=http://localhost:8000\n")
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["frontend service env contract documented"], WARN
        )
        self.assertIn("CLERK_SECRET_KEY",
                      self.detail(report, "frontend service env contract documented"))

    def test_tuning_overrides_are_deliberately_out_of_scope(self):
        """The check is named for the core service contract, and only checks that.

        Adding ONNX_THREADS and friends to the template must not change the verdict --
        they have working defaults and are documented where they are defined.
        """
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["backend service env contract documented"], PASS
        )
        names = [c.name for c in report.checks]
        self.assertNotIn("every os.getenv call is documented", names)


class CodeConsistencyTests(DoctorTestCase):
    def test_an_unpinned_dependency_is_a_failure(self):
        with open(os.path.join(self.root, "requirements.txt"), "w", encoding="utf-8") as handle:
            handle.write("fastapi==0.141.1\nnumpy>=2.0\n")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["dependencies pinned"], FAIL)
        self.assertIn("numpy", self.detail(report, "dependencies pinned"))

    def test_a_broken_python_file_is_a_failure(self):
        with open(os.path.join(self.root, "core/models.py"), "w", encoding="utf-8") as handle:
            handle.write("def broken(:\n")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["python files parse"], FAIL)

    def test_drifting_window_constants_are_a_failure(self):
        """The exact drift ADR-003 says would silently restore truncation."""
        with open(os.path.join(self.root, "core/token_budget.py"), "w", encoding="utf-8") as handle:
            handle.write("MODEL_CONTEXT_TOKENS = 480\n")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["model window constants agree"], FAIL)
        self.assertIn("512", self.detail(report, "model window constants agree"))
        self.assertIn("480", self.detail(report, "model window constants agree"))

    def test_example_query_drift_warns_rather_than_fails(self):
        """Drift degrades to 'no prewarm', never to a wrong answer."""
        path = os.path.join(self.root, "frontend_app/src/components/QueryInterface.tsx")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('const exampleQueries = [\n    "Something else entirely?",\n  ];\n')
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["example queries in sync"], WARN)
        self.assertTrue(report.ok)


class SkipHonestyTests(DoctorTestCase):
    def test_an_unreadable_source_reports_skip_not_pass(self):
        """A check that could not run must never look like one that succeeded."""
        self.remove("core/token_budget.py")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["model window constants agree"], SKIP)

    def test_an_unextractable_ui_list_reports_skip_not_pass(self):
        path = os.path.join(self.root, "frontend_app/src/components/QueryInterface.tsx")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("const exampleQueries = buildQueries();\n")
        report = project_doctor.run(full=False)
        self.assertEqual(self.statuses(report)["example queries in sync"], SKIP)

    def test_skips_do_not_make_the_run_fail(self):
        self.remove("core/token_budget.py")
        report = project_doctor.run(full=False)
        self.assertGreater(report.count(SKIP), 0)
        self.assertTrue(report.ok, "a skip is not a failure")

    def test_but_skips_do_make_the_run_incomplete(self):
        """'Nothing failed' and 'everything was verified' are different claims."""
        self.remove("core/token_budget.py")
        report = project_doctor.run(full=False)
        self.assertTrue(report.ok)
        self.assertFalse(report.complete)
        self.assertIn("model window constants agree", report.skipped_names())

    def test_incompleteness_is_stated_loudly_in_the_text_output(self):
        self.remove("core/token_budget.py")
        rendered = project_doctor.render_text(project_doctor.run(full=False), full=False)
        self.assertIn("VERIFICATION INCOMPLETE", rendered)
        self.assertIn("complete    : NO", rendered)
        self.assertIn("model window constants agree", rendered)

    def test_a_complete_run_says_so(self):
        if not self.git_ok:
            self.skipTest("git unavailable")
        rendered = project_doctor.render_text(project_doctor.run(full=False), full=False)
        self.assertIn("complete    : YES", rendered)
        self.assertNotIn("VERIFICATION INCOMPLETE", rendered)


class ExitCodeTests(DoctorTestCase):
    def test_a_clean_repository_exits_zero(self):
        with mock.patch("sys.stdout"):
            self.assertEqual(project_doctor.main([]), 0)

    def test_a_failure_drives_a_nonzero_exit_code(self):
        self.remove("docs/project/ARCHITECTURE.md")
        with mock.patch("sys.stdout"):
            self.assertEqual(project_doctor.main([]), 1)

    def test_a_warning_alone_does_not_change_the_exit_code(self):
        path = os.path.join(self.root, "docs/project/decisions/ADR-002-other.md")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(GOOD_ADR)
        with mock.patch("sys.stdout"):
            self.assertEqual(project_doctor.main([]), 0)

    def test_a_skip_alone_does_not_change_the_exit_code(self):
        """Deliberate: the exit code tracks failures. Completeness is read separately."""
        self.remove("core/token_budget.py")
        with mock.patch("sys.stdout"):
            self.assertEqual(project_doctor.main([]), 0)

    def test_a_directory_that_is_not_the_repository_exits_two(self):
        shutil.rmtree(os.path.join(self.root, "core"))
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(project_doctor.main([]), 2)


class JsonOutputTests(DoctorTestCase):
    def payload(self):
        return json.loads(project_doctor.render_json(project_doctor.run(), full=False))

    def test_json_mode_emits_valid_parseable_json(self):
        payload = self.payload()
        self.assertEqual(payload["tool"], "project_doctor")
        self.assertEqual(payload["mode"], "quick")
        self.assertIn("summary", payload)
        self.assertIn("checks", payload)

    def test_every_check_carries_the_documented_fields(self):
        payload = self.payload()
        self.assertTrue(payload["checks"])
        for check in payload["checks"]:
            self.assertEqual(sorted(check), ["detail", "group", "name", "status"])
            self.assertIn(check["status"], (PASS, WARN, FAIL, SKIP))

    def test_the_summary_agrees_with_the_check_list(self):
        payload = self.payload()
        counted = {
            "pass": sum(1 for c in payload["checks"] if c["status"] == PASS),
            "warn": sum(1 for c in payload["checks"] if c["status"] == WARN),
            "fail": sum(1 for c in payload["checks"] if c["status"] == FAIL),
            "skip": sum(1 for c in payload["checks"] if c["status"] == SKIP),
        }
        for key, value in counted.items():
            self.assertEqual(payload["summary"][key], value, key)

    def test_json_exposes_ok_and_complete_separately(self):
        payload = self.payload()
        summary = payload["summary"]
        for key in ("ok", "no_failures", "complete", "skipped_checks"):
            self.assertIn(key, summary)
        self.assertEqual(summary["ok"], summary["no_failures"])
        self.assertEqual(summary["ok"], summary["fail"] == 0)
        self.assertEqual(summary["complete"], summary["skip"] == 0)

    def test_a_run_can_be_ok_but_incomplete(self):
        """The distinction is only useful if it can actually diverge."""
        self.remove("core/token_budget.py")
        payload = self.payload()
        self.assertTrue(payload["summary"]["no_failures"])
        self.assertFalse(payload["summary"]["complete"])
        self.assertIn("model window constants agree", payload["summary"]["skipped_checks"])

    def test_json_stays_valid_when_a_check_fails(self):
        """Failure details are interpolated into strings; they must not break the JSON."""
        with open(os.path.join(self.root, "requirements.txt"), "w", encoding="utf-8") as handle:
            handle.write('weird-package>=1.0 ; "quoted"\n')
        payload = self.payload()
        self.assertFalse(payload["summary"]["ok"])


class QuickModeStaysQuickTests(unittest.TestCase):
    """These run against the *real* repository — the cost is what is being measured."""

    # Runs quick mode in a subprocess and reports which heavy modules it NEWLY imported.
    # The before-set is captured before project_doctor is imported, so a module the
    # surrounding environment already loaded is never attributed to the doctor. That
    # distinction is the whole point: an independent reviewer ran this suite in an
    # environment with numpy preloaded and the old "is it in sys.modules at the end"
    # form failed for a reason that had nothing to do with this repository.
    PROBE = (
        "import sys, json\n"
        "HEAVY = {heavy!r}\n"
        "before = sorted(m for m in HEAVY if m in sys.modules)\n"
        "{preload}"
        "after_preload = sorted(m for m in HEAVY if m in sys.modules)\n"
        "sys.path.insert(0, {scripts!r})\n"
        "import project_doctor\n"
        "project_doctor.run(full=False)\n"
        "after = sorted(m for m in HEAVY if m in sys.modules)\n"
        "print(json.dumps({{'before': before, 'preloaded': after_preload,\n"
        "                  'after': after,\n"
        "                  'newly': sorted(set(after) - set(after_preload))}}))\n"
    )

    def _run_probe(self, preload: str = "") -> dict:
        program = self.PROBE.format(
            heavy=project_doctor.HEAVY_MODULES,
            scripts=os.path.join(REPO, "scripts"),
            preload=preload,
        )
        done = subprocess.run([sys.executable, "-c", program], cwd=REPO,
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_quick_mode_newly_imports_no_heavy_module(self):
        """Importing project_doctor and running quick mode must not pull in the ML stack.

        Asserted as a *delta*, not as an absolute view of sys.modules: what matters is
        what this code causes to be imported, not what the hosting interpreter happened
        to have loaded already.
        """
        result = self._run_probe()
        self.assertEqual(result["newly"], [],
                         f"quick mode newly imported: {result['newly']}")

    def test_the_check_survives_heavy_modules_being_preloaded(self):
        """Portability: the reviewer's environment had numpy in sys.modules already.

        Every heavy module is forced into sys.modules before project_doctor is
        imported. The delta must still be empty — a preloaded module belongs to the
        environment, not to the doctor.
        """
        preload = (
            "import types\n"
            "for _m in HEAVY:\n"
            "    sys.modules.setdefault(_m, types.ModuleType(_m))\n"
        )
        result = self._run_probe(preload)
        self.assertEqual(sorted(result["preloaded"]),
                         sorted(project_doctor.HEAVY_MODULES),
                         "the preload step did not take effect")
        self.assertEqual(result["newly"], [],
                         f"quick mode newly imported: {result['newly']}")

    def test_a_preloaded_heavy_module_is_visible_in_process_too(self):
        """The in-process form of the same guarantee, with a stub injected here."""
        name = "onnxruntime"
        already = name in sys.modules
        if not already:
            sys.modules[name] = types.ModuleType(name)
            self.addCleanup(sys.modules.pop, name, None)
        before = {m for m in project_doctor.HEAVY_MODULES if m in sys.modules}
        project_doctor.run(full=False)
        after = {m for m in project_doctor.HEAVY_MODULES if m in sys.modules}
        self.assertEqual(after - before, set())

    def test_quick_mode_makes_no_network_connection(self):
        """A doctor that phones home is a doctor people run less often."""
        class Forbidden(socket.socket):
            def __init__(self, *args, **kwargs):
                raise AssertionError("quick mode opened a socket")

        def forbidden_connection(*args, **kwargs):
            raise AssertionError("quick mode opened a connection")

        with mock.patch.object(socket, "socket", Forbidden), \
             mock.patch.object(socket, "create_connection", forbidden_connection):
            report = project_doctor.run(full=False)
        self.assertTrue(report.checks)

    def test_quick_mode_runs_against_this_repository_without_internal_errors(self):
        report = project_doctor.run(full=False)
        internal = [c for c in report.checks if c.group == "doctor"]
        self.assertEqual(internal, [], f"checks raised: {internal}")
        self.assertGreaterEqual(len(report.checks), 10)

    def test_this_repository_currently_has_no_failures(self):
        """If this ever fails, read the FAIL lines — that is the point of the tool."""
        report = project_doctor.run(full=False)
        failures = [(c.name, c.detail) for c in report.checks if c.status == FAIL]
        self.assertEqual(failures, [], f"project_doctor reports failures: {failures}")

    def test_this_repository_has_no_personal_data_in_tracked_content(self):
        """Including this file. Fixtures above are assembled at runtime for this reason."""
        report = project_doctor.run(full=False)
        by_name = {c.name: c for c in report.checks}
        for name in ("no personal home paths in tracked content",
                     "no hardcoded Clerk ids in tracked content"):
            check = by_name[name]
            if check.status == SKIP:
                self.skipTest("git unavailable")
            self.assertEqual(check.status, PASS, f"{name}: {check.detail}")


class RenderingTests(DoctorTestCase):
    def test_text_output_names_every_check(self):
        report = project_doctor.run(full=False)
        rendered = project_doctor.render_text(report, full=False)
        for check in report.checks:
            self.assertIn(check.name, rendered)

    def test_text_output_says_which_mode_ran(self):
        report = project_doctor.run(full=False)
        self.assertIn("quick", project_doctor.render_text(report, full=False))
        self.assertIn("full", project_doctor.render_text(report, full=True))

    def test_failures_are_announced_not_buried(self):
        self.remove("docs/project/KNOWN_ISSUES.md")
        report = project_doctor.run(full=False)
        rendered = project_doctor.render_text(report, full=False)
        self.assertIn("no failures : NO", rendered)


class RegexTests(unittest.TestCase):
    """The two scanners, pinned directly — they are the privacy guarantee."""

    def test_personal_path_shapes(self):
        for text in (SYNTHETIC_MAC_HOME, SYNTHETIC_LINUX_HOME, SYNTHETIC_WINDOWS_HOME):
            self.assertTrue(project_doctor._PERSONAL_PATH.search(text), text)

    def test_generic_paths_are_not_personal(self):
        for text in ("/usr/local/bin", "core/models.py", "docs/project/", _H):
            self.assertIsNone(project_doctor._PERSONAL_PATH.search(text), text)

    def test_placeholder_homes_are_recognised_as_placeholders(self):
        for text in (PLACEHOLDER_MAC_HOME, PLACEHOLDER_LINUX_HOME, _U + "<name>"):
            self.assertTrue(project_doctor._PLACEHOLDER_HOME.search(text), text)

    def test_a_real_looking_home_is_not_a_placeholder(self):
        self.assertIsNone(project_doctor._PLACEHOLDER_HOME.search(SYNTHETIC_MAC_HOME))

    def test_clerk_id_shape(self):
        self.assertTrue(project_doctor._CLERK_ID.search(SYNTHETIC_CLERK_ID))

    def test_short_or_placeholder_ids_are_not_matched(self):
        for text in ("user_id", "<clerk_user_id>", "user_abc", "a user_id field"):
            self.assertIsNone(project_doctor._CLERK_ID.search(text), text)


class SingleAgentEntryPointTests(DoctorTestCase):
    """One AGENTS.md, one CLAUDE.md, both at the root.

    The rule is old; what is new is that a tool now breaks it unprompted.
    Next 16's `next dev` writes both files into `frontend_app/` on every start
    and re-creates them when deleted, and the `CLAUDE.md` it writes is the
    single line `@AGENTS.md` -- so an agent working in that directory loads
    Next's block instead of this project's protocol. These tests cover the
    stray file and the one config line that stops it being written.
    """

    def test_a_generated_agents_file_elsewhere_is_a_failure(self):
        with open(os.path.join(self.root, "frontend_app", "AGENTS.md"),
                  "w", encoding="utf-8") as handle:
            handle.write("<!-- BEGIN:nextjs-agent-rules -->\n")
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["one agent entry point, at the root"], FAIL)
        self.assertIn("frontend_app/AGENTS.md",
                      self.detail(report, "one agent entry point, at the root"))
        self.assertFalse(report.ok)

    def test_a_generated_claude_file_elsewhere_is_a_failure(self):
        """The more dangerous of the two: its whole content is `@AGENTS.md`."""
        with open(os.path.join(self.root, "frontend_app", "CLAUDE.md"),
                  "w", encoding="utf-8") as handle:
            handle.write("@AGENTS.md\n")
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["one agent entry point, at the root"], FAIL)

    def test_the_root_pair_alone_passes(self):
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["one agent entry point, at the root"], PASS)

    def test_a_dependency_shipping_its_own_agents_file_is_ignored(self):
        """`node_modules` is full of other people's AGENTS.md files."""
        vendored = os.path.join(self.root, "frontend_app", "node_modules", "pkg")
        os.makedirs(vendored, exist_ok=True)
        with open(os.path.join(vendored, "AGENTS.md"), "w", encoding="utf-8") as handle:
            handle.write("# somebody else's\n")
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["one agent entry point, at the root"], PASS)

    def test_removing_the_config_guard_is_a_failure(self):
        path = os.path.join(self.root, "frontend_app", "next.config.ts")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("const nextConfig = {};\nexport default nextConfig;\n")
        self.restage()
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["next dev cannot generate agent files"], FAIL)
        self.assertFalse(report.ok)

    def test_an_unreadable_config_skips_rather_than_passing(self):
        """A check that could not run must never report PASS."""
        self.remove("frontend_app/next.config.ts")
        report = project_doctor.run(full=False)
        self.assertEqual(
            self.statuses(report)["next dev cannot generate agent files"], SKIP)


if __name__ == "__main__":
    unittest.main()
