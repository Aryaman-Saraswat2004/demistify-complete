"""The startup scripts must verify the environment, never repair it.

`start-backend.command` proves its dependencies by importing them.
`start-frontend.command` proves its dependencies exist and refuses to install
them -- it used to run `npm install` on every launch, which re-resolves semver
ranges and so can change a working node_modules (and rewrite the lockfile)
seconds before a demo. Both scripts now fail loudly with the exact setup
command instead of trying to fix anything themselves.

`start-backend.command` in particular:

Phase 1A hit exactly the failure this guards: a venv copied from another Mac
had every package directory and every `.so` present -- so any path-based check
passed -- and macOS then refused the native libraries at dlopen time. scipy,
pydantic_core, onnxruntime and sklearn all failed on import while
`importlib.util.find_spec` would have reported all four as fine.

These are structural assertions over the script text. The scripts themselves are
bash and need macOS to run; executing them is covered by native validation rather
than from here.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REQUIRED_MODULES = ("fastapi", "uvicorn", "onnxruntime", "faiss", "numpy", "sklearn")


class StartBackendScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.path = os.path.join(root, "start-backend.command")
        with open(cls.path, encoding="utf-8") as f:
            cls.source = f.read()
        cls.code = "\n".join(
            line for line in cls.source.splitlines()
            if not line.lstrip().startswith("#")
        )

    def test_it_really_imports_rather_than_locating(self):
        self.assertIn("__import__", self.code)
        self.assertNotIn(
            "find_spec", self.code,
            "find_spec passes for a venv whose native libraries macOS refuses "
            "to load -- the exact failure this check exists to catch",
        )

    def test_every_native_dependency_is_covered(self):
        for module in REQUIRED_MODULES:
            self.assertIn(f'"{module}"', self.code, module)

    def test_it_never_installs_anything(self):
        for line in self.code.splitlines():
            stripped = line.strip()
            if "pip install" in stripped:
                self.assertTrue(
                    stripped.startswith("echo"),
                    f"pip install must only ever be printed as advice: {stripped!r}",
                )
        self.assertNotIn("pip install -q -r", self.code)

    def test_a_failed_check_exits_non_zero(self):
        self.assertIn("sys.exit(1)", self.code)
        self.assertIn("exit 1", self.code)

    def test_failure_output_names_the_rebuild_command(self):
        self.assertIn("python3.11 -m venv venv", self.source)
        self.assertIn("pip install -r requirements.txt", self.source)

    def test_it_reports_the_error_without_dumping_a_traceback(self):
        """A traceback buries the one line that matters under library frames."""
        self.assertIn("type(e).__name__", self.code)
        self.assertNotIn("traceback", self.code)

    def test_no_secret_or_user_id_is_printed(self):
        import re
        self.assertIsNone(re.search(r"user_3[A-Za-z0-9]{15,}", self.source))
        for name in ("OPENROUTER_API_KEY", "CLERK_SECRET", "SUPABASE_KEY"):
            self.assertNotIn(name, self.source)

    def test_the_embedded_python_is_valid(self):
        """The check runs inside a heredoc, so a syntax error there would only
        surface as a confusing runtime failure at demo time."""
        start = self.source.index("PY\n", self.source.index("<<'PY'"))
        block = self.source[self.source.index("<<'PY'") + len("<<'PY'\n"):start]
        compile(block, "start-backend-check", "exec")


class StartFrontendScriptTests(unittest.TestCase):
    """`start-frontend.command` must not resolve or install packages.

    `npm install` is not `npm ci`. It re-resolves the semver ranges in
    package.json, so a patch release published this morning can land in
    node_modules during an ordinary launch, and package-lock.json can be
    rewritten underneath a clean checkout. That is a strange thing to allow at
    any time and an actively dangerous one four seconds before an interview
    demo, which is when this script is most likely to run.
    """

    @classmethod
    def setUpClass(cls):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.path = os.path.join(root, "start-frontend.command")
        with open(cls.path, encoding="utf-8") as f:
            cls.source = f.read()
        cls.code = "\n".join(
            line for line in cls.source.splitlines()
            if not line.lstrip().startswith("#")
        )

    def test_it_never_installs_anything(self):
        for line in self.code.splitlines():
            stripped = line.strip()
            for installer in ("npm install", "npm ci", "npm update", "npm audit"):
                if installer in stripped:
                    self.assertTrue(
                        stripped.startswith("echo"),
                        f"{installer} must only ever be printed as advice: {stripped!r}",
                    )

    def test_it_verifies_the_dependencies_are_actually_there(self):
        self.assertIn("node_modules", self.code)
        self.assertIn("node_modules/next", self.code)

    def test_a_missing_install_exits_non_zero_rather_than_starting(self):
        exit_line = self.code.index("exit 1")
        dev_line = self.code.index("npm run dev")
        self.assertLess(exit_line, dev_line)

    def test_failure_output_names_the_setup_command(self):
        self.assertIn("npm ci", self.source)
        self.assertIn("Nothing has been installed or changed", self.source)

    def test_it_still_starts_the_dev_server(self):
        self.assertIn("npm run dev", self.code)

    def test_no_secret_or_user_id_is_printed(self):
        import re
        self.assertIsNone(re.search(r"user_3[A-Za-z0-9]{15,}", self.source))
        for name in ("OPENROUTER_API_KEY", "CLERK_SECRET", "SUPABASE_KEY"):
            self.assertNotIn(name, self.source)


if __name__ == "__main__":
    unittest.main()
