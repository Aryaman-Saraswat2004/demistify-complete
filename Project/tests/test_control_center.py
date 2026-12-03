"""The Control Center must be incapable of destroying anything.

Not "must be careful with" -- incapable. This is the script a person runs when
they are nervous and short of time, and the failure mode that matters is not a
crash: it is a menu that helpfully "fixes" something minutes before a demo and
changes an environment that was working, or that frees a port by terminating a
process it only assumed was its own.

So these are structural assertions over the script text. They hold for every
path through the menu, including the ones no test executes, which is the point:
the guarantee is "this code does not contain the ability", not "the paths we
happened to exercise behaved". Comment lines are stripped before matching, so
the safety contract can name the dangerous commands in prose without the tests
mistaking documentation for behaviour -- the same convention
`test_startup_script.py` uses.

The launcher a person double-clicks lives outside the repository, beside the
project folder, where Finder needs it. The canonical copy is tracked here, and
the last test asserts the deployed one has not drifted from it -- otherwise the
reviewed file and the executed file would be free to differ, which is exactly
the situation the tracked copy exists to prevent.
"""

import os
import re
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROL = os.path.join(REPO, "scripts", "control_center.sh")
LAUNCHER = os.path.join(REPO, "scripts", "control_center_launcher.command")
DEPLOYED = os.path.join(os.path.dirname(REPO), "DEMISTIFY CONTROL CENTER.command")


def _strip_comments(source):
    return "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith("#")
    )


class ControlCenterFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(CONTROL, encoding="utf-8") as f:
            cls.source = f.read()
        cls.code = _strip_comments(cls.source)


class SafetyContractTests(ControlCenterFile):
    """No menu path may destroy, repair, or terminate."""

    DESTRUCTIVE = (
        "rm -rf", "rm -f", "rmdir", "shutil.rmtree",
        "git reset", "git clean", "git checkout --", "git rebase",
        "git filter-branch", "git push", "git commit", "git rm",
        "> /dev/null 2>&1 &&  rm",
    )

    TERMINATION = ("killall", "pkill", "kill -", "kill $", "kill ", "apple.terminal quit")

    INSTALLERS = ("pip install", "npm install", "npm ci", "npm update",
                  "npm audit", "pip3 install", "brew install")

    def test_it_deletes_nothing(self):
        for token in self.DESTRUCTIVE:
            self.assertNotIn(token, self.code, token)

    def test_it_terminates_no_process(self):
        """`killall python` would end a Jupyter kernel as happily as this app,
        and no ownership test a shell has is good enough to promise otherwise."""
        for token in self.TERMINATION:
            self.assertNotIn(token, self.code, token)

    def test_installers_appear_only_as_printed_advice(self):
        for line in self.code.splitlines():
            stripped = line.strip()
            for token in self.INSTALLERS:
                if token in stripped:
                    self.assertTrue(
                        stripped.startswith("say ") or stripped.startswith("echo"),
                        f"{token} must only ever be printed as advice: {stripped!r}",
                    )

    def test_it_never_writes_to_a_project_file(self):
        """Redirection into the repository would be persistent state the menu
        keeps for its own convenience -- the thing that later goes stale."""
        self.assertNotIn(">>", self.code)
        for match in re.finditer(r"[^\s>]>\s*\"?\$(ROOT|WORKSPACE)", self.code):
            self.fail(f"writes into the project tree: {match.group(0)!r}")

    def test_it_never_edits_configuration(self):
        for token in (".env", "env.local"):
            for line in self.code.splitlines():
                if token in line:
                    self.assertNotIn(">", line, line)

    def test_it_registers_no_cleanup_trap(self):
        """Closing the window abruptly must not trigger anything at all."""
        self.assertNotIn("trap ", self.code)

    def test_no_secret_or_user_id_appears(self):
        self.assertIsNone(re.search(r"user_3[A-Za-z0-9]{15,}", self.source))
        for name in ("OPENROUTER_API_KEY", "CLERK_SECRET", "SUPABASE_KEY",
                     "SUPABASE_SERVICE_ROLE_KEY"):
            self.assertNotIn(name, self.source)

    def test_it_hardcodes_no_absolute_path(self):
        """The workspace must stay movable and renameable."""
        self.assertIsNone(
            re.search(r"(?:/Users/|/home/)[A-Za-z0-9._-]+", self.source))


class MenuTests(ControlCenterFile):

    def test_the_menu_offers_exactly_the_eight_documented_items(self):
        labels = re.findall(r'say "    (\d)  (.+)"', self.source)
        self.assertEqual([n for n, _ in labels], list("12345678"))
        self.assertEqual(
            [t for _, t in labels],
            ["Run Demistify",
             "Pre-Interview Readiness Check",
             "Open START_HERE",
             "Open Interview Preparation Guide",
             "Open Technical Architecture",
             "Open Demo Folder",
             "Open Demistify Project Folder",
             "Exit"],
        )

    def test_no_menu_item_offers_maintenance_or_repair(self):
        """Checked against the item labels themselves, not the file: the
        surrounding script legitimately contains words like "reset" (the ANSI
        colour variable) that say nothing about what the menu offers."""
        labels = [text.lower()
                  for text in re.findall(r'say "    \d  (.+)"', self.source)]
        for word in ("reset", "clean", "rebuild", "reinstall", "delete", "clear",
                     "purge", "repair", "stop", "kill", "install", "update",
                     "push", "fix"):
            for label in labels:
                self.assertNotIn(word, label, f"menu offers {word!r}: {label!r}")

    def test_every_branch_of_the_dispatch_is_reachable(self):
        cases = re.findall(r"^\s+(\d)\)", self.source, re.MULTILINE)
        self.assertEqual(sorted(cases), list("12345678"))

    def test_exit_says_running_services_are_unaffected(self):
        self.assertIn("Any running services are unaffected", self.source)


class ServiceOwnershipTests(ControlCenterFile):

    def test_ownership_is_decided_by_the_response_not_the_port_number(self):
        self.assertIn("Demistify Backend", self.code)
        self.assertIn('grep -q "$marker"', self.code)

    def test_a_foreign_port_refuses_and_changes_nothing(self):
        self.assertIn('if [ "$backend" = "FOREIGN" ]', self.code)
        self.assertIn('if [ "$frontend" = "FOREIGN" ]', self.code)
        self.assertIn("nothing has been terminated", self.source.lower())

    def test_an_already_running_service_is_reused_rather_than_duplicated(self):
        self.assertIn('if [ "$backend" = "DEMISTIFY" ]', self.code)
        self.assertIn('if [ "$frontend" = "DEMISTIFY" ]', self.code)
        self.assertIn("reusing it", self.source)

    def test_port_inspection_is_read_only(self):
        """lsof and curl observe; neither can change what they are looking at."""
        self.assertIn("lsof -nP -iTCP", self.code)
        self.assertNotIn("curl -X", self.code)
        self.assertNotIn("--data", self.code)

    def test_services_are_launched_in_their_own_windows_not_as_children(self):
        """Closing the menu must not take the demo down with it."""
        self.assertIn('open "$ROOT/start-backend.command"', self.code)
        self.assertIn('open "$ROOT/start-frontend.command"', self.code)
        self.assertNotIn("uvicorn", self.code)
        self.assertNotIn("npm run dev", self.code)

    def test_the_browser_opens_only_after_both_services_are_ready(self):
        ready = self.code.index("wait_until_ready \"$FRONTEND_PORT\"")
        browser = self.code.index('open "http://localhost:${FRONTEND_PORT}"')
        self.assertLess(ready, browser)

    def test_a_service_that_never_becomes_ready_does_not_open_a_browser(self):
        run = self.code[self.code.index("run_demistify()"):]
        first_failure = run.index("did not become ready")
        browser = run.index('open "http://localhost:${FRONTEND_PORT}"')
        self.assertLess(first_failure, browser)
        self.assertIn("The browser has not been opened", self.source)


class ShellCorrectnessTests(ControlCenterFile):

    def test_the_script_parses(self):
        result = subprocess.run(["bash", "-n", CONTROL],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_it_is_executable(self):
        self.assertTrue(os.access(CONTROL, os.X_OK))

    def test_paths_are_quoted_against_spaces(self):
        """The real workspace folder has spaces and a hyphen in its name."""
        for bare in ("$ROOT/", "$WORKSPACE/", "$HERE/"):
            for line in self.code.splitlines():
                if bare in line and "#" not in line:
                    self.assertIn('"', line, f"unquoted path expansion: {line!r}")

    def test_it_locates_itself_rather_than_being_told_where_it_is(self):
        self.assertIn("BASH_SOURCE[0]", self.code)
        self.assertIn("pwd -P", self.code)


class LauncherTests(unittest.TestCase):
    """The thin wrapper that Finder actually runs."""

    @classmethod
    def setUpClass(cls):
        with open(LAUNCHER, encoding="utf-8") as f:
            cls.source = f.read()
        cls.code = _strip_comments(cls.source)

    def test_it_parses(self):
        result = subprocess.run(["bash", "-n", LAUNCHER],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_it_starts_with_a_shebang_and_has_unix_line_endings(self):
        with open(LAUNCHER, "rb") as f:
            raw = f.read()
        self.assertTrue(raw.startswith(b"#!/bin/bash\n"))
        self.assertNotIn(b"\r\n", raw)

    def test_it_is_executable(self):
        self.assertTrue(os.access(LAUNCHER, os.X_OK))

    def test_it_derives_the_project_path_from_its_own_location(self):
        self.assertIn("BASH_SOURCE[0]", self.code)
        self.assertIn("pwd -P", self.code)
        self.assertIn('CONTROL="$HERE/Project/scripts/control_center.sh"', self.code)

    def test_it_hardcodes_no_absolute_path(self):
        self.assertIsNone(
            re.search(r"(?:/Users/|/home/)[A-Za-z0-9._-]+", self.source))

    def test_it_delegates_rather_than_deciding(self):
        """Everything reviewable belongs in the tracked script, not out here."""
        self.assertIn("exec /bin/bash", self.code)
        for token in ("rm ", "kill", "npm ", "pip ", "git "):
            self.assertNotIn(token, self.code, token)

    def test_a_missing_project_is_reported_without_changing_anything(self):
        self.assertIn("Could not find the Demistify project", self.source)
        self.assertIn("Nothing has been changed", self.source)

    def test_it_survives_a_path_containing_spaces(self):
        for line in self.code.splitlines():
            if "$HERE" in line and "=" not in line:
                self.assertIn('"', line, line)

    @unittest.skipUnless(os.path.exists(DEPLOYED),
                         "no deployed launcher beside the project folder")
    def test_the_deployed_launcher_has_not_drifted_from_this_one(self):
        with open(LAUNCHER, "rb") as a, open(DEPLOYED, "rb") as b:
            self.assertEqual(a.read(), b.read(),
                             "the double-clicked launcher differs from the tracked copy")

    @unittest.skipUnless(os.path.exists(DEPLOYED), "no deployed launcher")
    def test_the_deployed_launcher_is_executable(self):
        self.assertTrue(os.access(DEPLOYED, os.X_OK))


class NoRuntimeStateInRepositoryTests(ControlCenterFile):
    """The menu keeps nothing it would later have to trust."""

    def test_it_writes_no_pid_or_state_file(self):
        for token in (".pid", "pidfile", "PIDFILE", ".state", "statefile",
                      "mktemp", "tee "):
            self.assertNotIn(token, self.code, token)

    def test_liveness_is_probed_not_remembered(self):
        """Stale runtime metadata is how a launcher starts lying about what is
        running; asking the port every time cannot go stale."""
        self.assertIn("port_state()", self.code)
        self.assertIn("port_listening()", self.code)


if __name__ == "__main__":
    unittest.main()
