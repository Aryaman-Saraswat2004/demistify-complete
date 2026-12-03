"""Installation safety tests using disposable copies and synthetic configuration."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location("handoff", Path(__file__).with_name("handoff.py"))
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


class PackageSafety(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="Demistify test with spaces ")
        self.root = Path(self.temp.name).resolve()
        self.patchers = []
        for name, value in {"ROOT": self.root, "APP": self.root / "Project",
                            "FRONT": self.root / "Project/frontend_app",
                            "STATE": self.root / "Project/_runtime", "LOGS": self.root / "Project/logs"}.items():
            patcher = mock.patch.object(handoff, name, value)
            patcher.start()
            self.patchers.append(patcher)
        (self.root / "Project/frontend_app").mkdir(parents=True)
        handoff.private_dirs()
        (self.root / "tools").mkdir()

    def tearDown(self):
        for patcher in reversed(self.patchers):
            patcher.stop()
        self.temp.cleanup()

    def manifest(self):
        file = self.root / "Project/main.py"
        file.write_text("original\n")
        (self.root / "MANIFEST.sha256").write_text(handoff.digest(file) + "  Project/main.py\n", encoding="utf-8")
        return file

    def test_manifest_accepts_original_and_rejects_tampering(self):
        file = self.manifest()
        handoff.verify()
        file.write_text("modified\n")
        with self.assertRaises(handoff.HandoffError):
            handoff.verify()

    def test_pristine_finds_runtime_state(self):
        self.manifest()
        (self.root / "Project/.env").write_text("EXAMPLE=\n")
        handoff.verify()
        with self.assertRaises(handoff.HandoffError):
            handoff.verify(pristine=True)

    def test_missing_file_fails(self):
        self.manifest().unlink()
        with self.assertRaises(handoff.HandoffError):
            handoff.verify()

    def test_unexpected_source_file_fails(self):
        self.manifest()
        (self.root / "Project/extra.py").write_text("surprise")
        with self.assertRaises(handoff.HandoffError):
            handoff.verify()

    def test_shipped_symlink_fails(self):
        file = self.manifest()
        original = self.root / "copy"
        file.rename(original)
        file.symlink_to(original)
        with self.assertRaises(handoff.HandoffError):
            handoff.verify()

    def test_environment_discards_ambient_credentials(self):
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "synthetic", "CLERK_SECRET_KEY": "synthetic", "SUPABASE_URL": "https://example.invalid", "NODE_OPTIONS": "arbitrary", "PYTHONPATH": "arbitrary", "HF_TOKEN": "synthetic"}):
            env = handoff.environment()
        self.assertEqual(env["OPENROUTER_API_KEY"], "")
        self.assertEqual(env["SUPABASE_URL"], "")
        for key in ("CLERK_SECRET_KEY", "NODE_OPTIONS", "PYTHONPATH", "HF_TOKEN"):
            self.assertNotIn(key, env)

    def test_configuration_never_executes_shell_text(self):
        config = self.root / "Project/.env"
        marker = self.root / "must not exist"
        config.write_text("OPENROUTER_API_KEY=$(touch '" + str(marker) + "')\n")
        self.assertIn("$(", handoff.parse_config(config)["OPENROUTER_API_KEY"])
        self.assertFalse(marker.exists())

    def test_configuration_rejects_cloud_sync_without_exposing_value(self):
        (self.root / "Project/.env").write_text("SUPABASE_URL=synthetic-private-value\n")
        (self.root / "Project/frontend_app/.env.local").write_text("NEXT_PUBLIC_BACKEND_URL=http://localhost:8000\n")
        with self.assertRaises(handoff.HandoffError) as raised:
            handoff.configuration()
        self.assertNotIn("synthetic-private-value", str(raised.exception))

    def test_stop_refuses_unrelated_process(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            handoff.write_json(self.root / "Project/_runtime/processes.json", {"backend": {"pid": child.pid, "control_port": 0, "nonce": "wrong"}})
            with self.assertRaises(handoff.HandoffError):
                handoff.stop()
            self.assertIsNone(child.poll())
        finally:
            child.terminate()
            child.wait(timeout=5)

    def test_launch_refuses_occupied_port_before_building(self):
        with socket.socket() as listener:
            try:
                listener.bind(("127.0.0.1", 8000))
            except OSError:
                self.skipTest("port already occupied by another application")
            listener.listen()
            with mock.patch.object(handoff, "verify"), mock.patch.object(handoff, "platform_check"), mock.patch.object(handoff, "configuration"), mock.patch.object(handoff, "build") as build:
                with self.assertRaises(handoff.HandoffError):
                    handoff.start()
                build.assert_not_called()
            self.assertGreater(listener.fileno(), 0)

    def test_supervisor_stops_its_own_child_under_path_with_spaces(self):
        source = Path(__file__).with_name("supervisor.py")
        target = self.root / "tools/supervisor.py"
        shutil.copyfile(source, target)
        nonce = "synthetic-ownership-nonce"
        record_path = self.root / "Project/_runtime/backend.control.json"
        parent = subprocess.Popen([sys.executable, "-B", str(target), nonce, str(record_path), sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            time.sleep(0.5)
            record = json.loads(record_path.read_text())
            self.assertTrue(handoff.owned(record))
            handoff.write_json(self.root / "Project/_runtime/processes.json", {"backend": record})
            # Reap the child concurrently so macOS's ps cannot keep reporting a
            # zombie while the stop controller is checking its identity.
            import threading
            waiter = threading.Thread(target=parent.wait)
            waiter.start()
            handoff.stop()
            waiter.join(timeout=5)
            self.assertIsNotNone(parent.poll())
        finally:
            if parent.poll() is None:
                parent.terminate()
                parent.wait(timeout=20)


if __name__ == "__main__":
    unittest.main()
