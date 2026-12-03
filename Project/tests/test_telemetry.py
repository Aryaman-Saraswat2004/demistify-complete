"""Memory telemetry must say what it actually measured.

Both `_rss_mb()` implementations read /proc, so on macOS -- where this project
is developed and where the M1 indexing investigation is happening -- every
indexing log line read `rss=-1 MB`.

The fix cannot simply substitute macOS's number for Linux's: `ru_maxrss` is
*peak* RSS since process start, not current RSS. These tests pin the part that
matters, which is that the two are never labelled the same.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import telemetry  # noqa: E402
from core.telemetry import (  # noqa: E402
    CURRENT_RSS,
    PEAK_RSS,
    UNAVAILABLE,
    memory_note,
    memory_usage,
)


class MemoryUsageTests(unittest.TestCase):
    def test_returns_a_value_and_a_kind_on_this_platform(self):
        value, kind = memory_usage()
        self.assertIn(kind, (CURRENT_RSS, PEAK_RSS, UNAVAILABLE))
        if kind != UNAVAILABLE:
            self.assertGreater(value, 0, "a running process has non-zero memory")
            self.assertLess(value, 100_000, "value looks like the wrong unit")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux-only path")
    def test_linux_reports_current_rss(self):
        value, kind = memory_usage()
        self.assertEqual(kind, CURRENT_RSS)
        self.assertGreater(value, 0)

    def test_darwin_reports_peak_rss_in_megabytes(self):
        """ru_maxrss is bytes on Darwin and kilobytes on Linux -- reading it with
        the wrong unit is a 1024x error, so the conversion is pinned here."""
        fake_resource = mock.Mock()
        fake_resource.RUSAGE_SELF = 0
        fake_resource.getrusage.return_value = mock.Mock(
            ru_maxrss=512 * 1024 * 1024  # 512 MB expressed in bytes
        )
        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch.dict(sys.modules, {"resource": fake_resource}):
            value, kind = memory_usage()
        self.assertEqual(kind, PEAK_RSS)
        self.assertAlmostEqual(value, 512.0, places=3)

    def test_unknown_platform_is_reported_as_unavailable_not_as_a_number(self):
        with mock.patch.object(sys, "platform", "sunos5"):
            value, kind = memory_usage()
        self.assertEqual(kind, UNAVAILABLE)
        self.assertEqual(value, -1.0)

    def test_unreadable_proc_degrades_to_unavailable(self):
        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch("builtins.open", side_effect=OSError("nope")):
            value, kind = memory_usage()
        self.assertEqual(kind, UNAVAILABLE)
        self.assertEqual(value, -1.0)


class MemoryNoteTests(unittest.TestCase):
    def test_note_carries_the_kind_with_the_number(self):
        note = memory_note()
        self.assertRegex(note, r"^(rss|peak-rss)=\d+ MB$|^memory=unavailable$")

    def test_peak_is_never_labelled_as_current(self):
        """The whole point: a peak reading must not print as `rss=`, which would
        suggest a leak whenever a large job had finished."""
        with mock.patch.object(telemetry, "memory_usage", return_value=(1142.9, PEAK_RSS)):
            note = memory_note()
        self.assertEqual(note, "peak-rss=1143 MB")
        self.assertNotIn("rss=1143", note.replace("peak-rss=1143", ""))

    def test_unavailable_prints_no_misleading_number(self):
        with mock.patch.object(telemetry, "memory_usage", return_value=(-1.0, UNAVAILABLE)):
            note = memory_note()
        self.assertEqual(note, "memory=unavailable")
        self.assertNotIn("-1", note)


class CallSiteTests(unittest.TestCase):
    def test_no_module_defines_its_own_rss_helper_any_more(self):
        """Two copies of the same /proc-only helper is how the macOS gap went
        unnoticed in both places at once."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in ("core/models.py", "routers/upload.py"):
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                self.assertNotIn("def _rss_mb", f.read(), rel)


if __name__ == "__main__":
    unittest.main()
