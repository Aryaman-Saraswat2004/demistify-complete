# core/telemetry.py
"""Honest process-memory reporting across the two platforms this app runs on.

Why this exists
---------------
Both `core/models.py` and `routers/upload.py` carried their own `_rss_mb()`
that read `/proc/self/status`. That works on Linux and returns -1 on macOS,
where the project is actually developed -- so every
indexing log line on the owner's machine read `rss=-1 MB`. The instrumentation
that exists specifically to diagnose memory during indexing reported nothing on
the platform where indexing was being investigated.

The subtlety worth being careful about
--------------------------------------
There is no macOS equivalent of VmRSS without a third-party dependency, and
adding psutil to a project whose whole memory strategy is "do not import large
things" would be self-defeating. `resource.getrusage` is in the standard
library and does give a number -- but `ru_maxrss` is the *peak* resident size
since the process started, not the current one. It never goes down.

Those two numbers answer different questions ("how much am I using now" vs
"what was the worst moment"), and labelling one as the other would make the
telemetry actively misleading: a log line reading `rss=1143 MB` after a large
job would suggest a leak that isn't there. So the measurement is returned with
what it actually is, and callers print the label.

`ru_maxrss` units also differ by platform -- bytes on Darwin, kilobytes on
Linux -- which is exactly the kind of detail that turns into a 1024x-wrong
graph. It is only ever read here on Darwin.
"""

from __future__ import annotations

import sys

# What a reading represents, so a caller can never print one as the other.
CURRENT_RSS = "rss"
PEAK_RSS = "peak-rss"
UNAVAILABLE = "unavailable"


def memory_usage() -> tuple[float, str]:
    """Return (megabytes, kind).

    kind is CURRENT_RSS on Linux, PEAK_RSS on macOS, UNAVAILABLE elsewhere
    (in which case the value is -1.0).
    """
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status") as f:
                kb = int(f.read().split("VmRSS:")[1].split()[0])
            return kb / 1024, CURRENT_RSS
        except Exception:
            return -1.0, UNAVAILABLE

    if sys.platform == "darwin":
        try:
            import resource

            # Darwin reports ru_maxrss in bytes. (Linux reports kilobytes --
            # hence never taking this branch there.)
            peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return peak_bytes / (1024 * 1024), PEAK_RSS
        except Exception:
            return -1.0, UNAVAILABLE

    return -1.0, UNAVAILABLE


def memory_note() -> str:
    """A short, self-describing fragment for a log line.

    Returns e.g. "rss=233 MB", "peak-rss=1143 MB", or "memory=unavailable".
    Formatted rather than numeric precisely so the unit and the meaning travel
    together and cannot be reattached to the wrong label downstream.
    """
    value, kind = memory_usage()
    if kind == UNAVAILABLE:
        return "memory=unavailable"
    return f"{kind}={value:.0f} MB"
