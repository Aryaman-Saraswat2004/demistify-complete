#!/usr/bin/env python3
"""Read-only pre-interview readiness check for Demistify.

This module INSPECTS and REPORTS. It never repairs.

That restriction is the whole design, not a limitation of it. The moment
before a live demo is the worst possible time to install a package, re-resolve
a lockfile or rebuild an index: each of those needs the network, each can take
minutes, and each can *change* an environment that was working. This project
has already paid for that lesson once -- `start-backend.command` carries the
long version -- and the same reasoning applies with more force here, because
this is the check a person runs precisely when they are nervous and short of
time.

So every function below is a question, never an instruction. Nothing here
writes to the repository, installs anything, upgrades anything, rebuilds an
index or touches configuration. `tests/test_readiness_check.py` asserts that
as a property of the module rather than trusting this docstring.

Secrets are handled the same way. Configuration is checked for the *presence*
of a variable name and whether it has a non-empty value. The value itself is
never read into a report, never logged and never returned, so this output is
safe to paste into a bug report or hand to a reviewer. The same rule governs the
prepared-state checks: per-user index directories are Clerk user ids, so they are
counted and never named.

One limit worth stating plainly, because it is the boundary of what this file
can honestly claim. `check_prepared_index` proves that prepared local state
*exists on this machine*. It cannot prove that the Clerk account signed into the
browser is the same user whose index that is -- and it deliberately will not try,
because answering that would mean recording or printing a Clerk id, which is the
one thing these checks are built not to do. A mismatch there produces a silent
empty state in the app rather than an error, which is a failure this project has
hit before.

So the human routine has to close that gap, and START_HERE.md says so: after
signing in, confirm the expected prepared state is actually visible in the app
before the interview starts. A green readiness check is a necessary condition,
not the whole of it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from typing import Callable

OK = "OK"
WARN = "WARN"
FAIL = "FAIL"

BACKEND_PORT = 8000
FRONTEND_PORT = 3000

# How a listening port is identified as *ours* rather than something else that
# happens to be on the same number. Both are positive identifications from the
# service's own response, not inferences from the port number -- the whole
# point is to tell "my backend is already up" apart from "something unrelated
# owns 8000", and only the response body can do that.
BACKEND_MARKER = "Demistify Backend"     # main.py's `/` returns this in JSON
FRONTEND_MARKER = "Demistify"            # layout.tsx sets <title>Demistify</title>

MODEL_REPO_DIR = "models--qdrant--bge-small-en-v1.5-onnx-q"
MODEL_FILES = ("model_optimized.onnx", "tokenizer.json")

# A per-user index is this pair, and nothing here opens either of them. Existence
# and a non-zero size answer "has an index been built here?" without loading FAISS
# or unpickling metadata -- see check_prepared_index.
INDEX_FILES = ("index.faiss", "meta.pkl")
EXPLANATION_CACHE = os.path.join("vectorstore", "explanations.json")

MIN_PYTHON = (3, 11)

# Present-and-non-empty is required for the demo to work end to end.
REQUIRED_BACKEND_ENV = ("OPENROUTER_API_KEY",)
REQUIRED_FRONTEND_ENV = (
    "NEXT_PUBLIC_BACKEND_URL",
    "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY",
    "CLERK_SECRET_KEY",
)

# Warnings the project has looked at and accepted. Listing them here means a
# *new* warning stands out instead of being lost among familiar ones.
ACCEPTED_DOCTOR_WARNINGS = (
    "startup script version gate matches requirements",
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEMO_MANIFEST = os.path.join(REPO_ROOT, "scripts", "demo_manifest.json")


@dataclass
class Check:
    name: str
    status: str
    detail: str


# --------------------------------------------------------------------------
# layout / git
# --------------------------------------------------------------------------

EXPECTED_LAYOUT = (
    "main.py",
    "requirements.txt",
    "start-backend.command",
    "start-frontend.command",
    "scripts/project_doctor.py",
    "scripts/control_center.sh",
    "core/models.py",
    "frontend_app/package.json",
    "START_HERE.md",
    "INTERVIEW_PREP.md",
    "docs/project/ARCHITECTURE.md",
)


def check_layout(root: str = REPO_ROOT) -> Check:
    missing = [p for p in EXPECTED_LAYOUT if not os.path.exists(os.path.join(root, p))]
    if missing:
        return Check("project layout", FAIL,
                     f"{len(missing)} expected path(s) missing: {', '.join(sorted(missing))}")
    return Check("project layout", OK, f"{len(EXPECTED_LAYOUT)} expected path(s) present")


def _git(root: str, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ("git", "-C", root) + args,
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def check_git(root: str = REPO_ROOT) -> Check:
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if branch is None:
        return Check("git", WARN, "not a git repository, or git unavailable")
    head = (_git(root, "rev-parse", "--short", "HEAD") or "?")
    dirty = _git(root, "status", "--porcelain")
    n = len([line for line in (dirty or "").splitlines() if line.strip()])
    if n:
        return Check("git", WARN, f"on {branch} at {head}, {n} uncommitted change(s)")
    return Check("git", OK, f"on {branch} at {head}, working tree clean")


# --------------------------------------------------------------------------
# environments
# --------------------------------------------------------------------------

def check_python(root: str = REPO_ROOT) -> Check:
    """Version of the interpreter inside the project venv, not the one running
    this script -- they are allowed to differ, and the venv's is the one that
    will actually serve the demo."""
    py = os.path.join(root, "venv", "bin", "python")
    if not os.path.exists(py):
        return Check("python version", FAIL, "no venv interpreter to check")
    try:
        out = subprocess.run(
            [py, "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return Check("python version", FAIL, f"venv interpreter would not run: {type(e).__name__}")
    if out.returncode != 0:
        return Check("python version", FAIL, "venv interpreter would not run")
    raw = out.stdout.strip()
    parts = tuple(int(x) for x in raw.split(".")[:2]) if re.match(r"^\d+\.\d+", raw) else (0, 0)
    if parts < MIN_PYTHON:
        return Check("python version", FAIL,
                     f"venv is {raw}, requirements.txt needs >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}")
    return Check("python version", OK, f"venv python {raw}")


def check_venv(root: str = REPO_ROOT) -> Check:
    """Import the native dependencies rather than looking for their files.

    Same reasoning as `start-backend.command`: a venv can have every path and
    every `.so` in place and still fail at dlopen time, and only an import
    exercises that loader. Importing is read-only.
    """
    py = os.path.join(root, "venv", "bin", "python")
    if not os.path.exists(py):
        return Check("python environment", FAIL,
                     "venv missing -- see START_HERE.md 'First-time setup'")
    probe = (
        "import sys\n"
        "bad=[]\n"
        "for m in ('fastapi','uvicorn','onnxruntime','faiss','numpy','sklearn'):\n"
        "    try: __import__(m)\n"
        "    except Exception as e: bad.append('%s (%s)' % (m, type(e).__name__))\n"
        "print(','.join(bad))\n"
    )
    try:
        out = subprocess.run([py, "-c", probe], capture_output=True, text=True,
                             timeout=180, cwd=root)
    except (OSError, subprocess.SubprocessError) as e:
        return Check("python environment", FAIL, f"import probe failed: {type(e).__name__}")
    if out.returncode != 0:
        return Check("python environment", FAIL, "import probe did not complete")
    broken = [b for b in out.stdout.strip().split(",") if b]
    if broken:
        return Check("python environment", FAIL,
                     f"installed but not loadable on this machine: {', '.join(broken)}")
    return Check("python environment", OK, "6 native dependencies import cleanly")


def check_node_modules(root: str = REPO_ROOT) -> Check:
    nm = os.path.join(root, "frontend_app", "node_modules")
    if not os.path.isdir(nm):
        return Check("frontend dependencies", FAIL,
                     "frontend_app/node_modules missing -- see START_HERE.md 'First-time setup'")
    if not os.path.isdir(os.path.join(nm, "next")):
        return Check("frontend dependencies", FAIL,
                     "node_modules present but 'next' is not installed")
    return Check("frontend dependencies", OK, "node_modules present, next installed")


# --------------------------------------------------------------------------
# configuration -- names and presence only, never values
# --------------------------------------------------------------------------

def _env_names_with_values(path: str) -> dict[str, bool]:
    """Map variable name -> has a non-empty value.

    The value is compared against the empty string and then discarded. It is
    never stored, returned or logged, so no caller of this function can leak a
    credential even by accident.
    """
    found: dict[str, bool] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, _, value = line.partition("=")
                name = name.strip()
                if name:
                    found[name] = bool(value.strip())
    except OSError:
        return {}
    return found


def _check_env_file(label: str, path: str, required: tuple[str, ...]) -> Check:
    if not os.path.isfile(path):
        return Check(label, FAIL, f"{os.path.basename(path)} not found")
    present = _env_names_with_values(path)
    missing = [n for n in required if n not in present]
    empty = [n for n in required if n in present and not present[n]]
    if missing:
        return Check(label, FAIL, f"missing variable(s): {', '.join(missing)}")
    if empty:
        return Check(label, FAIL, f"variable(s) present but empty: {', '.join(empty)}")
    return Check(label, OK, f"{len(required)} required variable(s) set")


def check_backend_config(root: str = REPO_ROOT) -> Check:
    return _check_env_file("backend configuration",
                           os.path.join(root, ".env"), REQUIRED_BACKEND_ENV)


def check_frontend_config(root: str = REPO_ROOT) -> Check:
    return _check_env_file("frontend configuration",
                           os.path.join(root, "frontend_app", ".env.local"),
                           REQUIRED_FRONTEND_ENV)


# --------------------------------------------------------------------------
# model cache
# --------------------------------------------------------------------------

def _hf_cache_root() -> str:
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(var):
            return os.environ[var]
    home = os.environ.get("HF_HOME")
    if home:
        return os.path.join(home, "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def check_model_cache() -> Check:
    """Is the embedding model already on disk?

    It matters more than it looks. If the cache is cold, the first upload of
    the demo goes to huggingface.co to fetch the model -- so a demo that would
    otherwise be entirely local suddenly depends on someone else's uptime and
    on the room's wifi.
    """
    repo_dir = os.path.join(_hf_cache_root(), MODEL_REPO_DIR)
    if not os.path.isdir(repo_dir):
        return Check("embedding model cache", WARN,
                     "model not cached locally; first index will download it "
                     "(needs network)")
    snapshots = os.path.join(repo_dir, "snapshots")
    if os.path.isdir(snapshots):
        for snap in sorted(os.listdir(snapshots)):
            here = os.path.join(snapshots, snap)
            if all(os.path.exists(os.path.join(here, f)) for f in MODEL_FILES):
                return Check("embedding model cache", OK,
                             "BGE-small ONNX model and tokenizer cached locally")
    return Check("embedding model cache", WARN,
                 "cache directory exists but is incomplete; first index may download")


# --------------------------------------------------------------------------
# demo corpus
# --------------------------------------------------------------------------

def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_demo_corpus(root: str = REPO_ROOT, manifest_path: str | None = None) -> Check:
    """Verify the prepared demo archive still hashes to what was recorded.

    A mismatch is reported, never corrected. If the demo corpus has changed,
    that is something to look at deliberately -- not something a pre-flight
    check should quietly paper over minutes before it is used.
    """
    manifest_path = manifest_path or DEMO_MANIFEST
    if not os.path.isfile(manifest_path):
        return Check("demo corpus", WARN, "no demo manifest recorded")
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        entry = manifest["demo_zip"]
        rel, expected = entry["relative_path"], entry["sha256"]
    except (OSError, ValueError, KeyError):
        return Check("demo corpus", WARN, "demo manifest unreadable")

    # Recorded relative to the workspace folder that holds the repository, so
    # the manifest stays portable: no absolute path is ever written down.
    zip_path = os.path.join(os.path.dirname(root), rel)
    if not os.path.isfile(zip_path):
        return Check("demo corpus", FAIL, f"{rel} not found next to the project")
    actual = _sha256(zip_path)
    if actual != expected:
        return Check("demo corpus", FAIL,
                     f"{rel} does not match the recorded SHA-256 "
                     f"(recorded {expected[:12]}…, found {actual[:12]}…)")
    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    return Check("demo corpus", OK, f"{rel} present, SHA-256 matches ({size_mb:.1f} MB)")


# --------------------------------------------------------------------------
# prepared demo state
# --------------------------------------------------------------------------
#
# The interview routine (START_HERE.md, Demo/README.md) is: index the demo corpus
# once beforehand, warm its explanations, and on the day open straight into the
# query screen. Indexing appends with no de-duplication, so uploading the corpus
# again on the day is not a recovery -- it silently doubles every chunk.
#
# That makes "is the local state prepared?" a readiness question, and the checker
# used to answer READY FOR DEMO without asking it. On a fresh candidate, where
# vectorstore/ is deliberately absent, every check passed and the verdict was
# green while the demo could not actually be given as documented.
#
# Both checks below are deliberately shallow. They answer "has preparation
# happened here" from filenames, sizes and one JSON parse; they do not open the
# FAISS index and do not unpickle metadata. Loading either would be slower, would
# import the ML stack into a check that has no other need of it, and would read
# private user content this checker has no business touching.


def _prepared_index_count(root: str) -> int:
    """How many per-user directories hold a non-empty index pair.

    Returns a count and nothing else. The directory names are Clerk user ids on
    a real machine, so they are never returned, printed or logged -- the count is
    the entire answer, and it cannot leak an identifier.
    """
    store = os.path.join(root, "vectorstore")
    if not os.path.isdir(store):
        return 0
    found = 0
    try:
        entries = sorted(os.listdir(store))
    except OSError:
        return 0
    for name in entries:
        user_dir = os.path.join(store, name)
        if not os.path.isdir(user_dir):
            continue
        try:
            if all(os.path.getsize(os.path.join(user_dir, f)) > 0 for f in INDEX_FILES):
                found += 1
        except OSError:
            continue          # missing member, or unreadable: not a prepared index
    return found


def check_prepared_index(root: str = REPO_ROOT) -> Check:
    """Is there a prepared local index to demo from?

    A zero-byte index.faiss counts as absent rather than present: it is what an
    interrupted or failed build leaves behind, and treating it as prepared would
    reintroduce exactly the false green this check exists to remove.
    """
    count = _prepared_index_count(root)
    if count == 0:
        return Check("prepared demo index", FAIL,
                     "no prepared local index detected -- prepare the Demo corpus "
                     "once before the interview (see Demo/README.md)")
    return Check("prepared demo index", OK,
                 f"{count} prepared local index(es) detected")


def check_explanation_cache(root: str = REPO_ROOT) -> Check:
    """Are concept explanations already cached?

    A cold cache is not an error, but it is a slow demo: a fresh explanation is
    an OpenRouter round trip -- measured at ~22s against ~0.02s from cache -- and
    it needs the network to work in the room. Entries are counted; no key, no
    content and no hash is read into the result.
    """
    path = os.path.join(root, EXPLANATION_CACHE)
    if not os.path.isfile(path):
        return Check("explanation cache", FAIL,
                     "no cached explanations -- click through the demo concepts "
                     "once before the interview to warm them")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return Check("explanation cache", FAIL,
                     "explanation cache is unreadable -- warm the demo "
                     "explanations again before the interview")
    if not isinstance(data, dict):
        return Check("explanation cache", FAIL,
                     "explanation cache is not a JSON object -- warm the demo "
                     "explanations again before the interview")
    if not data:
        return Check("explanation cache", FAIL,
                     "explanation cache is empty -- click through the demo "
                     "concepts once before the interview to warm them")
    return Check("explanation cache", OK,
                 f"explanation cache populated ({len(data)} entries)")


# --------------------------------------------------------------------------
# ports and service ownership
# --------------------------------------------------------------------------

def port_is_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.6) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def _http_body(port: int, timeout: float = 4.0) -> str | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=timeout) as r:
            return r.read(65536).decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError):
        return None


def identify_port(port: int, marker: str) -> str:
    """FREE, DEMISTIFY or FOREIGN.

    Ownership is decided by what the service says about itself, never by the
    port number. That distinction is what lets 'Run' safely reuse a backend
    that is already up while refusing to touch someone else's process that
    happens to be on 8000.
    """
    if not port_is_listening(port):
        return "FREE"
    body = _http_body(port)
    if body is not None and marker in body:
        return "DEMISTIFY"
    return "FOREIGN"


def check_ports() -> list[Check]:
    results = []
    for port, marker, label in (
        (BACKEND_PORT, BACKEND_MARKER, "backend port 8000"),
        (FRONTEND_PORT, FRONTEND_MARKER, "frontend port 3000"),
    ):
        state = identify_port(port, marker)
        if state == "FREE":
            results.append(Check(label, OK, "free -- Run Demistify will start it"))
        elif state == "DEMISTIFY":
            results.append(Check(label, OK, "Demistify already running here -- Run will reuse it"))
        else:
            results.append(Check(label, FAIL,
                                 "occupied by an unrelated process; Demistify will not "
                                 "start here and nothing will be terminated"))
    return results


# --------------------------------------------------------------------------
# project doctor
# --------------------------------------------------------------------------

def check_doctor(root: str = REPO_ROOT) -> Check:
    py = os.path.join(root, "venv", "bin", "python")
    if not os.path.exists(py):
        return Check("project doctor", FAIL, "cannot run: venv missing")
    try:
        out = subprocess.run([py, os.path.join("scripts", "project_doctor.py"), "--json"],
                             capture_output=True, text=True, timeout=300, cwd=root)
        data = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return Check("project doctor", FAIL, "doctor did not produce readable output")

    checks = data.get("checks", [])
    failures = [c for c in checks if c.get("status") == "FAIL"]
    warnings = [c for c in checks if c.get("status") == "WARN"]
    unexpected = [c for c in warnings if c.get("name") not in ACCEPTED_DOCTOR_WARNINGS]

    if failures:
        return Check("project doctor", FAIL,
                     f"{len(failures)} failing check(s): "
                     + ", ".join(c.get("name", "?") for c in failures))
    if unexpected:
        return Check("project doctor", WARN,
                     f"{len(unexpected)} unrecognised warning(s): "
                     + ", ".join(c.get("name", "?") for c in unexpected))
    accepted = f", {len(warnings)} accepted warning(s)" if warnings else ""
    return Check("project doctor", OK, f"{len(checks)} checks, no failures{accepted}")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def run_all(root: str = REPO_ROOT) -> list[Check]:
    steps: list[Callable[[], list[Check] | Check]] = [
        lambda: check_layout(root),
        lambda: check_git(root),
        lambda: check_python(root),
        lambda: check_venv(root),
        lambda: check_node_modules(root),
        lambda: check_backend_config(root),
        lambda: check_frontend_config(root),
        check_model_cache,
        lambda: check_demo_corpus(root),
        lambda: check_prepared_index(root),
        lambda: check_explanation_cache(root),
        check_ports,
        lambda: check_doctor(root),
    ]
    results: list[Check] = []
    for step in steps:
        outcome = step()
        results.extend(outcome if isinstance(outcome, list) else [outcome])
    return results


def verdict(results: list[Check]) -> str:
    return "NOT READY" if any(c.status == FAIL for c in results) else "READY FOR DEMO"


_GLYPH = {OK: "  ok  ", WARN: " warn ", FAIL: " FAIL "}


def render(results: list[Check]) -> str:
    width = max(len(c.name) for c in results)
    lines = ["", "  Demistify — pre-interview readiness check", ""]
    for c in results:
        lines.append(f"  [{_GLYPH[c.status]}] {c.name.ljust(width)}   {c.detail}")
    final = verdict(results)
    lines += ["", f"  {final}"]
    if final == "NOT READY":
        lines.append("")
        for c in results:
            if c.status == FAIL:
                lines.append(f"    - {c.name}: {c.detail}")
        lines += ["", "  Nothing was changed. This check only reports."]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="readiness_check",
        description="Read-only pre-interview readiness check. Reports; never repairs.",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    results = run_all()
    if args.json:
        print(json.dumps({
            "verdict": verdict(results),
            "checks": [asdict(c) for c in results],
        }, indent=2))
    else:
        print(render(results))
    return 0 if verdict(results) == "READY FOR DEMO" else 1


if __name__ == "__main__":
    sys.exit(main())
