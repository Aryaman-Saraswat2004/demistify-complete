#!/usr/bin/env python3
"""Deterministic evidence about this repository's health and self-consistency.

What this is
------------
A checker for facts that can actually be checked: does this constant still equal that
one, do the documents referenced by AGENTS.md exist, does the embedder still return 384
dimensions, does FAISS still round-trip a vector. Both humans and coding agents run it
to find out whether documented expectations still match the repository in front of them.

What this is deliberately NOT
-----------------------------
An opinion engine. Nothing here asserts that FAISS is the right store or that ONNX is
the right runtime -- those are decisions with recorded rationale and revisit conditions
(see docs/project/decisions/), and encoding them as test failures would turn a default
into a prohibition. Every check below is objective: an equality, an existence, a shape,
a round trip.

It also cannot prove that a paragraph of prose is true. It narrows the space in which a
reader has to reason; it does not replace the reasoning.

Modes
-----
    python scripts/project_doctor.py            quick   -- offline, seconds
    python scripts/project_doctor.py --json     quick, machine-readable
    python scripts/project_doctor.py --full     adds imports, embedder, FAISS, tests

Quick mode is what runs during ordinary onboarding, so it is held to three rules: no
network, no heavy imports (numpy/onnxruntime/faiss/sklearn are never touched), and no
model download. It reads source with `ast` rather than importing it, which is why it can
compare two modules' constants without paying for either module's dependencies.

Status vocabulary
-----------------
    PASS   checked, and it holds
    WARN   checked, and it is worth knowing, but it is not a failure
    FAIL   checked, and it does not hold
    SKIP   NOT checked -- a dependency, asset or tool was unavailable, and the reason
           is reported. A skip is never reported as a pass; refusing to claim a check
           that did not run is the whole point of having the status.

Two verdicts, not one
---------------------
    no_failures   nothing FAILED
    complete      nothing was SKIPPED -- every check actually ran

They are independent, and a run can be `no_failures` while being incomplete. That is
not a clean bill of health: it means nothing known to be broken was found among the
checks that ran. Both the text and JSON output state them separately, and the text
output lists the skipped checks by name, so a caller cannot report a partial run as a
completed verification.

Exit codes
----------
    0   no FAIL
    1   at least one FAIL
    2   the doctor itself could not run (bad usage, unreadable repository)

The exit code tracks `no_failures` only. WARN and SKIP do not affect it: a missing
optional dependency should not break a caller that only wants to know whether
something is broken. Callers that need "everything was verified" must read
`summary.complete` (or the text verdict) rather than the exit code.

Secrets
-------
This script never reads .env, never prints an environment variable's value, and reports
only the *names* of variables it looks for. Its output is safe to paste into an issue.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"

# Files the knowledge system requires to be present, because AGENTS.md routes a reader
# to each of them. Deliberately NOT called "canonical": only docs/project/ is the
# canonical project-knowledge system, PLAN.md is an explicitly historical record, and
# README/INTERVIEW_PREP serve human audiences. What they share is that a reader is sent
# to them, so a missing one is a FAIL rather than a broken link discovered later.
REQUIRED_KNOWLEDGE_FILES = (
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "PLAN.md",
    "INTERVIEW_PREP.md",
    "docs/project/CURRENT_STATE.md",
    "docs/project/ARCHITECTURE.md",
    "docs/project/KNOWN_ISSUES.md",
    "docs/project/decisions/README.md",
)

# The subset whose prose is maintained by hand; used for the link-resolution check.
PROSE_DOCS = (
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "PLAN.md",
    "INTERVIEW_PREP.md",
    "docs/project/CURRENT_STATE.md",
    "docs/project/ARCHITECTURE.md",
    "docs/project/KNOWN_ISSUES.md",
)

# Tracked configuration templates. These document a contract; they must exist and must
# never carry a live credential. A safe documented default (a localhost URL) is allowed
# and is deliberately present in the frontend template -- see check_service_env_contract.
ENV_TEMPLATES = (".env.example", "frontend_app/.env.local.example")

# A home directory belonging to a specific human, in any of the three shapes this
# project's contributors could produce one.
_PERSONAL_PATH = re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[a-z][A-Za-z0-9._-]*|[A-Z]:\\Users\\[A-Za-z0-9._-]+)")

# Clerk-style identifiers. Real ones go stale and are personal data; nothing tracked
# should embed one -- documentation describes how to obtain it from the live session.
_CLERK_ID = re.compile(r"\buser_[A-Za-z0-9]{20,}\b")

# Placeholder home directories that are obviously not a real person's. Allowed so the
# documentation can show the *shape* of the thing it is telling you not to commit.
_PLACEHOLDER_HOME = re.compile(
    r"(?:/Users/|/home/|[A-Z]:\\Users\\)"
    r"(?:you|user|username|someone|somebody|example|placeholder|<[^>\s]+>)"
    r"(?![A-Za-z0-9._-])",
    re.IGNORECASE,
)

# Extensions never scanned for personal data: binary, or generated content where a
# match would be noise rather than a committed literal.
_UNSCANNED_SUFFIXES = (
    ".ico", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".pdf", ".zip", ".faiss", ".pkl", ".onnx",
    "package-lock.json",
)

# Modules quick mode must never pull in, directly or transitively. Asserted by the
# doctor's own tests: the cost of quick mode drifting upward is that people stop
# running it.
HEAVY_MODULES = ("numpy", "onnxruntime", "faiss", "sklearn", "scipy", "torch",
                 "transformers", "tokenizers", "huggingface_hub", "supabase")


@dataclass
class Check:
    name: str
    status: str
    detail: str
    group: str = "general"


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    started: float = field(default_factory=time.time)

    def add(self, group: str, name: str, status: str, detail: str = "") -> None:
        self.checks.append(Check(name=name, status=status, detail=detail, group=group))

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c.status == status)

    @property
    def ok(self) -> bool:
        """No check FAILED. This is what the exit code reflects."""
        return self.count(FAIL) == 0

    @property
    def complete(self) -> bool:
        """Every check actually ran. Independent of `ok`, and not implied by it.

        "Nothing failed" and "everything was verified" are different claims, and
        conflating them is how a run with six SKIPs gets reported as a clean bill of
        health. A SKIP means a check did not execute -- no model cache, no git, an
        absent dependency -- so its subject is simply unknown.
        """
        return self.count(SKIP) == 0

    def skipped_names(self) -> list[str]:
        return [c.name for c in self.checks if c.status == SKIP]


# --------------------------------------------------------------------------- helpers


def repo_path(*parts: str) -> str:
    return os.path.join(REPO_ROOT, *parts)


def read_text(rel: str) -> str | None:
    """File contents as UTF-8 text, or None if it is missing, unreadable, or binary.

    UnicodeDecodeError returns None rather than raising: the tracked-content scan walks
    every tracked file, and a favicon must be skipped, not crash the run.
    """
    try:
        with open(repo_path(rel), encoding="utf-8") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError):
        return None


def module_constants(rel: str) -> dict[str, object] | None:
    """Top-level literal assignments in a Python file, read without importing it.

    Importing core/models.py to learn EMBEDDING_DIM would cost numpy and the ONNX
    runtime; parsing it costs nothing and cannot execute anything. Only plain literals
    are returned -- a computed value comes back absent rather than guessed at.
    """
    source = read_text(rel)
    if source is None:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    found: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                try:
                    found[target.id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    pass
    return found


def string_list_from_js(source: str, variable: str) -> list[str] | None:
    """Extract a simple array-of-string-literals assigned to `variable` in JS/TS.

    Intentionally narrow: it matches `const name = [ "a", "b" ]` and nothing cleverer.
    A parser for TypeScript is not worth a dependency here, and if the frontend ever
    expresses this list some other way, the right answer is SKIP (this function returns
    None) rather than a confident wrong reading.
    """
    match = re.search(
        r"\b" + re.escape(variable) + r"\s*=\s*\[(.*?)\]", source, re.DOTALL
    )
    if not match:
        return None
    pairs = re.findall(r'"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\'', match.group(1))
    if not pairs:
        return None
    return [double or single for double, single in pairs]


# ---------------------------------------------------------------------- quick checks


def check_repository_shape(report: Report) -> None:
    group = "repository"
    missing = [d for d in REQUIRED_KNOWLEDGE_FILES if not os.path.isfile(repo_path(d))]
    if missing:
        report.add(group, "required project knowledge files exist", FAIL,
                   "missing: " + ", ".join(missing))
    else:
        report.add(group, "required project knowledge files exist", PASS,
                   f"{len(REQUIRED_KNOWLEDGE_FILES)} present")

    absent_templates = [t for t in ENV_TEMPLATES if not os.path.isfile(repo_path(t))]
    if absent_templates:
        report.add(group, "environment templates exist", FAIL,
                   "missing: " + ", ".join(absent_templates))
    else:
        report.add(group, "environment templates exist", PASS, ", ".join(ENV_TEMPLATES))

    expected_layout = ("main.py", "core", "routers", "tests", "requirements.txt")
    absent = [rel for rel in expected_layout if not os.path.exists(repo_path(rel))]
    if absent:
        report.add(group, "project layout", FAIL, "not found: " + ", ".join(absent))
    else:
        report.add(group, "project layout", PASS, ", ".join(expected_layout))


# Directories whose contents are somebody else's: dependencies, virtualenvs and git
# internals routinely ship their own AGENTS.md, and none of it is this project's.
_NOT_OURS = ("node_modules", "venv", ".git", ".next", "__pycache__")


def check_single_agent_entry_point(report: Report) -> None:
    """Exactly one AGENTS.md and one CLAUDE.md, both at the repository root.

    `AGENTS.md` §1 and `CLAUDE.md` both forbid a second project brain, and this
    is the check that makes that enforceable rather than aspirational. The
    threat is not a person deciding to write one -- it is a tool doing it
    unasked. Next 16's `next dev` writes an `AGENTS.md` and a `CLAUDE.md` into
    `frontend_app/` on every start, re-creates them if deleted, and its own
    generated text recommends committing them. The `CLAUDE.md` it writes is the
    single line `@AGENTS.md`, so an agent working in that directory would load
    Next's block *instead of* this project's protocol: precisely the failure the
    rule exists to prevent, arriving without anyone choosing it.

    `frontend_app/next.config.ts` turns the generator off. This check exists
    because that setting is one line in a file nobody reads, and its removal
    would otherwise be silent.
    """
    group = "repository"
    strays = []
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = [d for d in dirnames if d not in _NOT_OURS]
        if os.path.abspath(dirpath) == os.path.abspath(REPO_ROOT):
            continue
        for name in ("AGENTS.md", "CLAUDE.md"):
            if name in filenames:
                strays.append(os.path.relpath(os.path.join(dirpath, name), REPO_ROOT))

    if strays:
        report.add(group, "one agent entry point, at the root", FAIL,
                   "a second project brain exists: " + ", ".join(sorted(strays)))
    else:
        report.add(group, "one agent entry point, at the root", PASS,
                   "AGENTS.md and CLAUDE.md exist only at the repository root")

    config = repo_path(os.path.join("frontend_app", "next.config.ts"))
    try:
        with open(config, encoding="utf-8") as handle:
            source = handle.read()
    except OSError:
        report.add(group, "next dev cannot generate agent files", SKIP,
                   "frontend_app/next.config.ts not readable")
        return
    if re.search(r"agentRules\s*:\s*false", source):
        report.add(group, "next dev cannot generate agent files", PASS,
                   "agentRules: false in frontend_app/next.config.ts")
    else:
        report.add(group, "next dev cannot generate agent files", FAIL,
                   "agentRules is not disabled; `next dev` will write "
                   "frontend_app/AGENTS.md and CLAUDE.md on every start")


def check_adr_links(report: Report) -> None:
    """Every ADR the index links to must exist, and every ADR file must be indexed."""
    group = "repository"
    index = read_text("docs/project/decisions/README.md")
    if index is None:
        report.add(group, "ADR index resolves", FAIL, "docs/project/decisions/README.md unreadable")
        return

    linked = set(re.findall(r"\(([A-Za-z0-9._-]+\.md)\)", index))
    linked.discard("README.md")

    decisions_dir = repo_path("docs/project/decisions")
    try:
        on_disk = {f for f in os.listdir(decisions_dir)
                   if f.endswith(".md") and f != "README.md"}
    except OSError as exc:
        report.add(group, "ADR index resolves", FAIL, f"{type(exc).__name__} reading decisions/")
        return

    dangling = sorted(linked - on_disk)
    unindexed = sorted(on_disk - linked)
    if dangling:
        report.add(group, "ADR index resolves", FAIL, "linked but absent: " + ", ".join(dangling))
    elif unindexed:
        report.add(group, "ADR index resolves", WARN, "present but not indexed: " + ", ".join(unindexed))
    else:
        report.add(group, "ADR index resolves", PASS, f"{len(on_disk)} ADR(s), all indexed")

    # A decision record without a revisit condition reads as a prohibition, which is
    # the one thing this knowledge layer is built to avoid.
    without_trigger = []
    for name in sorted(on_disk):
        body = read_text(f"docs/project/decisions/{name}") or ""
        if "Revisit when" not in body:
            without_trigger.append(name)
    if without_trigger:
        report.add(group, "ADRs carry a revisit trigger", WARN,
                   "no 'Revisit when' section: " + ", ".join(without_trigger))
    elif on_disk:
        report.add(group, "ADRs carry a revisit trigger", PASS, f"{len(on_disk)}/{len(on_disk)}")


def check_internal_doc_links(report: Report) -> None:
    """Relative Markdown links between the hand-maintained prose documents must resolve."""
    group = "repository"
    broken: list[str] = []
    checked = 0
    for rel in PROSE_DOCS + ("docs/project/decisions/README.md",):
        body = read_text(rel)
        if body is None:
            continue
        base = os.path.dirname(repo_path(rel))
        for target in re.findall(r"\]\(([^)#\s]+)\)", body):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            checked += 1
            if not os.path.exists(os.path.normpath(os.path.join(base, target))):
                broken.append(f"{rel} -> {target}")
    if broken:
        report.add(group, "internal doc links resolve", FAIL, "; ".join(broken))
    else:
        report.add(group, "internal doc links resolve", PASS, f"{checked} link(s)")


def scannable_tracked_files() -> tuple[list[str], str] | tuple[None, str]:
    """Tracked text files worth scanning for committed personal data, and how they
    were found.

    Tracked-only, because that is exactly the set that gets published. It also keeps
    the scan away from `venv/`, `node_modules/`, `.next/` and `vectorstore/` without
    needing an ignore list of its own. When git is unavailable the caller reports SKIP
    rather than silently scanning a smaller set and calling it a pass.
    """
    tracked = git_tracked_files()
    if tracked is None:
        return None, "git unavailable"
    files = [f for f in tracked if not f.lower().endswith(_UNSCANNED_SUFFIXES)]
    return files, "git ls-files"


def check_no_personal_data_tracked(report: Report) -> None:
    """No tracked text file may embed a real person's home path or Clerk id.

    This deliberately covers *everything tracked*, not only prose. An earlier version
    scanned the canonical documents alone, which let this repository's own test source
    carry precisely the literals the scan exists to reject -- the tool passed while the
    thing it was checking for sat in the tree. Source and tests are published too.

    Placeholder homes (/Users/you, /home/username, /Users/<name>) are allowed on
    purpose: documentation has to be able to show the shape of the thing it forbids.
    Tests that need a realistic-looking literal build it at runtime from parts rather
    than committing one -- see tests/test_project_doctor.py.

    A matched value is never echoed. Findings name the file and nothing else.
    """
    group = "privacy"
    path_check = "no personal home paths in tracked content"
    id_check = "no hardcoded Clerk ids in tracked content"

    files, how = scannable_tracked_files()
    if files is None:
        # Both names are still reported, as SKIP. A check that vanishes from the
        # output when it cannot run is worse than one that says it did not run:
        # a consumer diffing check sets would see the subject disappear entirely.
        for name in (path_check, id_check):
            report.add(group, name, SKIP,
                       f"{how}; cannot enumerate tracked files, so nothing was verified")
        return

    path_hits: list[str] = []
    id_hits: list[str] = []
    scanned = skipped = 0
    for rel in files:
        body = read_text(rel)
        if body is None:                      # unreadable or not valid UTF-8
            skipped += 1
            continue
        scanned += 1
        # Blank the placeholders first so an allowed example cannot trip the rule.
        probe = _PLACEHOLDER_HOME.sub("", body)
        if _PERSONAL_PATH.search(probe):
            path_hits.append(rel)
        if _CLERK_ID.search(body):
            id_hits.append(rel)

    scope = f"{scanned} tracked text file(s) via {how}" + (
        f", {skipped} skipped as binary/undecodable" if skipped else "")

    if path_hits:
        report.add(group, path_check, FAIL,
                   f"in: {', '.join(path_hits)} [values withheld]")
    else:
        report.add(group, path_check, PASS, scope)

    if id_hits:
        report.add(group, id_check, FAIL,
                   f"in: {', '.join(id_hits)} [values withheld]")
    else:
        report.add(group, id_check, PASS, scope)


def check_secrets_not_tracked(report: Report) -> None:
    group = "privacy"
    gitignore = read_text(".gitignore") or ""
    required = (".env", "vectorstore/", "*.pkl", "venv/", "node_modules/")
    absent = [pattern for pattern in required if pattern not in gitignore]
    if absent:
        report.add(group, ".gitignore covers secrets and generated state", FAIL,
                   "missing pattern(s): " + ", ".join(absent))
    else:
        report.add(group, ".gitignore covers secrets and generated state", PASS,
                   ", ".join(required))

    tracked = git_tracked_files()
    if tracked is None:
        report.add(group, "no secret files tracked by git", SKIP, "git not available here")
        return
    offenders = [f for f in tracked
                 if f == ".env" or f.endswith("/.env") or f.endswith(".env.local")
                 or f.endswith(".pkl")]
    if offenders:
        report.add(group, "no secret files tracked by git", FAIL, ", ".join(offenders))
    else:
        report.add(group, "no secret files tracked by git", PASS,
                   f"{len(tracked)} tracked file(s), none are .env/.pkl")


def git_tracked_files() -> list[str] | None:
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [line for line in out.stdout.splitlines() if line]


def check_python_syntax(report: Report) -> None:
    """Every tracked .py file must parse. Cheap, and catches a truncated write."""
    group = "code"
    tracked = git_tracked_files()
    if tracked is None:
        files = []
        for base, dirs, names in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs
                       if d not in {"venv", "node_modules", "__pycache__", ".git",
                                    ".next", "vectorstore"}]
            files += [os.path.relpath(os.path.join(base, n), REPO_ROOT)
                      for n in names if n.endswith(".py")]
    else:
        files = [f for f in tracked if f.endswith(".py")]

    bad: list[str] = []
    for rel in files:
        source = read_text(rel)
        if source is None:
            bad.append(f"{rel} (unreadable)")
            continue
        try:
            ast.parse(source, filename=rel)
        except SyntaxError as exc:
            bad.append(f"{rel}:{exc.lineno}")
    if bad:
        report.add(group, "python files parse", FAIL, ", ".join(bad))
    else:
        report.add(group, "python files parse", PASS, f"{len(files)} file(s)")


def check_dependencies_pinned(report: Report) -> None:
    """Every requirement pinned with '=='. A documented hard rule with a real history."""
    group = "code"
    body = read_text("requirements.txt")
    if body is None:
        report.add(group, "dependencies pinned", FAIL, "requirements.txt unreadable")
        return
    unpinned: list[str] = []
    total = 0
    for line in body.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        total += 1
        if "==" not in line:
            unpinned.append(line)
    if unpinned:
        report.add(group, "dependencies pinned", FAIL, "unpinned: " + ", ".join(unpinned))
    else:
        report.add(group, "dependencies pinned", PASS, f"{total} requirement(s), all ==")


def check_constant_agreement(report: Report) -> None:
    """core/token_budget duplicates the model window on purpose. Verify the pair.

    The duplication exists so token_budget stays importable without numpy or the ONNX
    runtime. If the two ever drift, chunks are checked against the wrong number and the
    silent truncation the whole stage exists to prevent comes back. See ADR-003.
    """
    group = "consistency"
    models = module_constants("core/models.py")
    budget = module_constants("core/token_budget.py")
    if models is None or budget is None:
        report.add(group, "model window constants agree", SKIP,
                   "could not parse core/models.py or core/token_budget.py")
        return

    window = models.get("MAX_SEQUENCE_LENGTH")
    mirrored = budget.get("MODEL_CONTEXT_TOKENS")
    if window is None or mirrored is None:
        report.add(group, "model window constants agree", SKIP,
                   "one of MAX_SEQUENCE_LENGTH / MODEL_CONTEXT_TOKENS is not a literal")
    elif window != mirrored:
        report.add(group, "model window constants agree", FAIL,
                   f"core/models.MAX_SEQUENCE_LENGTH={window} but "
                   f"core/token_budget.MODEL_CONTEXT_TOKENS={mirrored}")
    else:
        report.add(group, "model window constants agree", PASS, f"both {window}")

    dim = models.get("EMBEDDING_DIM")
    if isinstance(dim, int):
        report.add(group, "embedding dimension declared", PASS, f"EMBEDDING_DIM={dim}")
    else:
        report.add(group, "embedding dimension declared", WARN,
                   "EMBEDDING_DIM is not a plain literal in core/models.py")


def check_example_queries_in_sync(report: Report) -> None:
    """Startup pre-embeds retriever.EXAMPLE_QUERIES; the UI offers its own list.

    Drift degrades to 'no prewarm', never to a wrong answer -- so this is a WARN, not a
    FAIL. It is checked because the coupling is documented, invisible to any compiler,
    and exactly the kind of thing that rots quietly.
    """
    group = "consistency"
    backend = module_constants("core/retriever.py")
    frontend_source = read_text("frontend_app/src/components/QueryInterface.tsx")
    if backend is None or frontend_source is None:
        report.add(group, "example queries in sync", SKIP, "source file unreadable")
        return

    backend_list = backend.get("EXAMPLE_QUERIES")
    frontend_list = string_list_from_js(frontend_source, "exampleQueries")
    if not isinstance(backend_list, list) or frontend_list is None:
        report.add(group, "example queries in sync", SKIP,
                   "could not extract one of the two lists")
        return

    if list(backend_list) == list(frontend_list):
        report.add(group, "example queries in sync", PASS,
                   f"{len(backend_list)} quer(y/ies) match the UI")
    else:
        only_back = [q for q in backend_list if q not in frontend_list]
        only_front = [q for q in frontend_list if q not in backend_list]
        report.add(group, "example queries in sync", WARN,
                   f"{len(only_back)} only in retriever, {len(only_front)} only in UI "
                   "(startup prewarm will miss them)")


def check_python_version_floor(report: Report) -> None:
    """The interpreter must satisfy what requirements.txt actually needs.

    scipy==1.17.0 requires >=3.11, while rebuild-index.command's probe accepts 3.10.
    Reported rather than fixed here -- see docs/project/KNOWN_ISSUES.md #9.
    """
    group = "environment"
    required = (3, 11)
    current = sys.version_info[:2]
    if current >= required:
        report.add(group, "python version supports requirements.txt", PASS,
                   f"running {current[0]}.{current[1]}, need >= {required[0]}.{required[1]}")
    else:
        report.add(group, "python version supports requirements.txt", WARN,
                   f"running {current[0]}.{current[1]}; scipy==1.17.0 needs "
                   f">= {required[0]}.{required[1]} — pip install will fail")

    script = read_text("rebuild-index.command") or ""
    if '"$V" -ge 310' in script:
        report.add(group, "startup script version gate matches requirements", WARN,
                   "rebuild-index.command accepts Python 3.10, but requirements.txt "
                   "needs >= 3.11 (KNOWN_ISSUES.md #9)")
    elif script:
        report.add(group, "startup script version gate matches requirements", PASS,
                   "rebuild-index.command does not accept 3.10")


def check_test_suite_present(report: Report) -> None:
    """Count tests without running them. Quick mode must stay quick."""
    group = "tests"
    tests_dir = repo_path("tests")
    if not os.path.isdir(tests_dir):
        report.add(group, "test suite present", FAIL, "tests/ not found")
        return
    files = sorted(f for f in os.listdir(tests_dir)
                   if f.startswith("test_") and f.endswith(".py"))
    total = 0
    for name in files:
        source = read_text(f"tests/{name}") or ""
        total += len(re.findall(r"^\s+def test_", source, re.MULTILINE))
    if not files:
        report.add(group, "test suite present", FAIL, "no test_*.py in tests/")
    else:
        report.add(group, "test suite present", PASS,
                   f"{len(files)} file(s), {total} test method(s) "
                   "(run: python -m unittest discover -s tests)")


def check_service_env_contract(report: Report) -> None:
    """The *core service* environment contract is documented, and no template leaks one.

    Scope is deliberately narrow and the name says so. This checks the variables that
    connect the app to an external service or another origin -- the ones whose absence
    changes what the app can do. It does NOT enumerate every `os.getenv` call: the
    performance and limit overrides (ONNX_THREADS, MAX_BATCH_TOKENS, MAX_CHUNK_TOKENS,
    MAX_UPLOAD_MB, MAX_CHUNKS_PER_UPLOAD, MAX_ZIP_*) all have working defaults, are
    documented in CURRENT_STATE.md and at their definitions, and turning this into a
    complete configuration registry would be a maintenance burden with no failure mode
    behind it.

    Names only. No value is ever read from a live .env or printed.
    """
    group = "environment"
    contracts = (
        (".env.example", {"SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY",
                          "OPENROUTER_API_KEY", "ALLOWED_ORIGINS"}, "backend"),
        ("frontend_app/.env.local.example", {"NEXT_PUBLIC_BACKEND_URL",
                                             "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY",
                                             "CLERK_SECRET_KEY"}, "frontend"),
    )
    for rel, expected, side in contracts:
        example = read_text(rel)
        if example is None:
            report.add(group, f"{side} service env contract documented", FAIL,
                       f"{rel} missing")
            continue
        documented = set(re.findall(r"^([A-Z][A-Z0-9_]*)=", example, re.MULTILINE))
        missing = sorted(expected - documented)
        if missing:
            report.add(group, f"{side} service env contract documented", WARN,
                       f"{rel} does not list: " + ", ".join(missing))
        else:
            report.add(group, f"{side} service env contract documented", PASS,
                       f"{rel}: {len(documented)} variable name(s)")

    # A template carrying an *assigned credential* is a leak waiting to happen. Not
    # every assigned value is one: a safe documented default is the template doing its
    # job. The allowance below is deliberately narrow -- a localhost URL, nothing else.
    with_values: list[str] = []
    for rel in ENV_TEMPLATES:
        body = read_text(rel)
        if body is None:
            continue
        for line in body.splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            # A localhost default is a documented default, not a credential.
            if value.strip() and not value.strip().startswith("http://localhost"):
                with_values.append(f"{rel}:{key}")
    if with_values:
        report.add(group, "env templates carry no credentials", FAIL,
                   "assigned: " + ", ".join(with_values) + " [values withheld]")
    else:
        report.add(group, "env templates carry no credentials", PASS,
                   f"{len(ENV_TEMPLATES)} template(s), no credential values")


QUICK_CHECKS: tuple[Callable[[Report], None], ...] = (
    check_repository_shape,
    check_single_agent_entry_point,
    check_adr_links,
    check_internal_doc_links,
    check_no_personal_data_tracked,
    check_secrets_not_tracked,
    check_python_syntax,
    check_dependencies_pinned,
    check_constant_agreement,
    check_example_queries_in_sync,
    check_python_version_floor,
    check_test_suite_present,
    check_service_env_contract,
)


# ----------------------------------------------------------------------- full checks


def check_backend_imports(report: Report) -> None:
    group = "runtime"
    sys.path.insert(0, REPO_ROOT)
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    modules = ("core.telemetry", "core.token_budget", "core.models", "core.embedding",
               "core.retriever", "core.clustering", "core.graph_builder",
               "core.classifier", "core.explainer", "routers.upload", "routers.query")
    failed: list[str] = []
    for name in modules:
        try:
            __import__(name)
        except Exception as exc:  # noqa: BLE001 - the type is the diagnosis
            failed.append(f"{name}: {type(exc).__name__}")
    if failed:
        report.add(group, "backend modules import", FAIL, "; ".join(failed))
    else:
        report.add(group, "backend modules import", PASS, f"{len(modules)} module(s)")


def check_http_surface(report: Report) -> None:
    """Read the endpoint set off the generated OpenAPI schema, not off the docs."""
    group = "runtime"
    expected = {"/", "/keep-alive", "/file-summary", "/upload", "/upload-text",
                "/refresh-index", "/graph-data", "/concept-summary"}
    try:
        sys.path.insert(0, REPO_ROOT)
        import main  # noqa: PLC0415

        actual = set(main.app.openapi()["paths"])
    except Exception as exc:  # noqa: BLE001
        report.add(group, "documented HTTP endpoints exist", SKIP,
                   f"could not build the app ({type(exc).__name__})")
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        report.add(group, "documented HTTP endpoints exist", FAIL,
                   "documented but absent: " + ", ".join(missing))
    elif extra:
        report.add(group, "documented HTTP endpoints exist", WARN,
                   "present but undocumented: " + ", ".join(extra))
    else:
        report.add(group, "documented HTTP endpoints exist", PASS,
                   f"{len(expected)} endpoint(s)")


def check_embedder(report: Report) -> None:
    """The documented contract: (n, 384) float32, unit-normalized."""
    group = "runtime"
    try:
        sys.path.insert(0, REPO_ROOT)
        import numpy as np  # noqa: PLC0415

        from core.models import EMBEDDING_DIM, get_embedder  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        report.add(group, "embedder produces the documented vectors", SKIP,
                   f"dependencies unavailable ({type(exc).__name__})")
        return

    try:
        vectors = get_embedder().encode(["a short sentence", "another one"])
    except Exception as exc:  # noqa: BLE001
        report.add(group, "embedder produces the documented vectors", SKIP,
                   f"model asset unavailable ({type(exc).__name__}) — needs the "
                   "HuggingFace cache or network")
        return

    problems: list[str] = []
    if vectors.shape != (2, EMBEDDING_DIM):
        problems.append(f"shape {vectors.shape}, expected (2, {EMBEDDING_DIM})")
    if vectors.dtype != np.float32:
        problems.append(f"dtype {vectors.dtype}, expected float32")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        problems.append(f"norms {np.round(norms, 4).tolist()}, expected unit length")
    if problems:
        report.add(group, "embedder produces the documented vectors", FAIL,
                   "; ".join(problems))
    else:
        report.add(group, "embedder produces the documented vectors", PASS,
                   f"(2, {EMBEDDING_DIM}) float32, unit-normalized")


def check_faiss_roundtrip(report: Report) -> None:
    """IndexFlatIP must add, search and reconstruct. Objective, not architectural."""
    group = "runtime"
    try:
        import faiss  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        sys.path.insert(0, REPO_ROOT)
        from core.models import EMBEDDING_DIM  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        report.add(group, "FAISS index round-trips", SKIP,
                   f"faiss/numpy unavailable ({type(exc).__name__})")
        return

    try:
        rng = np.random.default_rng(0)
        vectors = rng.standard_normal((8, EMBEDDING_DIM)).astype("float32")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        index.add(vectors)
        scores, ids = index.search(vectors[:1], 3)
        restored = index.reconstruct(0)
    except Exception as exc:  # noqa: BLE001
        report.add(group, "FAISS index round-trips", FAIL,
                   f"{type(exc).__name__}: {exc}")
        return

    problems: list[str] = []
    if index.ntotal != 8:
        problems.append(f"ntotal {index.ntotal}, expected 8")
    if int(ids[0][0]) != 0 or abs(float(scores[0][0]) - 1.0) > 1e-4:
        problems.append("nearest neighbour of a vector is not itself at similarity 1.0")
    if not np.allclose(restored, vectors[0], atol=1e-5):
        problems.append("reconstruct(0) does not match the stored vector")
    if problems:
        report.add(group, "FAISS index round-trips", FAIL, "; ".join(problems))
    else:
        report.add(group, "FAISS index round-trips", PASS,
                   f"add/search/reconstruct over {EMBEDDING_DIM}-d cosine index")


def check_token_budget_postcondition(report: Report) -> None:
    """The ADR-003 guarantee, checked with the real tokenizer or not at all."""
    group = "runtime"
    try:
        sys.path.insert(0, REPO_ROOT)
        from core.token_budget import (  # noqa: PLC0415
            MODEL_CONTEXT_TOKENS,
            count_tokens,
            split_to_token_budget,
        )
    except Exception as exc:  # noqa: BLE001
        report.add(group, "no chunk exceeds the model window", SKIP,
                   f"core.token_budget unavailable ({type(exc).__name__})")
        return

    try:
        count_tokens("probe")
    except Exception as exc:  # noqa: BLE001
        report.add(group, "no chunk exceeds the model window", SKIP,
                   f"embedding tokenizer unavailable ({type(exc).__name__}) — this is "
                   "the documented fail-closed path, not a failure")
        return

    text = ("def handler(request):\n    return process(request)\n\n" * 400)
    pieces = split_to_token_budget(text)
    oversized = [n for n in (count_tokens(p) for p in pieces) if n > MODEL_CONTEXT_TOKENS]
    if oversized:
        report.add(group, "no chunk exceeds the model window", FAIL,
                   f"{len(oversized)} of {len(pieces)} piece(s) over "
                   f"{MODEL_CONTEXT_TOKENS} tokens")
    else:
        report.add(group, "no chunk exceeds the model window", PASS,
                   f"{len(pieces)} piece(s), all <= {MODEL_CONTEXT_TOKENS} tokens")


def check_unit_tests(report: Report) -> None:
    group = "tests"
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        report.add(group, "unit tests pass", SKIP, f"could not run ({type(exc).__name__})")
        return

    tail = (completed.stderr or completed.stdout).strip().splitlines()
    ran = next((line for line in reversed(tail) if line.startswith("Ran ")), "")
    if completed.returncode == 0:
        report.add(group, "unit tests pass", PASS, ran or "OK")
    else:
        summary = next((line for line in reversed(tail)
                        if line.startswith(("FAILED", "ERROR"))), "non-zero exit")
        report.add(group, "unit tests pass", FAIL, f"{ran} {summary}".strip())


FULL_CHECKS: tuple[Callable[[Report], None], ...] = (
    check_backend_imports,
    check_http_surface,
    check_embedder,
    check_faiss_roundtrip,
    check_token_budget_postcondition,
    check_unit_tests,
)


# ------------------------------------------------------------------------ presenting


_SYMBOL = {PASS: "PASS", WARN: "WARN", FAIL: "FAIL", SKIP: "SKIP"}


def render_text(report: Report, full: bool) -> str:
    lines = [
        "Demistify project doctor",
        f"  repository : {REPO_ROOT}",
        f"  mode       : {'full' if full else 'quick'}",
        "",
    ]
    for group in dict.fromkeys(c.group for c in report.checks):
        lines.append(f"[{group}]")
        for check in (c for c in report.checks if c.group == group):
            lines.append(f"  {_SYMBOL[check.status]}  {check.name}")
            if check.detail:
                lines.append(f"        {check.detail}")
        lines.append("")

    lines.append(
        f"{report.count(PASS)} passed, {report.count(WARN)} warning(s), "
        f"{report.count(FAIL)} failure(s), {report.count(SKIP)} skipped "
        f"in {time.time() - report.started:.1f}s"
    )
    if not full:
        lines.append("Quick mode. Run with --full for imports, embedder, FAISS and tests.")

    # Two separate verdicts, printed separately, because they answer different
    # questions and only one of them is what the exit code carries.
    lines.append("")
    lines.append(f"  no failures : {'YES' if report.ok else 'NO'}"
                 + ("" if report.ok else "  — see the FAIL lines above"))
    lines.append(f"  complete    : {'YES' if report.complete else 'NO'}"
                 + ("" if report.complete
                    else f"  — {report.count(SKIP)} check(s) did not run"))
    if not report.complete:
        lines.append("")
        lines.append("VERIFICATION INCOMPLETE. A SKIP means the check did not execute, so its")
        lines.append("subject is unverified — not verified-and-fine. Do not report this run as")
        lines.append("a completed verification. Skipped:")
        for name in report.skipped_names():
            lines.append(f"  - {name}")
    return "\n".join(lines)


def render_json(report: Report, full: bool) -> str:
    return json.dumps(
        {
            "tool": "project_doctor",
            "version": 2,
            "repository_root": REPO_ROOT,
            "mode": "full" if full else "quick",
            "elapsed_seconds": round(time.time() - report.started, 3),
            "summary": {
                "pass": report.count(PASS),
                "warn": report.count(WARN),
                "fail": report.count(FAIL),
                "skip": report.count(SKIP),
                # Two independent verdicts. `ok` is what the exit code reflects.
                # `complete` says whether every check actually ran; a run can be
                # ok and incomplete at the same time, and that is not a clean bill
                # of health.
                "ok": report.ok,
                "no_failures": report.ok,
                "complete": report.complete,
                "skipped_checks": report.skipped_names(),
            },
            "checks": [
                {"group": c.group, "name": c.name, "status": c.status, "detail": c.detail}
                for c in report.checks
            ],
        },
        indent=2,
    )


def run(full: bool = False) -> Report:
    report = Report()
    for check in QUICK_CHECKS:
        try:
            check(report)
        except Exception as exc:  # noqa: BLE001
            report.add("doctor", check.__name__, FAIL,
                       f"check raised {type(exc).__name__}: {exc}")
    if full:
        for check in FULL_CHECKS:
            try:
                check(report)
            except Exception as exc:  # noqa: BLE001
                report.add("doctor", check.__name__, FAIL,
                           f"check raised {type(exc).__name__}: {exc}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="project_doctor",
        description="Deterministic health and self-consistency checks for Demistify.",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--full", action="store_true",
                        help="also import the backend, exercise the embedder and FAISS, "
                             "and run the unit tests")
    args = parser.parse_args(argv)

    if not os.path.isdir(repo_path("core")):
        sys.stderr.write(f"project_doctor: {REPO_ROOT} does not look like the repository\n")
        return 2

    report = run(full=args.full)
    output = render_json(report, args.full) if args.json else render_text(report, args.full)
    print(output)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
