import logging
import posixpath
import stat
import zipfile
import os
from PyPDF2 import PdfReader
from io import BytesIO
import markdown
from bs4 import BeautifulSoup
import re
from typing import List
from nltk.tokenize import sent_tokenize
import ast

from core.token_budget import enforce_token_budget

logger = logging.getLogger(__name__)


def _finalize(chunks: List[dict]) -> List[dict]:
    """Last step of every public chunker: enforce the embedding token window.

    Applied here rather than in the upload router so that every caller gets it
    -- the router, `scripts/`, and `rebuild-index.command`, which builds the
    demo index by calling `process_code_zip` directly and would otherwise
    produce an index with the truncation defect still in it.

    See core/token_budget.py for why silent truncation was worth a whole stage.
    """
    chunks, _stats = enforce_token_budget(chunks)
    return chunks


def split_into_chunks(text: str, max_words: int = 75) -> List[str]:
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []

    for sentence in sentences:
        words = sentence.split()
        if sum(len(s.split()) for s in current_chunk) + len(words) > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
        current_chunk.append(sentence)

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def process_plaintext(text: str, source: str):
    return _finalize(_plaintext_chunks(text, source))


def _plaintext_chunks(text: str, source: str):
    all_chunks = []
    paragraphs = re.split(r"\n\s*\n", text.strip())
    chunk_id = 0
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        chunks = split_into_chunks(para)
        for chunk in chunks:
            all_chunks.append({
                "content": chunk,
                "doc_type": "text",
                "source": source,
                "index": chunk_id
            })
            chunk_id += 1
    return all_chunks

def process_pdf(pdf_bytes: bytes, source: str):
    return _finalize(_pdf_chunks(pdf_bytes, source))


def _pdf_chunks(pdf_bytes: bytes, source: str):
    reader = PdfReader(BytesIO(pdf_bytes))
    chunks = []
    chunk_id = 0
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        paragraphs = re.split(r"\n\s*\n", text.strip())
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            sub_chunks = split_into_chunks(para)
            for sub in sub_chunks:
                chunks.append({
                    "content": sub,
                    "doc_type": "pdf",
                    "source": source,
                    "page": i + 1,
                    "index": chunk_id
                })
                chunk_id += 1
    return chunks

def extract_python_chunks(code, file_name, source):
    chunks = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # Skip files with invalid syntax
    except ValueError:
        # ast.parse raises ValueError (not SyntaxError) for a source string
        # containing null bytes -- e.g. a .py file that isn't actually UTF-8
        # text (wrong encoding, or a binary/compiled file misnamed .py).
        # process_code_zip reads every file with errors="ignore", which
        # doesn't strip embedded nulls, so this is a real, reachable input,
        # not a hypothetical: an unhandled ValueError here previously
        # crashed the whole /upload request with a 500 over a single bad
        # file in the zip. Skip it like any other unparseable file instead.
        return []

    lines = code.splitlines()
    chunk_id = 0

    def add_chunk(start_lineno, end_lineno):
        nonlocal chunk_id
        chunk = "\n".join(lines[start_lineno:end_lineno]).strip()
        # See fallback_chunker's note on the floor. A one-line `def __init__:
        # pass` or a bare property stub is not a concept; indexing it adds a
        # vector that matches everything weakly and nothing well.
        if len(chunk) > 120:
            chunks.append({
                "content": chunk,
                "doc_type": "code",
                "source": source,
                "file_name": file_name,
                "index": chunk_id
            })
            chunk_id += 1

    def node_end(node, fallback):
        end_lineno = getattr(node, 'end_lineno', None)
        if end_lineno is None:
            # Estimate end line manually if not available (Python <3.8 fallback)
            end_lineno = max([c.lineno for c in ast.walk(node) if hasattr(c, 'lineno')], default=fallback)
        return end_lineno

    # ast.iter_child_nodes(tree) only reached the module's *direct* children,
    # so a method defined inside a class was never its own chunk -- the whole
    # class collapsed into one blob and individual methods were invisible to
    # retrieval. ast.walk(tree) reaches every nested def: methods, methods of
    # nested classes, and nested/closure functions alike.
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # Chunk the class's own preamble (decorators, base classes,
            # docstring, class-level attributes) on its own, rather than
            # re-emitting the whole class body -- that would just duplicate
            # every method chunk verbatim inside a second, bigger chunk.
            method_starts = [
                child.lineno - 1 for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            preamble_end = min(method_starts) if method_starts else node_end(node, node.lineno - 1)
            add_chunk(node.lineno - 1, preamble_end)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add_chunk(node.lineno - 1, node_end(node, node.lineno - 1))

    return chunks

def extract_js_ts_chunks(code: str, file_name: str, source: str, min_chunk_size: int = 100):
    """
    Extracts classes, functions, and arrow functions from JS/TS code into chunks.
    Small chunks are merged with the previous one until the minimum size is reached.
    """
    chunks = []

    # Regex to detect start of a block
    pattern = re.compile(
        r"""
        (class\s+\w+\s*{) |                       # class MyClass {
        (function\s+\w+\s*\([^)]*\)\s*{) |        # function foo(...) {
        (\w+\s*=\s*\([^)]*\)\s*=>\s*{)            # const foo = (...) => {
        """,
        re.VERBOSE
    )

    def extract_block(start_index):
        """Extracts a block with balanced braces starting at the first '{'."""
        brace_count = 0
        in_string = False
        string_char = ""
        escape = False

        for i in range(start_index, len(code)):
            char = code[i]

            # Handle string literals
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == string_char:
                    in_string = False
            else:
                if char in ("'", '"', "`"):
                    in_string = True
                    string_char = char
                elif char == "{":
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        return code[start_index:i + 1]
        return None  # unbalanced block

    raw_chunks = []
    for match in pattern.finditer(code):
        start = match.start()
        brace_start = code.find("{", start)
        if brace_start != -1:
            block = extract_block(brace_start)
            if block:
                chunk = code[start:brace_start] + block
                chunk = chunk.strip()
                if len(chunk) > 0:
                    raw_chunks.append(chunk)

    # Merge small chunks until they reach the minimum size
    merged_chunks = []
    buffer = ""

    for chunk in raw_chunks:
        if len(buffer) + len(chunk) < min_chunk_size:
            buffer += "\n\n" + chunk if buffer else chunk
        else:
            if buffer:
                merged_chunks.append(buffer.strip())
                buffer = ""
            merged_chunks.append(chunk.strip())

    if buffer:
        merged_chunks.append(buffer.strip())

    # Wrap final chunks in metadata with index
    for idx, c in enumerate(merged_chunks):
        chunks.append({
            "content": c,
            "doc_type": "code",
            "source": source,
            "file_name": file_name,
            "index": idx
        })

    return chunks

# 200 characters, not 20.
#
# A 20-character chunk is a closing brace and an import. It carries no
# retrievable meaning, embeds to a vector near the centroid of everything, and
# costs exactly as much to encode as a real function -- so a low floor bought
# nothing but indexing time and a noisier index. 200 is roughly "a few real
# lines of code", which is the smallest unit a concept label can be drawn from.
def fallback_chunker(code, file_name, source, min_chunk_size=200):
    chunks = []
    lines = code.splitlines()
    buffer = []
    brace_balance = 0
    chunk_id = 0  # to track the index

    def flush_buffer():
        nonlocal buffer, chunk_id
        chunk = "\n".join(buffer).strip()
        if len(chunk) >= min_chunk_size:
            chunks.append({
                "content": chunk,
                "doc_type": "code",
                "source": source,
                "file_name": file_name,
                "index": chunk_id
            })
            chunk_id += 1
        buffer = []

    for line in lines:
        stripped = line.strip()

        # Start a new logical block on function/class/etc. keywords
        if re.match(r"^(public|private|protected|class|interface|enum|def|function|\w+\s*\(.*\)\s*\{?)", stripped):
            if buffer:
                flush_buffer()

        buffer.append(line)

        # Track brace balance
        brace_balance += line.count("{") - line.count("}")

        # If brace-balanced and current buffer is long enough, consider ending block
        if brace_balance == 0 and buffer:
            flush_buffer()

    # Flush remaining buffer
    if buffer:
        flush_buffer()

    return chunks

IGNORED_DIRS = {
    "node_modules", "venv", ".venv", "env", ".git", "dist", "build",
    "out", ".next", "__pycache__", ".idea", ".vscode", "target",
    "vendor", ".cache", "coverage", ".gradle", ".tox", ".pytest_cache", "site-packages"
}

# Ceiling on how many chunks one upload contributes to the index.
#
# This is the difference between an upload that finishes and one that looks
# broken. Nothing capped how many chunks a ZIP could produce, and a real
# project produces a great many: a few-MB archive of source yields on the order
# of 14,000 chunks.
#
# The cap is not a compromise on quality, because those chunks were never all
# useful. Retrieval pulls top_k=15 per query and clusters those; the marginal
# value of the 8,000th near-duplicate boilerplate fragment is zero, while its
# cost in indexing time is identical to that of a real function. A couple of
# thousand well-spread chunks retrieves as well as fourteen thousand.
#
# On the actual target machine (MacBook Air M1, 8 GB) the rate is ~8.6
# chunks/s, so 1,500 chunks is around three minutes -- not the ~20 seconds an
# earlier version of this comment claimed from a "~73 chunks/s" figure that no
# measurement on this hardware supports. The cap therefore matters more than it
# looked, not less. Whether 1,500 is still the right number at the real rate is
# a product decision, not a correctness one; raise MAX_CHUNKS_PER_UPLOAD for a
# deeper index if the wait is acceptable.
MAX_CHUNKS_PER_UPLOAD = int(os.getenv("MAX_CHUNKS_PER_UPLOAD", "1500"))


def cap_chunks(chunks: List[dict], limit: int = MAX_CHUNKS_PER_UPLOAD):
    """Trim to `limit` chunks while keeping every source file represented.

    Returns (chunks, dropped_count).

    Round-robin across files rather than truncating the list. Truncation would
    take the first N chunks in walk order, which is alphabetical by directory
    -- so a large project would be indexed from `api/` to `models/` and simply
    stop, leaving whole areas of the codebase invisible to every query. Taking
    one chunk from each file in turn keeps the map's coverage of the project
    broad, which is the whole point of a concept map; it just samples each file
    less deeply.
    """
    if len(chunks) <= limit:
        return chunks, 0

    by_source: dict = {}
    for c in chunks:
        by_source.setdefault(c.get("source", ""), []).append(c)

    kept: List[dict] = []
    round_index = 0
    while len(kept) < limit:
        added_this_round = False
        for group in by_source.values():
            if round_index < len(group):
                kept.append(group[round_index])
                added_this_round = True
                if len(kept) >= limit:
                    break
        if not added_this_round:
            break
        round_index += 1

    # Restore the original ordering. `index` drives reading-order edges, and
    # round-robin selection would otherwise hand back chunks interleaved across
    # files in an order that has nothing to do with position in the source.
    kept_ids = {id(c) for c in kept}
    ordered = [c for c in chunks if id(c) in kept_ids]
    return ordered, len(chunks) - len(ordered)

class UnsafeArchiveError(Exception):
    """A ZIP member is not a plain file inside the archive.

    Covers absolute paths, any `..` component, and symlink members. Typed so
    the upload router can turn it into a clean 4xx. No archive produced by an
    ordinary tool contains an absolute or `..` member -- `zip` strips leading
    slashes and resolves `..` by default -- so this is not a compatibility
    risk, it is a malformed or hostile input.
    """


class ArchiveTooLargeError(Exception):
    """The archive expands past a limit this process is willing to inspect."""


# Extensions handled inside a ZIP, split by which chunker they belong to.
#
# The documentation half is the fix for a verified inconsistency: a README.md
# uploaded on its own was indexed as documentation, but the same file inside a
# project ZIP was silently dropped -- the old filter matched code extensions
# only. A user zipping their project therefore got a code-only index, and the
# intent toggle (which boosts pdf/text/readme 2x for code_to_doc) had nothing
# to boost, so both intents returned identical results.
CODE_EXTENSIONS = (".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".asm")
MARKDOWN_EXTENSIONS = (".md", ".markdown")
PLAINTEXT_EXTENSIONS = (".txt",)
GENERATED_CODE_SUFFIXES = (".min.js", ".bundle.js")

# Per-file ceiling, unchanged in value from the pre-existing os.path.getsize
# guard: a single source file over 500 KB is bundled or generated, not written.
MAX_SOURCE_FILE_BYTES = 500 * 1024

# Total uncompressed bytes this process will read out of one archive.
#
# `extractall` used to write the entire archive to a temp directory before
# anything looked at it, which made the decompressed size an attacker's choice
# rather than ours -- a few-hundred-KB ZIP can expand to gigabytes. Nothing is
# written to disk any more, but the same bound still has to exist for what is
# read into memory.
MAX_ZIP_UNCOMPRESSED_MB = int(os.getenv("MAX_ZIP_UNCOMPRESSED_MB", "100"))
MAX_ZIP_UNCOMPRESSED_BYTES = MAX_ZIP_UNCOMPRESSED_MB * 1024 * 1024

# Ceiling on member count. Guards the other shape of the same attack: not one
# enormous file but a million empty ones, where the per-member bookkeeping is
# the cost rather than the bytes.
MAX_ZIP_MEMBERS = int(os.getenv("MAX_ZIP_MEMBERS", "5000"))


def _safe_member_path(name: str) -> str:
    """Normalize a ZIP member name to a relative POSIX path, or reject it.

    Rejects, before any normalization can hide it, three things: absolute
    paths, Windows drive letters, and **any** path component that is exactly
    `..`.

    The `..` rule is deliberately stricter than "does the path escape".
    `src/../README.md` normalizes to `README.md`, which is perfectly safe to
    read -- but a `..` component is still evidence that the archive was not
    produced by an ordinary tool (`zip` resolves them), and accepting it means
    the safety of the member depends on normalization behaving identically
    here and in every consumer downstream. Judging the raw component instead
    of the normalized result removes that dependency: there is no path for a
    traversal attempt to be argued back into acceptance.

    `./src/app.py` and `src/./app.py` contain no `..` and normalize away
    harmlessly, so they are still accepted.
    """
    raw = name.replace("\\", "/")

    if raw.startswith("/") or (len(raw) > 1 and raw[1] == ":"):
        raise UnsafeArchiveError(
            f"archive contains an absolute path ({name!r}); refusing to process it"
        )

    if any(part == ".." for part in raw.split("/")):
        raise UnsafeArchiveError(
            f"archive contains a '..' path component ({name!r}); refusing to process it"
        )

    normalized = posixpath.normpath(raw)
    # Belt and braces. Nothing above should be able to reach here, but the
    # cost of being wrong is reading a file outside the archive.
    if normalized == ".." or normalized.startswith("../") or normalized.startswith("/"):
        raise UnsafeArchiveError(
            f"archive contains a path outside itself ({name!r}); refusing to process it"
        )
    return normalized


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    """True if the member is a symlink rather than a regular file.

    A symlink's "content" is its target path, so following one is how an
    archive reaches files that were never in it. Unix zips record the mode in
    the high 16 bits of external_attr; archives from other systems leave those
    bits zero, so this cannot false-positive on them.
    """
    return stat.S_ISLNK(info.external_attr >> 16)


def _is_ignored_path(normalized: str) -> bool:
    """True for members inside a dependency, build, or hidden directory.

    Mirrors the previous os.walk pruning: only *directory* components are
    checked for the leading dot, so a top-level `.eslintrc.js` is still read,
    exactly as before.
    """
    parts = normalized.split("/")
    return any(
        part in IGNORED_DIRS or part.startswith(".")
        for part in parts[:-1]
    )


def _chunk_zip_member(text: str, file_name: str, relative_path: str) -> List[dict]:
    """Route one member's text to the chunker for its type.

    `relative_path` (not the basename) becomes the chunk `source`. The basename
    alone collapsed `api/utils.py` and `frontend/utils.py` into one "utils.py",
    which mis-stated the file count, destroyed retrieval provenance, and -- worst
    -- made compute_directed_edges compare chunk positions *across two unrelated
    files* as though they were one, drawing reading-order arrows from noise.
    """
    lower = file_name.lower()

    if lower.endswith(MARKDOWN_EXTENSIONS):
        return _markdown_chunks(text, relative_path)
    if lower.endswith(PLAINTEXT_EXTENSIONS):
        return _plaintext_chunks(text, relative_path)
    if lower.endswith(".py"):
        return extract_python_chunks(text, file_name, relative_path)
    if lower.endswith((".js", ".ts", ".jsx", ".tsx")):
        # extract_js_ts_chunks pattern-matches on `class`, `function`, and
        # arrow-function syntax, which is the same surface JSX/TSX components
        # are written with (`function Foo() {}` / `const Foo = () => {}`).
        return extract_js_ts_chunks(text, file_name, relative_path)
    return fallback_chunker(text, file_name, relative_path)


def process_code_zip(zip_bytes: bytes, source: str):
    """Chunk every supported source *and documentation* file inside a ZIP.

    `source` (the archive's own filename) is accepted for signature symmetry
    with the other process_* chunkers but deliberately not used as the chunk
    `source`: each chunk records the individual file it came from instead.
    That per-file granularity is what makes reading-order edges meaningful --
    compute_directed_edges only compares chunk positions within a shared
    source, and every chunk in the archive sharing one "app.zip" source would
    collapse the whole upload into a single bogus ordering.

    Members are read straight out of the archive. The previous implementation
    called `extractall` into a temp directory, which writes attacker-controlled
    paths to disk and decompresses everything before any filter has run --
    both of which this avoids entirely by never leaving the ZipFile.
    """
    chunks = []

    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as archive:
        members = archive.infolist()
        if len(members) > MAX_ZIP_MEMBERS:
            raise ArchiveTooLargeError(
                f"archive contains {len(members)} entries, more than the "
                f"{MAX_ZIP_MEMBERS} this service will inspect. Please upload a "
                "ZIP of source files only."
            )

        # Sorted so the same archive always produces the same chunk order (and
        # therefore the same reading-order edges). infolist() order is whatever
        # the zipping tool happened to emit.
        readable = []
        for info in members:
            if info.is_dir():
                continue
            normalized = _safe_member_path(info.filename)  # may raise
            if _is_symlink(info):
                # Rejected, not skipped. A symlink's stored content is a target
                # path, so its only purpose inside an uploaded source archive is
                # to name a file that is not in the archive. Skipping it would
                # process the rest of a demonstrably hostile archive; refusing
                # the whole thing is the policy this service applies to every
                # other "this member is not a plain file inside the archive"
                # case, and there is no reason for symlinks to be the exception.
                raise UnsafeArchiveError(
                    f"archive contains a symlink member ({info.filename!r}); "
                    "refusing to process it"
                )
            readable.append((normalized, info))
        readable.sort(key=lambda pair: pair[0])

        total_bytes = 0
        for normalized, info in readable:
            file_name = posixpath.basename(normalized)
            lower = file_name.lower()

            is_code = lower.endswith(CODE_EXTENSIONS) and not lower.endswith(
                GENERATED_CODE_SUFFIXES
            )
            is_doc = lower.endswith(MARKDOWN_EXTENSIONS + PLAINTEXT_EXTENSIONS)
            if not (is_code or is_doc):
                continue
            if _is_ignored_path(normalized):
                continue

            # `info.file_size` is deliberately never consulted. It was tempting
            # to skip an honestly-declared oversized member without reading it,
            # but that shortcut bought nothing: the archive-wide budget below
            # already bounds total decompression at
            # MAX_ZIP_UNCOMPRESSED_BYTES + one member, whatever the headers
            # say. All it would have added is a branch whose behaviour depends
            # on attacker-controlled metadata -- and one that made a
            # just-oversized member cost zero against the budget, which is the
            # accounting hole this loop exists to close.
            #
            # Read at most one byte past the per-file cap, so the limit is
            # enforced on what is actually read rather than on what is claimed.
            with archive.open(info, "r") as handle:
                raw = handle.read(MAX_SOURCE_FILE_BYTES + 1)

            # Charged BEFORE the per-file skip, because the bytes were already
            # decompressed into memory by the read above -- the cost is paid
            # whether or not the member is then used. Charging only what was
            # kept left a hole big enough to drive the whole limit through: an
            # archive of N members each just over the per-file cap was read in
            # full, N x 500 KB, while `total_bytes` stayed at zero and the
            # archive-wide ceiling never fired.
            total_bytes += len(raw)
            if total_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ArchiveTooLargeError(
                    f"archive expands past the {MAX_ZIP_UNCOMPRESSED_MB} MB this "
                    "service will read. Please upload a ZIP of source files only "
                    "— no dependencies, build output or media."
                )

            if len(raw) > MAX_SOURCE_FILE_BYTES:
                logger.info("Skipping oversized archive member: %s", normalized)
                continue

            text = raw.decode("utf-8", errors="ignore")
            chunks.extend(_chunk_zip_member(text, file_name, normalized))

    return _finalize(chunks)


def process_markdown(text: str, source: str):
    return _finalize(_markdown_chunks(text, source))


def _markdown_chunks(text: str, source: str):
    chunks = []
    chunk_id=0
    html = markdown.markdown(text)
    soup = BeautifulSoup(html, features="html.parser")
    for section in soup.find_all(["h1", "h2", "h3", "p"]):
        content = section.get_text().strip()
        if content:
            chunks.append({
                "content": content,
                "doc_type": "readme",
                "source": source,
                "index": chunk_id
            })
            chunk_id+=1
    return chunks