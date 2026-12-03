import logging
import os
import time

from fastapi import APIRouter, UploadFile, File, HTTPException, Form, BackgroundTasks
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
from core.chunker import (
    ArchiveTooLargeError, UnsafeArchiveError,
    process_pdf, process_code_zip, process_markdown, process_plaintext, cap_chunks,
)
from core.embedding import embed_chunks, build_or_update_index, save_index_to_supabase
from core.embedding import clear_vectorstore
from core.telemetry import memory_note
from core.token_budget import TokenBudgetUnavailableError

# Detail shared by both upload routes. Says what the user can do about it and
# nothing about why -- the cause is a missing model asset on the server, which
# is a server-log matter, not a browser one.
_TOKENIZER_UNAVAILABLE_DETAIL = (
    "Indexing is temporarily unavailable while a required model file is "
    "loading. Your file is fine — please try again in a moment."
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Hard ceiling on an upload.
#
# This is not a nicety. `/upload` materializes the whole file in memory before
# it can look at it, on top of the ~300 MB the app already holds. A 368 MB ZIP
# was once uploaded to the former 512 MB hosted instance and the kernel
# OOM-killed the process mid-request: the service restarted, the ephemeral disk
# was wiped, and the
# frontend sat on "Uploading..." forever because the server that owed it a
# response no longer existed.
#
# Refusing early and clearly is strictly better than dying. Sized so that the
# file plus the app stays well inside a modest memory budget; raise
# MAX_UPLOAD_MB when running somewhere with real memory to spare.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

_READ_CHUNK = 1024 * 1024


async def _read_within_limit(file: UploadFile) -> bytes:
    """Read an upload, aborting as soon as it exceeds the cap.

    Deliberately incremental rather than `await file.read()`: the point is to
    stop at the limit instead of allocating the entire body first and only
    then discovering it was too big -- by which time the damage is done.
    """
    parts: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            logger.warning(
                "Rejected upload %r: exceeded %d MB limit", file.filename, MAX_UPLOAD_MB
            )
            raise HTTPException(
                status_code=413,
                detail=(
                    f"'{file.filename}' is larger than the {MAX_UPLOAD_MB} MB limit. "
                    "Try a smaller ZIP with source files only — no node_modules, "
                    "venv, build output or media."
                ),
            )
        parts.append(chunk)
    return b"".join(parts)


def _process_and_index(chunks: list, user_id: str):
    """Background worker: embed chunks, build FAISS index, upload to Supabase.

    Instrumented deliberately. Indexing was twice SIGKILLed by the OOM killer
    on the former 512 MB hosted instance, and a background task that dies takes its
    traceback with it -- the only evidence left is 'exited with status 137' in
    the platform's event feed, which says nothing about where the memory went.
    These log lines are what makes the next failure diagnosable.
    """
    if not chunks:
        return
    t_start = time.perf_counter()
    try:
        logger.info("[BG] start: %d chunks for %s, %s",
                    len(chunks), user_id, memory_note())

        # Drop cached indexes before embedding. The retriever keeps parsed
        # FAISS indexes in memory for query speed; during an upload that is
        # dead weight competing for the same budget, and build_or_update_index
        # is about to read the index off disk again anyway.
        try:
            from core.retriever import drop_index_cache
            drop_index_cache()
        except Exception:
            pass

        # Hand back everything that can be handed back before the memory-hungry
        # step. Measured historically on the hosted instance, RSS at the start
        # of indexing was already 322 MB of a 512 MB budget, so the headroom this reclaims
        # is a meaningful fraction of what's left.
        import gc
        gc.collect()
        try:
            from core.models import _release_freed_memory
            _release_freed_memory()
        except Exception:
            pass
        logger.info("[BG] after reclaim, %s", memory_note())

        # Index in slices rather than one all-or-nothing pass.
        #
        # Embedding costs what it costs. On the actual target machine (MacBook
        # Air M1, 8 GB), measured on the corrected post-R3 corpus with the
        # tuned profile, it is ~8.6 chunks/s -- not the ~45 chunks/s an earlier
        # version of this comment asserted, which no measurement on this
        # hardware supports. 1,500 chunks is therefore around three minutes of
        # unavoidable compute, not thirty seconds.
        #
        # That makes this slicing more important than it looked, not less: all
        # of those minutes used to produce nothing until the end.
        # build_or_update_index appends to the existing index, so calling it per
        # slice makes the work land incrementally: the chunk count on
        # /file-summary climbs as slices land (giving the progress tracker real
        # data instead of a spinner), and — the part that matters for a demo — the
        # index is queryable after the first slice rather than only at the very
        # end.
        #
        # 256 balances the two costs: small enough that the first results
        # appear quickly, large enough that per-slice index rewrites stay a
        # small fraction of total time.
        SLICE = 256
        total = 0
        t_embed = time.perf_counter()
        index_path = meta_path = None

        for start in range(0, len(chunks), SLICE):
            part = chunks[start:start + SLICE]
            embeddings = embed_chunks(part)
            count, index_path, meta_path = build_or_update_index(embeddings, part, user_id)
            del embeddings
            total += len(part)
            elapsed = time.perf_counter() - t_embed
            logger.info(
                "[BG] %d/%d chunks indexed (%.0f chunks/s), %s",
                total, len(chunks), total / elapsed if elapsed > 0 else 0, memory_note(),
            )

        if index_path and meta_path:
            save_index_to_supabase(user_id, index_path, meta_path)
        logger.info("[BG] done: indexed %d chunks for %s in %.1fs total, %s",
                    total, user_id, time.perf_counter() - t_start, memory_note())
    except Exception as e:
        logger.exception("[BG ERROR] Indexing failed for user %s: %s", user_id, e)


@router.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Form(...),
):
    filename = file.filename.lower()
    content = await _read_within_limit(file)

    def _parse():
        """Chunk the upload. Runs in a worker thread, never on the event loop.

        This is the single biggest responsiveness bug this app had. Chunking a
        ZIP means unzipping it and AST-parsing every source file inside, which
        for a few-MB archive is tens of seconds of pure CPU. Called directly
        from an `async def` handler, that work sits *on the event loop* -- so
        for its whole duration the server cannot answer anything else. The
        frontend polls /file-summary every 3s to show indexing progress, and
        every one of those polls simply queued behind the parse, which is why
        an upload looked like a total freeze rather than a slow job: the
        progress indicator that was supposed to prove liveness was itself
        blocked by the work it was reporting on.

        Exceptions are raised here and handled by the caller: parsing is on the
        request path, so a single malformed file (a non-UTF-8 .py, say) must
        become a typed 400 rather than an unhandled 500.
        """
        if filename.endswith(".pdf"):
            return process_pdf(content, source=filename)
        if filename.endswith(".zip"):
            return process_code_zip(content, source=filename)
        if filename.endswith(".md"):
            return process_markdown(content.decode("utf-8", errors="ignore"), source=filename)
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    try:
        chunks = await run_in_threadpool(_parse)
    except HTTPException:
        raise
    except ArchiveTooLargeError as e:
        # 413, not 400: the archive is well-formed, there is simply too much of
        # it. Same status the size guard above returns, for the same reason.
        logger.warning("Rejected oversized archive %r: %s", file.filename, e)
        raise HTTPException(status_code=413, detail=f"'{file.filename}': {e}")
    except UnsafeArchiveError as e:
        logger.warning("Rejected unsafe archive %r: %s", file.filename, e)
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{file.filename}' contains entries with unsafe paths and was "
                "not processed. Re-create the ZIP from the project directory."
            ),
        )
    except TokenBudgetUnavailableError as e:
        # 503, not 400. Nothing is wrong with the upload -- the server cannot
        # load the tokenizer it needs to verify chunk lengths, and indexing
        # without that verification is what this whole stage exists to prevent.
        # Calling the user's file malformed would send them off fixing a file
        # that is fine.
        logger.error("Cannot index %r: %s", file.filename, e)
        raise HTTPException(status_code=503, detail=_TOKENIZER_UNAVAILABLE_DETAIL)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse '{file.filename}': {e}")

    chunks, dropped = cap_chunks(chunks)
    if dropped:
        logger.info(
            "Capped %r at %d chunks (%d dropped) to keep indexing within a "
            "reasonable time; coverage spread across all files",
            file.filename, len(chunks), dropped,
        )

    # Enqueue heavy processing — return instantly
    background_tasks.add_task(_process_and_index, chunks, user_id)

    message = (
        f"Indexing {len(chunks)} chunks in the background. "
        "Your index will be ready shortly."
    )
    if dropped:
        message = (
            f"This archive produced {len(chunks) + dropped} chunks. Indexing a "
            f"representative {len(chunks)} of them, sampled across every file, "
            "so this finishes in seconds rather than minutes."
        )

    return {
        "status": "queued",
        "user_id": user_id,
        "num_chunks": len(chunks),
        "dropped_chunks": dropped,
        "message": message,
    }


class TextUpload(BaseModel):
    user_id: str
    text: str
    label: str = "pasted_text"


@router.post("/upload-text")
async def upload_text(data: TextUpload, background_tasks: BackgroundTasks):
    # Off the event loop for the same reason as /upload: sentence-tokenizing a
    # large paste is CPU-bound, and doing it inline blocks every other request
    # for its duration.
    try:
        chunks = await run_in_threadpool(process_plaintext, data.text, data.label)
    except TokenBudgetUnavailableError as e:
        # Same reasoning as /upload: a missing model asset is a 503, not a
        # complaint about what the user pasted.
        logger.error("Cannot index pasted text: %s", e)
        raise HTTPException(status_code=503, detail=_TOKENIZER_UNAVAILABLE_DETAIL)
    # Same ceiling as the file path. A paste is usually small, but nothing
    # stops someone dropping an entire book in, and the failure mode there is
    # identical: an upload that looks hung.
    chunks, dropped = cap_chunks(chunks)

    # Enqueue heavy processing — return instantly
    background_tasks.add_task(_process_and_index, chunks, data.user_id)

    return {
        "status": "queued",
        "user_id": data.user_id,
        "num_chunks": len(chunks),
        "dropped_chunks": dropped,
        "message": (
            f"Indexing {len(chunks)} chunks in the background. "
            "Your index will be ready shortly."
            if not dropped else
            f"Indexing a representative {len(chunks)} of "
            f"{len(chunks) + dropped} chunks so this finishes quickly."
        ),
    }


class RefreshIndexRequest(BaseModel):
    user_id: str


@router.post("/refresh-index")
async def refresh_index(payload: RefreshIndexRequest):
    resp = clear_vectorstore(payload.user_id)
    if resp:
        return {"message": f"Index for user '{payload.user_id}' has been refreshed from both local and remote storage."}
    raise HTTPException(status_code=500, detail="Supabase deletion failed")