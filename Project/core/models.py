# core/models.py
"""Singleton model loaders.

CLAUDE.md hard rule: there is exactly one embedder instance in this process and
everything goes through `get_embedder()`. That rule is unchanged. What changed
is the runtime underneath it.

Why ONNX Runtime instead of sentence-transformers
-------------------------------------------------
The former hosted backend ran on a 512 MB instance; those measurements
motivated the memory-constrained runtime path retained here. Measured in a
clean Linux container: `import torch` alone costs 217 MB RSS before a single weight is
loaded, and the full torch + transformers + sentence-transformers + umap/numba
+ hdbscan stack projects to 700-800 MB. It does not fit, and no amount of
tuning makes it fit.

The same model -- BAAI/bge-small-en-v1.5 -- exported to ONNX and int8-quantized
loads in 124 MB and encodes a single query in ~25 ms on one thread. Same
architecture, same 384 dimensions, same CLS pooling, same L2 normalization.
Only the inference runtime changed, so retrieval behaviour is preserved.

Three session settings do most of the memory work, and each is deliberate:
  * `enable_cpu_mem_arena = False` -- ORT's default arena pre-reserves a large
    pool up front. Useful for sustained high-throughput serving, actively
    harmful when the budget is 512 MB and requests are sporadic. Measured over
    a 324-chunk upload: arena on peaked at 480 MB, arena off at 365 MB.
  * `graph_optimization_level = ORT_DISABLE_ALL` -- the published model file is
    *already* graph-optimized (`model_optimized.onnx`). Re-optimizing it at load
    time cost an extra 84 MB (208 MB vs 124 MB, measured) for no gain.
  * single-threaded -- the former hosted target had 0.1 vCPU. Spawning a thread pool
    against a tenth of a core adds contention and per-thread arenas, not speed.

The fourth thing that matters is not a session setting at all: see
`_release_freed_memory` below. Turning the arena off means ORT malloc/frees per
inference, and glibc does not hand freed memory back to the OS on its own, so
RSS ratchets upward across a long upload even though nothing is leaking. That
one call is the difference between a 365 MB peak and a 233 MB peak.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import platform
import sys
import threading
from typing import Sequence

import numpy as np

from core.telemetry import memory_note

logger = logging.getLogger(__name__)


def _load_malloc_trim():
    """Return glibc's malloc_trim if this platform has it, else a no-op.

    malloc_trim(0) asks the allocator to return free heap pages to the OS.
    It is glibc-only: macOS (where this project is developed) and musl-based
    images don't have it. Resolving it once at import time and degrading to a
    no-op keeps local development on macOS byte-for-byte unaffected, while
    Linux gets the memory back.
    """
    try:
        libc_name = ctypes.util.find_library("c")
        if not libc_name:
            return lambda: None
        libc = ctypes.CDLL(libc_name)
        trim = libc.malloc_trim          # AttributeError on non-glibc
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return lambda: trim(0)
    except (OSError, AttributeError):
        return lambda: None


_release_freed_memory = _load_malloc_trim()


def _cgroup_cpu_limit() -> float | None:
    """CPUs this process is actually allowed, from the cgroup quota, or None.

    A container reports the *host's* core count through os.cpu_count(), which
    on a 0.1 vCPU instance is wildly wrong -- it would suggest spinning up
    threads that will only fight each other for a tenth of a core."""
    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            return int(quota) / int(period)
    except Exception:
        pass
    try:  # cgroup v1
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read())
        if quota > 0:
            return quota / period
    except Exception:
        pass
    return None


def _cgroup_memory_limit_mb() -> float | None:
    """Memory ceiling in MB from the cgroup, or None if unconstrained."""
    for path in ("/sys/fs/cgroup/memory.max",
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                raw = f.read().strip()
            if raw and raw != "max":
                value = int(raw)
                # Unconstrained cgroups report an absurd sentinel value.
                if value < (1 << 50):
                    return value / (1024 * 1024)
        except Exception:
            continue
    return None


class EmbedderConfigError(ValueError):
    """An explicit ONNX_THREADS / MAX_BATCH_TOKENS value is unusable."""


def _is_apple_silicon() -> bool:
    """True on Darwin + arm64.

    `platform.machine()` rather than anything cleverer: this is the one branch
    where the project has real measurements from the target machine, and a
    two-field check from the standard library is enough to find it."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


# Measured on the target MacBook Air M1 / 8 GB, on the corrected post-R3 corpus
# (187 chunks, 44,911 BGE tokens), tokenizer padding off:
#
#   threads   encode      throughput
#     1       88.9 s       2.10 chunks/s
#     2       26.8 s       6.99
#     4       25.7 s       7.29   <- fastest
#     6       72.6 s       2.58
#     8       34.6 s       5.41
#
# and on 100 warm single-query encodes, 4 threads beat 8 on latency too:
# 7.99 ms median / 9.68 ms p95, against 20.40 ms / 83.49 ms.
#
# 4 rather than 8 is not a general claim about Apple Silicon -- it is what this
# machine measured, and it is consistent with an M1's 4 performance cores.
_APPLE_SILICON_THREADS = 4


def _default_threads() -> int:
    """How many inference threads to use when ONNX_THREADS isn't set.

    Hardcoding 1 was correct for the former 0.1 vCPU hosted target and badly
    wrong everywhere else, so this detects the environment rather than picking a
    constant that can only suit one of them:

      * a container with a CPU quota -- use the quota;
      * Apple Silicon -- 4, measured (see above);
      * anything else -- the core count, capped at 8.
    """
    allowed = _cgroup_cpu_limit()
    if allowed is not None:
        return max(1, min(8, int(allowed)))

    if _is_apple_silicon():
        return _APPLE_SILICON_THREADS

    # Never more than 8: this model is small, and past that the thread
    # coordination costs more than the parallelism returns.
    return max(1, min(8, int(os.cpu_count() or 1)))


def _resolve_threads(explicit: int | None = None) -> int:
    """Thread count actually used: explicit argument, then ONNX_THREADS, then
    the platform default.

    Validated rather than coerced. A typo in an operator-set ONNX_THREADS
    should say so, not silently become a number nobody chose.
    """
    if explicit is not None:
        if explicit < 1:
            raise EmbedderConfigError(
                f"threads must be >= 1, got {explicit!r}"
            )
        return explicit

    raw = os.getenv("ONNX_THREADS", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError as e:
            raise EmbedderConfigError(
                f"ONNX_THREADS must be an integer, got {raw!r}"
            ) from e
        if value < 1:
            raise EmbedderConfigError(
                f"ONNX_THREADS must be >= 1, got {value}"
            )
        return value

    return _default_threads()


def _is_memory_constrained() -> bool:
    """True when this process is running under a small memory ceiling.

    Everything below that trades speed for memory is conditioned on this, so
    the two environments this project runs in each get the settings that suit
    them instead of one compromise that suits neither:

      * a small container (<=1 GB) -- the settings that made the backend fit at
        all, at a measured cost in speed;
      * a dev machine -- where that memory is free and spending it is the whole
        point.

    1 GB rather than exactly 512 MB so a slightly larger instance still gets
    the conservative path; the cost of being wrong in that direction is some
    lost speed, and in the other direction it's an OOM kill.
    """
    limit = _cgroup_memory_limit_mb()
    return limit is not None and limit <= 1024

# ONNX export of BAAI/bge-small-en-v1.5, int8-quantized, published by the Qdrant
# team (this is the same artefact the `fastembed` library pulls for this model).
# Pinned to a repo + filename rather than a loose model name so a deploy can
# never silently swap in a different export.
_MODEL_REPO = "qdrant/bge-small-en-v1.5-onnx-q"
_MODEL_FILE = "model_optimized.onnx"
_TOKENIZER_FILE = "tokenizer.json"

# BGE-small's trained context window. Longer chunks are truncated rather than
# split here -- splitting is the chunker's job, and silently re-splitting at
# encode time would desynchronize chunk text from its stored metadata.
MAX_SEQUENCE_LENGTH = 512

EMBEDDING_DIM = 384

# Batching is by token budget, not by item count.
#
# A fixed batch size is the wrong knob, and getting this wrong cost a working
# service. Peak activation memory for a transformer batch scales with
# rows * padded_width, and self-attention scales with the *square* of the
# width. A batch of 8 short chunks is nothing; a batch of 8 chunks that are
# each 512 tokens allocates attention matrices of 8 * heads * 512 * 512 and
# OOM-kills a 512 MB instance.
#
# That is exactly what happened: sorting chunks by length (to reduce padding
# waste) also concentrated all the longest chunks into the same batch, so
# indexing 11 chunks succeeded while 68 chunks -- same code, same file types --
# was killed, because only the larger job produced a full batch of long ones.
#
# Budgeting rows * width instead makes the peak flat regardless of input: many
# short chunks per batch, few long ones, same ceiling either way.
#
# 1024 rather than something larger because the hosted baseline was far higher
# than a dev machine's: measured historically at the start of an indexing job on
# the former Render instance, RSS was already 322 MB of the 512 MB limit (against 149 MB for the same code
# in a Linux container on ARM). Roughly 190 MB of headroom does not leave room
# for a generous batch, and indexing is a background job where latency matters
# much less than finishing at all.
#
# Measured on the target M1 at 4 threads, tokenizer padding off:
#
#   MAX_BATCH_TOKENS   encode     throughput   peak RSS
#        4096          19.4 s      9.66/s       335.6 MB
#        8192          18.7 s     10.01/s       512.7 MB
#       16384          26.1 s      7.18/s       846.2 MB
#       32768         104.0 s      1.80/s      1476.5 MB
#
# 8192 won that single run, but a rotated three-run confirmation put 4096
# ahead on the median (21.7 s / 8.62 chunks/s vs 30.3 s / 6.17) with a third
# of the memory, and the 8192 runs varied widely. 4096 is chosen on the
# repeated measurement, not the fastest single number -- an 8 GB laptop that
# also runs a browser and a dev server benefits more from the smaller
# footprint than from a best case it cannot rely on.
_APPLE_SILICON_BATCH_TOKENS = 4096


def _default_batch_tokens() -> int:
    """1024 on a memory-constrained box, 4096 on Apple Silicon, 16384 elsewhere.

    The tight container budget comes from the former hosted instance, which had
    ~190 MB of headroom once the model was loaded; the same ceiling still suits
    any memory-constrained container. Applying that ceiling on a laptop with
    gigabytes free just makes indexing slower for no reason -- but so does
    applying the laptop value blindly, which is what the M1 measurements above
    showed."""
    limit = _cgroup_memory_limit_mb()
    if limit is not None and limit <= 1024:
        return 1024

    if _is_apple_silicon():
        return _APPLE_SILICON_BATCH_TOKENS

    # Larger batches mean fewer forward passes and better thread utilisation.
    # The activation memory this costs is irrelevant on a machine with GBs
    # free, and it is the same knob that has to stay small on a 512 MB box.
    return 16384


def _resolve_batch_tokens() -> int:
    """MAX_BATCH_TOKENS from the environment, or the platform default.

    Rejects a budget below the model window: a batch that cannot hold one
    maximum-length sequence would make the packer emit a batch of one and then
    exceed the budget anyway, so the setting would not mean what it says.
    """
    raw = os.getenv("MAX_BATCH_TOKENS", "").strip()
    if not raw:
        return _default_batch_tokens()

    try:
        value = int(raw)
    except ValueError as e:
        raise EmbedderConfigError(
            f"MAX_BATCH_TOKENS must be an integer, got {raw!r}"
        ) from e
    if value < MAX_SEQUENCE_LENGTH:
        raise EmbedderConfigError(
            f"MAX_BATCH_TOKENS ({value}) is below the model's context window "
            f"({MAX_SEQUENCE_LENGTH}); a single maximum-length chunk would not "
            "fit in one batch."
        )
    return value


MAX_BATCH_TOKENS = _resolve_batch_tokens()


def _build_tokenizer(local_dir: str):
    """The embedding tokenizer: truncating at the model window, **not** padding.

    A module-level function rather than inline setup so the padding property
    can be tested without constructing a full OnnxEmbedder (which needs the
    ONNX runtime and the model file).

    The absent enable_padding() call is the point, and it is load-bearing.
    It used to be there, which padded every sequence in an encode_batch to the
    longest text in the *whole call*. `encode` then read `len(e.ids)` to plan
    length-aware batches -- and got the same number for every chunk, so the
    planner was working from a constant. Measured on the M1 with a 187-chunk
    corpus whose real lengths span 11-494 tokens: all 187 measured as 494, one
    unique length.

    The cost was not subtle. Padding on: 45.6 s, 4.10 chunks/s, 1137.6 MB peak
    RSS, 92,378 padded token cells. Padding off: 34.5 s, 5.42 chunks/s,
    763.7 MB, 57,960 cells -- same vectors, cosine similarity 1.000000000
    across a 64-vector sample.

    Padding is still required for the ONNX tensors themselves. It happens per
    batch, to that batch's own longest member, in `_encode_batch`.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(local_dir, _TOKENIZER_FILE))
    tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)
    return tokenizer

# Log RSS every N batches during a long encode. Silent for the 1-batch encodes
# on the query path; the point is to make a background indexing job that dies
# leave a trail, since an OOM kill takes the traceback with it.
_RSS_LOG_EVERY = 10

# Retained only so the value is documented somewhere; nothing reads it.
DEFAULT_BATCH_SIZE = 8

_embedder = None
_lock = threading.Lock()


class OnnxEmbedder:
    """Drop-in replacement for the SentenceTransformer interface this codebase
    actually uses: `.encode(list[str]) -> np.ndarray` of shape (n, 384),
    float32, L2-normalized.

    Only `encode` is implemented. Everything in `core/` calls exactly that, and
    a partial implementation that fails loudly on anything else is safer than a
    broad shim that silently behaves differently from the model it replaces.
    """

    def __init__(self, threads: int | None = None) -> None:
        import onnxruntime as ort
        from huggingface_hub import snapshot_download

        # Resolved and validated in one place: explicit argument, then
        # ONNX_THREADS, then the platform default. A hardcoded 1 was correct
        # for the former 0.1 vCPU hosted target and badly wrong anywhere else;
        # an operator can still pin it back with ONNX_THREADS.
        threads = _resolve_threads(threads)
        constrained = _is_memory_constrained()

        patterns = [_MODEL_FILE, _TOKENIZER_FILE, "config.json",
                    "tokenizer_config.json", "special_tokens_map.json"]
        try:
            # Cache-first. The former hosted build pre-downloaded these assets.
            # On any machine where they are already cached this resolves off
            # local disk with no network at all -- the difference between a 0.2s
            # cold start and a 41s one (measured). Where they are absent, the
            # HuggingFace fallback below bootstraps them on first use, so an
            # outage there only affects a cold machine, never a warm one.
            local_dir = snapshot_download(
                repo_id=_MODEL_REPO, allow_patterns=patterns, local_files_only=True
            )
        except Exception:
            logger.info("Model not in local cache; downloading %s", _MODEL_REPO)
            local_dir = snapshot_download(repo_id=_MODEL_REPO, allow_patterns=patterns)

        options = ort.SessionOptions()
        # The arena pre-reserves a pool and reuses it across inferences. That
        # is a straight speed win (no malloc/free per encode) paid for in
        # resident memory -- measured at +115 MB over a 324-chunk upload, which
        # is the difference between fitting in 512 MB and not. So: off where
        # the ceiling is real, on where it isn't.
        options.enable_cpu_mem_arena = not constrained
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
        # Left disabled in both environments: the published file is already
        # graph-optimized (`model_optimized.onnx`), so re-optimizing at load
        # costs +84 MB and startup time for no gain.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

        self._session = ort.InferenceSession(
            os.path.join(local_dir, _MODEL_FILE),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

        self._tokenizer = _build_tokenizer(local_dir)

        # Only trim per batch where the memory ceiling makes it necessary.
        # malloc_trim walks the heap; on an unconstrained box that is pure
        # overhead in the middle of the hot loop, and on macOS it was already
        # a no-op (glibc-only), so this makes the intent explicit rather than
        # relying on the platform to make it free.
        self._trim_after_batch = constrained

        logger.info(
            "Embedder ready: %s (%s, %d threads, arena=%s, dim=%d, %s)",
            _MODEL_REPO, _MODEL_FILE, threads,
            "on" if not constrained else "off", EMBEDDING_DIM,
            "memory-constrained profile" if constrained else "local/unconstrained profile",
        )

    def encode(
        self,
        texts: str | Sequence[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        **_ignored,
    ) -> np.ndarray:
        """Encode text(s) into unit-length 384-d vectors.

        `**_ignored` absorbs sentence-transformers keyword arguments that call
        sites still pass (`show_progress_bar`, and a `batch_size` far larger
        than is sensible here). Accepting and ignoring them keeps the call sites
        unchanged; silently ignoring an oversized batch_size is deliberate --
        see DEFAULT_BATCH_SIZE.
        """
        if isinstance(texts, str):
            texts = [texts]
        texts = [t if isinstance(t, str) else str(t) for t in texts]

        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype="float32")

        # `batch_size` is accepted and ignored -- batching is by token budget,
        # not by item count. See MAX_BATCH_TOKENS.
        del batch_size

        # Tokenize once, without padding, so the real length of every text is
        # known before anything is batched. Padding is applied per batch below,
        # to that batch's own longest sequence.
        #
        # This comment described the intent for a long time while the
        # constructor called enable_padding(), which made every `len(e.ids)`
        # below identical and reduced the batch planner to guesswork. See the
        # note in __init__ -- the fix was to make the code match this, not to
        # make this match the code.
        encodings = self._tokenizer.encode_batch(list(texts))
        lengths = [len(e.ids) for e in encodings]

        # Sort by length so each batch pads to something close to its own
        # members' size instead of to a single outlier.
        order = sorted(range(len(texts)), key=lambda i: lengths[i])

        vectors = np.empty((len(texts), EMBEDDING_DIM), dtype="float32")
        batch: list[int] = []
        batch_max = 0
        flushed = 0

        def flush(positions: list[int]) -> None:
            nonlocal flushed
            if not positions:
                return
            vectors[positions] = self._encode_batch([encodings[i] for i in positions])
            # See _load_malloc_trim. Without this, RSS ratchets upward across a
            # long upload and a 512 MB instance is OOM-killed partway through.
            # Skipped where memory isn't the binding constraint -- it's a heap
            # walk in the middle of the encode loop.
            if self._trim_after_batch:
                _release_freed_memory()
            flushed += 1
            if len(texts) > 32 and flushed % _RSS_LOG_EVERY == 0:
                logger.info(
                    "encode progress: batch %d, %d/%d texts, %s",
                    flushed, min(flushed * len(positions), len(texts)), len(texts),
                    memory_note(),
                )

        for i in order:
            candidate_max = max(batch_max, lengths[i])
            # Cost of running this batch is driven by rows * padded_width, and
            # attention is quadratic in the width -- so the budget is on the
            # product, never on the row count alone.
            if batch and (len(batch) + 1) * candidate_max > MAX_BATCH_TOKENS:
                flush(batch)
                batch, batch_max = [], 0
                candidate_max = lengths[i]
            batch.append(i)
            batch_max = candidate_max
        flush(batch)

        return vectors

    def _encode_batch(self, encodings: Sequence) -> np.ndarray:
        """Run one already-tokenized batch, padded to its own longest member."""
        width = max(len(e.ids) for e in encodings)
        pad_id = 0

        input_ids = np.full((len(encodings), width), pad_id, dtype=np.int64)
        attention_mask = np.zeros((len(encodings), width), dtype=np.int64)
        for row, e in enumerate(encodings):
            n = len(e.ids)
            input_ids[row, :n] = e.ids
            attention_mask[row, :n] = e.attention_mask

        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)

        last_hidden_state = self._session.run(None, feed)[0]

        # BGE pools by taking the [CLS] token, not by mean-pooling. Using the
        # wrong pooling here would not raise -- it would just quietly return
        # worse vectors, which is the hardest class of bug to notice.
        cls = last_hidden_state[:, 0]

        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        # Guard against a zero vector producing NaNs that would then poison
        # every downstream cosine similarity.
        norms[norms == 0] = 1.0
        return cls / norms


def get_embedder() -> OnnxEmbedder:
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                _embedder = OnnxEmbedder()
    return _embedder
