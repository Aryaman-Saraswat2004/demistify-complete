# core/token_budget.py
"""Keep every emitted chunk inside the embedding model's context window.

The defect this exists to fix
-----------------------------
Semantic chunking (AST functions, markdown sections, paragraphs) produces
chunks of whatever size the source happens to have. The embedder then encodes
them with `enable_truncation(max_length=512)`, so anything longer is silently
cut at 512 tokens and the remainder never reaches the vector.

Measured on this project's own source with the exact BGE tokenizer,
truncation disabled:

    chunks over 512 tokens : 22 of 99  (22.2%)
    largest chunk          : 4,102 tokens  -- 12.5% of it was embedded
    tokens discarded       : 9,392 of 32,385  (29.0%)

Nearly a third of the corpus was invisible to retrieval, and nothing surfaced
it: truncation does not warn, and a vector built from the first 512 tokens of
a 4,102-token file is a perfectly well-formed vector for the wrong thing.

The fix is a second stage, not a replacement
--------------------------------------------
Semantic chunking stays exactly as it is and runs first -- a function is still
the unit a concept label is drawn from. This module only takes the chunks that
came out *too big* and subdivides those, at the most natural boundary that
fits: blank lines, then lines, then sentences, then words, then (for a
pathological single-line minified file) characters.

`MODEL_CONTEXT_TOKENS` is a hard postcondition, not a target. The final pass
re-measures every emitted piece and character-splits anything still over the
limit, so the guarantee holds even for input the boundary heuristics cannot
divide.

Losslessness is the second postcondition, and it is not a slogan
-------------------------------------------------------------
Splitting divides; it must not discard. Replacing silent truncation at the
embedder with silent deletion at the splitter would trade one invisible data
loss for another, which is worth nothing.

That is exactly what an earlier version did. Packing split on separators with
`str.split` and re-inserted them while filling a piece -- correct as long as
two parts landed in the same piece, and silently lossy the moment they did
not. `"aaaaa. bbbbb"` split at a budget of 7 produced `["aaaaa", "bbbbb"]`:
the `". "` belonged to neither piece and simply ceased to exist. The test
covering "content is preserved" could not see it, because it compared
`.split()` output and separators are precisely what that normalizes away.

The splitter now carries each delimiter with the segment it follows, so every
piece is a verbatim slice of the input and the pieces tile it exactly. With
`overlap_tokens == 0`, `"".join(pieces) == text` character for character; with
overlap on, the same content is present in order with duplicated context
added. Both are asserted directly on the raw strings rather than on any
normalized form -- see tests/test_token_budget.py.

The embedder keeps its own truncation as a last-resort guard. After this
stage runs, that guard should never fire.

Fail closed
-----------
Measurement uses the exact BGE tokenizer or it does not happen. An earlier
version fell back to a chars-per-token estimate when the tokenizer could not
be loaded, which quietly downgraded the guarantee from "verified under the
model's own tokenizer" to "probably fine" -- and a ratio calibrated on English
prose and Python says nothing about minified JS, CJK text, base64, or unusual
Unicode, which are exactly the inputs that break it.

So there is no estimate. If the tokenizer is unavailable, indexing raises
`TokenBudgetUnavailableError` and the upload becomes a 503. Refusing to index
is recoverable; indexing a silently-truncated corpus is not, because nothing
downstream ever reveals that it happened.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Callable, Iterable, List, Sequence

logger = logging.getLogger(__name__)

class TokenBudgetUnavailableError(Exception):
    """The exact embedding tokenizer could not be loaded, so chunk lengths
    cannot be verified.

    Raised instead of measuring approximately. Callers map this to a
    temporary-service response: the user's file is fine, a model asset this
    process needs is not.
    """


class TokenBudgetConfigError(ValueError):
    """The token budget is configured so that the hard limit cannot hold.

    Subclasses ValueError because that is what a bad configuration value is;
    typed so tests and callers can be specific about it.
    """


# BGE-small's trained context window. Mirrors core.models.MAX_SEQUENCE_LENGTH,
# duplicated as a plain constant so this module stays importable (and testable)
# without pulling in numpy or the ONNX runtime.
#
# The duplication is the price of that independence, and it is load-bearing in
# both directions: if the embedder's window ever changes and this does not,
# chunks pass a check against the wrong number and silent truncation returns.
# tests/test_token_budget.py asserts the two constants are equal, so the pair
# cannot drift without a test failing.
MODEL_CONTEXT_TOKENS = 512

# Content budget per emitted piece, below the model limit on purpose.
#
# The headroom absorbs two things. Overlap text (below) is *added* to a piece
# after it has been packed, and tokenization is not additive -- joining two
# fragments can merge or split subwords at the seam, so a piece measured at
# exactly 512 during packing can measure 513 after the join. 480 leaves room
# for both without ever approaching the cliff.
TARGET_CHUNK_TOKENS = int(os.getenv("MAX_CHUNK_TOKENS", "480"))

# Validated at import time, below. A `MAX_CHUNK_TOKENS` above the model window
# would otherwise silently disable the whole guarantee -- see _validate_budget.

# Carried from the tail of the previous piece into the head of the next.
#
# A function split mid-body leaves the second half with no signal about what it
# belongs to; a couple of lines of context is usually enough for the fragment to
# still retrieve for the concept it is part of. Kept small because it is pure
# duplication -- it costs index size and adds nothing for chunks that split at a
# clean boundary anyway.
OVERLAP_TOKENS = 32


def _validate_budget(max_tokens: int, overlap_tokens: int, hard_limit: int) -> None:
    """Reject a budget under which the hard limit could not hold.

    The rule that matters is `max_tokens <= hard_limit`, and it is not a
    stylistic preference -- it is what makes the early return in
    `split_to_token_budget` sound. That function returns text unsplit when it
    measures at or under `max_tokens`; if `max_tokens` were allowed above
    `hard_limit`, a 550-token chunk would be handed straight to the embedder
    under a 512-token window and silently truncated. Setting
    `MAX_CHUNK_TOKENS=600` was enough to turn the entire guarantee off, with
    nothing anywhere reporting that it had happened.

    Checking here, rather than clamping, is deliberate. Silently rewriting 600
    to 512 would leave an operator believing a setting took effect when it did
    not, and the next person to read the config would draw a false conclusion
    about how the system is tuned. A configuration error should be loud.
    """
    if not isinstance(hard_limit, int) or hard_limit < 1:
        raise TokenBudgetConfigError(
            f"hard_limit must be a positive integer, got {hard_limit!r}"
        )
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise TokenBudgetConfigError(
            f"max_tokens must be a positive integer, got {max_tokens!r}"
        )
    if max_tokens > hard_limit:
        raise TokenBudgetConfigError(
            f"max_tokens ({max_tokens}) exceeds the model's context window "
            f"({hard_limit}). A chunk packed to {max_tokens} tokens would be "
            "silently truncated at embedding time, which is the exact defect "
            "this module exists to prevent. Set MAX_CHUNK_TOKENS to "
            f"{hard_limit} or less."
        )
    if not isinstance(overlap_tokens, int) or overlap_tokens < 0:
        raise TokenBudgetConfigError(
            f"overlap_tokens must be a non-negative integer, got {overlap_tokens!r}"
        )
    if overlap_tokens >= max_tokens:
        raise TokenBudgetConfigError(
            f"overlap_tokens ({overlap_tokens}) must be smaller than max_tokens "
            f"({max_tokens}); at or above it there is no room left for new "
            "content and splitting cannot make progress."
        )


# Fail at import, not at the first upload.
#
# MAX_CHUNK_TOKENS is read from the environment, so a bad value is a deployment
# mistake. Catching it here means the backend refuses to start with a clear
# message, instead of starting healthily and quietly indexing a truncated
# corpus -- a failure whose only symptom is worse retrieval months later.
_validate_budget(TARGET_CHUNK_TOKENS, OVERLAP_TOKENS, MODEL_CONTEXT_TOKENS)

# Tried in order, coarsest first. Each level is only reached for text the
# previous level could not divide small enough.
_SEPARATORS = ("\n\n", "\n", ". ", " ")

_tokenizer = None
_tokenizer_lock = threading.Lock()


def get_length_tokenizer():
    """The exact tokenizer the embedder uses, with truncation OFF.

    Truncation must be off here: the entire job of this module is to find out
    how long a chunk really is, and a truncating tokenizer answers "512" for
    everything above 512 -- it would report every oversized chunk as exactly
    at the limit and this stage would never fire.

    Raises TokenBudgetUnavailableError if the tokenizer cannot be obtained.

    A failure is *not* cached. The common cause is a transient one -- a cold
    cache plus a network blip on first use -- and remembering it for the life
    of the process would turn one bad moment into an outage lasting until
    someone restarts the backend. The successful tokenizer is cached; the
    failure is retried.
    """
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer

    with _tokenizer_lock:
        if _tokenizer is not None:
            return _tokenizer
        try:
            # Imported here, not at module scope: core.models pulls in numpy and
            # is the module that owns the ONNX session. Nothing about counting
            # tokens needs either.
            from core.models import _MODEL_REPO, _TOKENIZER_FILE
            from huggingface_hub import snapshot_download
            from tokenizers import Tokenizer

            try:
                # Cache-first, matching how the embedder resolves the same
                # repo: in a normal deploy this is local disk and no network.
                local_dir = snapshot_download(
                    repo_id=_MODEL_REPO,
                    allow_patterns=[_TOKENIZER_FILE],
                    local_files_only=True,
                )
            except Exception:
                local_dir = snapshot_download(
                    repo_id=_MODEL_REPO, allow_patterns=[_TOKENIZER_FILE]
                )

            _tokenizer = Tokenizer.from_file(os.path.join(local_dir, _TOKENIZER_FILE))
            # No enable_truncation() call, on purpose. See the docstring.
        except Exception as e:
            # The message names the model asset, not a filesystem path -- this
            # reaches a log that is not necessarily private.
            logger.error(
                "Embedding tokenizer (%s) unavailable: %s. Refusing to index "
                "with an approximate token count.", _model_repo_name(), e,
            )
            raise TokenBudgetUnavailableError(
                "the embedding tokenizer could not be loaded, so chunk lengths "
                "cannot be verified against the model's context window"
            ) from e
    return _tokenizer


def _model_repo_name() -> str:
    """Best-effort repo id for a log line, without letting an import failure
    inside error handling mask the original error."""
    try:
        from core.models import _MODEL_REPO
        return _MODEL_REPO
    except Exception:
        return "embedding tokenizer"


def count_tokens(text: str) -> int:
    """Token length of one string under the exact embedding tokenizer."""
    return len(get_length_tokenizer().encode(text).ids)


def count_tokens_batch(texts: Sequence[str]) -> List[int]:
    """Token lengths for many strings. Batched because this runs over every
    chunk of an upload and `encode_batch` is substantially faster than a
    Python-level loop over `encode`."""
    if not texts:
        return []
    return [len(e.ids) for e in get_length_tokenizer().encode_batch(list(texts))]


# --- splitting -------------------------------------------------------------


def _split_by_chars(text: str, count_fn: Callable[[str], int], budget: int) -> List[str]:
    """Last-resort split for text with no usable boundary at all.

    Binary-searches the longest prefix that fits, emits it, and repeats on the
    remainder. Nothing is discarded -- this divides, it does not trim. Reached
    by a minified bundle on one line, a base64 blob, or CJK text with no spaces.
    """
    pieces: List[str] = []
    remaining = text
    while remaining:
        if count_fn(remaining) <= budget:
            pieces.append(remaining)
            break

        lo, hi, best = 1, len(remaining), 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if count_fn(remaining[:mid]) <= budget:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pieces.append(remaining[:best])
        remaining = remaining[best:]
    return pieces


def _segments_keeping_separator(text: str, sep: str) -> List[str]:
    """Split `text` on `sep`, keeping each separator attached to the segment it
    follows. `"".join(result) == text`, always.

    This is the whole fix for a defect that `str.split` makes almost invisible.
    `"aaaaa. bbbbb".split(". ")` gives `["aaaaa", "bbbbb"]`, and the separator
    now exists nowhere. Re-inserting it while packing hides that -- as long as
    two parts land in the *same* emitted piece it reads correctly -- but the
    moment the packer puts them in different pieces, the `". "` between them
    belongs to neither and is silently gone. So the module replaced silent
    truncation at the embedder with silent deletion at the splitter.

    Carrying the delimiter with its preceding segment removes the failure by
    construction rather than by remembering to rejoin correctly: every segment
    is a verbatim slice of the input, they tile it exactly, and packing is then
    plain concatenation with nothing to reinsert.

    Edge cases this has to get right, all covered by tests:
      "a. b"    -> ["a. ", "b"]          separator kept on the left segment
      "a. b. "  -> ["a. ", "b. "]        trailing separator, no empty tail
      ". a"     -> [". ", "a"]           leading separator is its own segment
      "a\n\nb"  -> ["a\n", "\n", "b"]    consecutive separators (sep="\n");
                                         the empty middle part becomes the
                                         bare separator, never an empty string
    """
    if sep not in text:
        return [text]

    parts = text.split(sep)
    # Every part except the last was followed by a separator in the original,
    # so give it back. The last part had nothing after it; drop it when empty
    # (i.e. when the text ended with the separator) so no empty segment is
    # emitted.
    segments = [part + sep for part in parts[:-1]]
    if parts[-1]:
        segments.append(parts[-1])
    return segments


def _greedy_pack(
    text: str, count_fn: Callable[[str], int], budget: int, depth: int = 0
) -> List[str]:
    """Divide `text` into ordered pieces of at most `budget` tokens.

    Lossless: `"".join(_greedy_pack(text, ...)) == text`. Each piece is a
    concatenation of consecutive verbatim segments, and the segments tile the
    input exactly, so nothing can be dropped between pieces.

    Greedy rather than balanced: fill each piece as full as it will go before
    starting the next. That keeps related lines together, which a balanced
    split would not, and it keeps the piece count minimal.
    """
    if count_fn(text) <= budget:
        return [text]
    if depth >= len(_SEPARATORS):
        return _split_by_chars(text, count_fn, budget)

    segments = _segments_keeping_separator(text, _SEPARATORS[depth])
    if len(segments) == 1:
        # This boundary does not occur in the text; try a finer one.
        return _greedy_pack(text, count_fn, budget, depth + 1)

    pieces: List[str] = []
    buffer = ""
    for segment in segments:
        # Plain concatenation -- the separator is already inside `segment`, so
        # there is nothing to reinsert and nothing to forget to reinsert.
        candidate = buffer + segment
        if count_fn(candidate) <= budget:
            buffer = candidate
            continue

        if buffer:
            pieces.append(buffer)
            buffer = ""

        if count_fn(segment) <= budget:
            buffer = segment
        else:
            # One segment is itself too large for the budget: recurse into it
            # at the next-finer boundary rather than emitting it oversized. The
            # segment still carries its own trailing separator, so this stays
            # lossless at every depth.
            pieces.extend(_greedy_pack(segment, count_fn, budget, depth + 1))

    if buffer:
        pieces.append(buffer)
    return pieces


def _tail_for_overlap(
    text: str, count_fn: Callable[[str], int], overlap_tokens: int
) -> str:
    """Roughly the last `overlap_tokens` tokens of `text`, cut at a line or word
    boundary so the carried context is readable rather than a half-word."""
    if overlap_tokens <= 0 or not text:
        return ""

    lo, hi, best = 0, len(text), len(text)
    while lo <= hi:
        mid = (lo + hi) // 2
        if count_fn(text[mid:]) <= overlap_tokens:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1

    tail = text[best:]
    # Prefer starting the carried context at a clean boundary. Only shortens
    # the tail, so it can never push the result over budget.
    for boundary in ("\n", " "):
        pos = tail.find(boundary)
        if 0 <= pos < len(tail) - 1:
            return tail[pos + 1:]
    return tail


def split_to_token_budget(
    text: str,
    count_fn: Callable[[str], int] | None = None,
    max_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    hard_limit: int = MODEL_CONTEXT_TOKENS,
) -> List[str]:
    """Split one oversized chunk into ordered pieces that each fit the model.

    `count_fn` is injectable so the packing logic can be tested without the
    real tokenizer (and so a caller that already has one can avoid loading a
    second). Defaults to the embedding tokenizer.

    Postconditions, both enforced by tests:

      * every returned piece measures <= `hard_limit` tokens under `count_fn`;
      * with `overlap_tokens == 0`, `"".join(pieces) == text` exactly --
        character for character, separators included.

    With a non-zero overlap the pieces deliberately overlap, so they no longer
    concatenate back to the input: each piece after the first is prefixed with
    a copy of the tail of its predecessor. Nothing original is *removed* by
    that -- the source content still appears in order across the pieces -- but
    the exact-concatenation property is only claimed for the zero-overlap case,
    because that is the only case where it is true.

    An earlier version of this docstring claimed concatenation "minus the
    overlap" reproduced the input. It did not: the packer split on separators
    with `str.split` and re-inserted them while packing, so any separator that
    fell between two *different* pieces was dropped. See
    `_segments_keeping_separator`.
    """
    # Validated on every call, including direct ones with explicit arguments.
    # The postcondition above is stated unconditionally, so it has to hold for
    # any argument combination a caller can pass -- not only for the module
    # defaults. Without this, split_to_token_budget(text, max_tokens=600,
    # hard_limit=512) returned a 550-token piece from the early return below
    # and quietly broke the guarantee.
    _validate_budget(max_tokens, overlap_tokens, hard_limit)

    counter = count_fn or count_tokens
    if not text:
        return []
    # Sound because _validate_budget has just established max_tokens <=
    # hard_limit, so anything at or under max_tokens is at or under hard_limit.
    if counter(text) <= max_tokens:
        return [text]

    # Pack to a reduced budget so the overlap prepended below still leaves the
    # finished piece inside max_tokens.
    content_budget = max(1, max_tokens - overlap_tokens)
    pieces = _greedy_pack(text, counter, content_budget)

    if overlap_tokens > 0 and len(pieces) > 1:
        with_overlap = [pieces[0]]
        for previous, piece in zip(pieces, pieces[1:]):
            tail = _tail_for_overlap(previous, counter, overlap_tokens)
            with_overlap.append(f"{tail}\n{piece}" if tail else piece)
        pieces = with_overlap

    # The guarantee. Everything above is a heuristic that is *expected* to land
    # inside the window; this is the step that makes it certain. Tokenization is
    # not additive across a join, so re-measure rather than assume.
    final: List[str] = []
    for piece in pieces:
        if counter(piece) <= hard_limit:
            final.append(piece)
        else:
            final.extend(_split_by_chars(piece, counter, hard_limit))
    return final


# --- chunk-list entry point ------------------------------------------------


def enforce_token_budget(
    chunks: List[dict],
    count_batch: Callable[[Sequence[str]], List[int]] | None = None,
    count_one: Callable[[str], int] | None = None,
    max_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    hard_limit: int = MODEL_CONTEXT_TOKENS,
) -> tuple[List[dict], dict]:
    """Subdivide any chunk that exceeds the model window. Returns (chunks, stats).

    Metadata is preserved verbatim on every piece (doc_type, source, file_name,
    page, ...); only `content` and `index` change.

    `index` is renumbered per source in emission order. It has to be: it is what
    compute_directed_edges uses to decide which concept comes *before* which in
    a file, so after subdivision the old numbering would contain duplicates and
    the reading-order arrows would be drawn from noise. Renumbering in emission
    order is a no-op for chunks that were not split, so unsplit uploads keep
    byte-identical indices to before this stage existed.
    """
    # Before the early-exit on empty input: a caller passing an invalid budget
    # should hear about it whether or not there happen to be chunks to process.
    # Otherwise the misconfiguration stays hidden until the first non-empty
    # upload, which may be in production.
    _validate_budget(max_tokens, overlap_tokens, hard_limit)

    if not chunks:
        return chunks, {
            "semantic_chunks": 0, "final_chunks": 0,
            "split_chunks": 0, "max_final_tokens": 0,
        }

    batch_counter = count_batch or count_tokens_batch
    single_counter = count_one or count_tokens

    lengths = batch_counter([c.get("content", "") for c in chunks])

    result: List[dict] = []
    split_count = 0
    for chunk, length in zip(chunks, lengths):
        if length <= hard_limit:
            result.append(chunk)
            continue

        split_count += 1
        # overlap_tokens is threaded through rather than left to the callee's
        # default, so the budget this function validated is the budget that is
        # actually applied.
        for piece in split_to_token_budget(
            chunk.get("content", ""),
            count_fn=single_counter,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            hard_limit=hard_limit,
        ):
            part = dict(chunk)
            part["content"] = piece
            result.append(part)

    # Renumber per source, in emission (reading) order.
    per_source: dict = {}
    for chunk in result:
        source = chunk.get("source", "")
        chunk["index"] = per_source.get(source, 0)
        per_source[source] = chunk["index"] + 1

    final_lengths = (
        batch_counter([c["content"] for c in result]) if split_count else lengths
    )
    stats = {
        "semantic_chunks": len(chunks),
        "final_chunks": len(result),
        "split_chunks": split_count,
        "max_final_tokens": max(final_lengths) if final_lengths else 0,
    }

    if split_count:
        # Counts only -- never chunk text. These logs go to the same place as
        # everything else and the indexed content is the user's source code.
        logger.info(
            "Token budget: %d semantic chunk(s) -> %d final; %d exceeded the "
            "%d-token window and were subdivided; longest final chunk %d tokens",
            stats["semantic_chunks"], stats["final_chunks"],
            stats["split_chunks"], hard_limit, stats["max_final_tokens"],
        )
    return result, stats
