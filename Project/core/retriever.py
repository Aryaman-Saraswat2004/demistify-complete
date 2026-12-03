import faiss
import logging
import pickle
import numpy as np
import os
import threading
import time
from collections import OrderedDict
from core.embedding import IndexCorruptionError
from core.models import get_embedder

logger = logging.getLogger(__name__)

# --- index cache -----------------------------------------------------------
#
# Deserializing the FAISS index and unpickling the metadata used to happen on
# *every* /graph-data request. On a laptop that's invisible; profiled
# historically on the former 0.1 vCPU hosted instance it was ~450-600ms of a
# ~500ms request -- 97% of
# server time, and roughly 20x the 24ms the same step costs locally. The
# actual search over a few thousand vectors is trivial by comparison; it was
# the repeated I/O + deserialize that dominated.
#
# So keep the parsed objects in memory, keyed by path *and* mtime: a re-upload
# rewrites both files, the mtime changes, and the stale entry is simply never
# hit again. That makes the cache self-invalidating without needing the upload
# path to know it exists.
#
# Capped, because a memory-constrained box cannot hold many and a per-user
# index is not tiny -- the historical target was 512 MB. LRU
# eviction keeps the working set to whoever is actually querying.
_MAX_CACHED_USERS = 4
_index_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
_cache_lock = threading.Lock()


def drop_index_cache() -> None:
    """Release every cached index. Called before an upload indexes new content:
    on a 512 MB instance the cache is a luxury that competes with the job
    actually running, and it will be repopulated on the next query anyway."""
    with _cache_lock:
        n = len(_index_cache)
        _index_cache.clear()
    if n:
        logger.info("Dropped %d cached index(es) to free memory for indexing", n)


def load_index_and_meta(index_path: str, meta_path: str):
    """Return (faiss_index, metadata), reading from disk only when the files
    are new or have changed since they were last read."""
    key = (
        index_path,
        meta_path,
        os.path.getmtime(index_path),
        os.path.getmtime(meta_path),
    )

    with _cache_lock:
        hit = _index_cache.get(key)
        if hit is not None:
            _index_cache.move_to_end(key)
            return hit

    # Read outside the lock: this is the slow part, and two concurrent misses
    # doing the work twice is cheaper than every request serializing behind
    # one mutex.
    #
    # Every way this can fail is corruption, so every way it can fail raises
    # the same typed error. An unreadable index or an unpicklable metadata file
    # left as a raw RuntimeError/UnpicklingError reached the router's generic
    # handler and became "Could not load your index. Please try again." --
    # advice that cannot work, for a condition retrying will never fix. The
    # detail stays short and structural: a pickle's contents are attacker-
    # shaped bytes and have no business in an exception message.
    try:
        index = faiss.read_index(index_path)
    except Exception as e:
        raise IndexCorruptionError(
            f"FAISS index at {index_path} could not be read ({type(e).__name__}). "
            "Rebuild the index for this user."
        ) from e

    try:
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)
    except Exception as e:
        raise IndexCorruptionError(
            f"metadata at {meta_path} could not be read ({type(e).__name__}). "
            "Rebuild the index for this user."
        ) from e

    # Row i of the index and entry i of the metadata are the same chunk. If the
    # counts disagree, that correspondence is broken and every result this
    # request returns would be text from the wrong chunk -- presented with no
    # indication anything is wrong. Refuse to serve from a mismatched pair, and
    # do not cache one. See core.embedding.IndexCorruptionError.
    if not isinstance(metadata, list) or index.ntotal != len(metadata):
        raise IndexCorruptionError(
            f"index/metadata mismatch for {index_path}: {index.ntotal} vectors "
            f"against {len(metadata) if isinstance(metadata, list) else 'non-list'} "
            "metadata entries. Rebuild the index for this user."
        )

    with _cache_lock:
        _index_cache[key] = (index, metadata)
        _index_cache.move_to_end(key)
        while len(_index_cache) > _MAX_CACHED_USERS:
            evicted, _ = _index_cache.popitem(last=False)
            logger.info("Index cache full, evicted %s", evicted[0])

    logger.info("Index cache miss, loaded %s (%d vectors)", index_path, index.ntotal)
    return index, metadata


INDEX_PATH = "vectorstore/index.faiss"
META_PATH = "vectorstore/meta.pkl"

# BGE models are trained asymmetrically: queries need this instruction prefix
# prepended before encoding, passages/chunks do not. Skipping it silently
# degrades retrieval quality without ever raising an error, so it's easy to
# miss -- keep it as a named constant instead of an inline literal.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# The index stores unit-normalized vectors (see embedding.build_or_update_index)
# behind IndexFlatIP, so a search score is a cosine similarity in [-1, 1], not
# an L2 distance. 0.2 is a principled floor, not a magic number: unrelated
# BGE-small chunk pairs cluster around 0.0-0.15 cosine similarity in practice,
# while genuinely related chunks sit at 0.3+. Below this, a result is closer
# to "matched by coincidence" than "relevant".
MIN_COSINE_SIMILARITY = 0.2

# --- query embedding cache -------------------------------------------------
#
# After the index cache above, profiling on the former hosted instance showed the
# *entire* remaining cost of a query was this single encode:
#
#   retrieve breakdown: index=0.000s embed=0.458s search=0.000s
#
# ~450ms to embed one short sentence, against ~8ms for the identical call on a
# laptop. Nothing is wrong with the model; that instance had 0.1 vCPU, and one
# BERT forward pass against a tenth of a core is simply what that costs.
#
# It can't be made cheaper, so instead don't do it twice. Two things in the
# demo path repeat a query string verbatim:
#   - the five one-click example queries on the query screen;
#   - re-running the *same* question under a different intent, which is the
#     whole point of the intent comparison (same question, same index,
#     different retrieval) and previously paid the 450ms again for an
#     embedding that could not have changed.
#
# Bounded because entries are 384 floats plus a string; 256 of them is trivial
# next to the model itself.
_MAX_CACHED_QUERIES = 256
_query_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
_query_cache_lock = threading.Lock()


def embed_query(query: str) -> np.ndarray:
    """Encode a search query, reusing a previous result when the exact same
    string has been seen before. Returns a normalized (1, dim) float32 array.

    A copy is returned because callers get a mutable array and faiss operates
    in place -- handing out the cached object itself would let one request
    corrupt the entry for every later one.
    """
    with _query_cache_lock:
        hit = _query_cache.get(query)
        if hit is not None:
            _query_cache.move_to_end(query)
            return hit.copy()

    emb = get_embedder().encode([BGE_QUERY_PREFIX + query]).astype("float32")
    faiss.normalize_L2(emb)

    with _query_cache_lock:
        _query_cache[query] = emb
        _query_cache.move_to_end(query)
        while len(_query_cache) > _MAX_CACHED_QUERIES:
            _query_cache.popitem(last=False)

    return emb.copy()


# The exact strings offered as one-click examples in
# frontend_app/src/components/QueryInterface.tsx. Embedded during startup
# warm-up so the most likely first click of a demo costs no encode at all.
# If the frontend list changes, this one should change with it -- being out of
# sync degrades to "no prewarm", never to a wrong answer.
EXAMPLE_QUERIES = [
    "How does the app explain a concept to the user?",
    "What happens end to end when a user submits a query?",
    "How does the retriever re-rank results by intent?",
    "How is reading order inferred between concepts?",
    "How is the FAISS index built and searched?",
]


def prewarm_example_queries() -> int:
    """Populate the query cache with the UI's example queries. Returns how
    many were embedded. Best-effort: never raise into startup."""
    warmed = 0
    for q in EXAMPLE_QUERIES:
        try:
            embed_query(q)
            warmed += 1
        except Exception as e:
            logger.warning("Prewarm failed for %r: %s", q, e)
    return warmed

def retrieve_relevant_chunks(query: str, intent: str, top_k: int = 30, index_path=INDEX_PATH, meta_path=META_PATH):
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise RuntimeError("Index or metadata not found.")

    # Cached (see load_index_and_meta) -- this is the step that dominated the
    # request on the former hosted instance.
    _t0 = time.perf_counter()
    index, metadata = load_index_and_meta(index_path, meta_path)
    _t_load = time.perf_counter()

    query_emb = embed_query(query)
    _t_embed = time.perf_counter()

    similarities, indices = index.search(query_emb, top_k * 2)  # get extra results for filtering
    _t_search = time.perf_counter()

    logger.info(
        "retrieve breakdown: index=%.3fs embed=%.3fs search=%.3fs",
        _t_load - _t0, _t_embed - _t_load, _t_search - _t_embed,
    )

    # Score boost based on intent
    intent_weights = {
        "code_to_doc": {"pdf": 2.0, "text": 2.0, "readme": 1.5, "code": 1.0},
        "doc_to_code": {"code": 2.0, "readme": 1.0, "pdf": 1.0, "text": 1.0}
    }

    weights = intent_weights.get(intent, {})
    scored = []

    for sim, idx in zip(similarities[0], indices[0]):
        if 0 <= idx < len(metadata):
            if sim < MIN_COSINE_SIMILARITY:
                continue
            chunk = dict(metadata[idx])
            doc_type = chunk.get("doc_type", "")
            boost = weights.get(doc_type, 1.0)
            score = float(sim) * boost  # higher cosine similarity is better
            # Downstream clustering/graph steps need the vector for this chunk
            # anyway (see core.clustering.cluster_chunks); IndexFlatIP.reconstruct
            # hands back the exact unit-normalized vector already stored at
            # index time, so nothing needs to be re-encoded later.
            chunk["embedding"] = index.reconstruct(int(idx))
            scored.append((score, chunk))

    # Sort by adjusted score (descending -- higher similarity first) and return top_k
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [item[1] for item in scored[:top_k]]

    return results
