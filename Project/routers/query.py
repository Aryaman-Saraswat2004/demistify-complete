from fastapi import APIRouter, Body, HTTPException, Query
import logging
import time
from pydantic import BaseModel, Field
from typing import Literal
import os
from core.classifier import classify_prompt
from core.retriever import retrieve_relevant_chunks, load_index_and_meta
from core.clustering import cluster_chunks
from core.graph_builder import project_chunks_and_centroids, compute_edges, compute_directed_edges
from core.explainer import ExplanationUnavailableError, summarize_concept
from core.embedding import (
    load_index_from_supabase_if_needed,
    IndexCorruptionError,
    IndexNotFoundError,
)

logger = logging.getLogger(__name__)
router = APIRouter()

META_PATH = "vectorstore/meta.pkl"

class QueryInput(BaseModel):
    user_id: str
    # min_length=2 so a blank or single-character query is rejected by the
    # schema (422) rather than being embedded and clustered into a graph built
    # from nothing but the BGE instruction prefix. The UI already refuses to
    # submit an empty box, so this is about the API being honest on its own
    # rather than a reachable user bug.
    user_query: str = Field(..., min_length=2)
    intent: Literal["auto", "code_to_doc", "doc_to_code"]

@router.post("/graph-data")
async def generate_graph(data: QueryInput):
    user_id = data.user_id
    user_query = data.user_query
    intent = data.intent

    t_start = time.perf_counter()

    try:
        if intent == "auto":
            intent = classify_prompt(user_query)
        top_k = 15
        index_path, meta_path = load_index_from_supabase_if_needed(user_id)
        t_loaded = time.perf_counter()
        retrieved = retrieve_relevant_chunks(user_query, intent, top_k, index_path, meta_path)
        t_retrieved = time.perf_counter()
    except IndexNotFoundError:
        # Expected, common case: user hasn't uploaded anything yet for this
        # session. Typed 404 so the frontend can show an inline message
        # instead of a generic failure.
        raise HTTPException(
            status_code=404,
            detail="No indexed content found for this user. Upload a file or paste text first.",
        )
    except IndexCorruptionError as e:
        # Never fall through to "serve it anyway". A mismatched index/metadata
        # pair returns confident, well-formed answers about the wrong chunks,
        # which is worse than returning nothing. Logged in full; the user gets
        # the one action that fixes it.
        logger.error("Corrupt index for %s: %s", user_id, e)
        raise HTTPException(
            status_code=503,
            detail=(
                "Your index is inconsistent and can't be searched safely. "
                "Please re-upload your files to rebuild it."
            ),
        )
    except RuntimeError as e:
        # retrieve_relevant_chunks' own "not found" guard — defensive, since
        # load_index_from_supabase_if_needed should already have raised above.
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"/graph-data failed while loading/retrieving for {user_id}: {e}")
        raise HTTPException(status_code=503, detail="Could not load your index. Please try again.")

    # Note: no cleanup_user_vectorstore() call here anymore. It used to run
    # (and, when SUPABASE_ENABLED, re-download) on every single query — see
    # PLAN.md Phase 3. The index is small, local-disk state that's cheap to
    # keep around; there's no per-query reason to delete it.
    concepts = cluster_chunks(retrieved, min_cluster_size=2)
    t_clustered = time.perf_counter()
    layout = project_chunks_and_centroids(concepts)
    t_projected = time.perf_counter()
    edges = compute_edges(concepts, top_n=3)
    directed = compute_directed_edges(concepts)
    t_end = time.perf_counter()

    logger.info(
        "graph-data timing for %s: load=%.3fs retrieve=%.3fs cluster=%.3fs "
        "project=%.3fs edges=%.3fs total=%.3fs",
        user_id,
        t_loaded - t_start,
        t_retrieved - t_loaded,
        t_clustered - t_retrieved,
        t_projected - t_clustered,
        t_end - t_projected,
        t_end - t_start,
    )

    return {
        "intent": intent,
        "num_concepts": len(concepts),
        "concepts": [
            {
                "concept_id": c["concept_id"],
                "label": c["label"],
                "doc_type_distribution": get_doc_type_distribution(c["chunks"]),
                "num_chunks": len(c["chunks"])
            } for c in concepts
        ],
        "layout": layout,
        "edges": edges,
        "directed_edges": directed
    }

def get_doc_type_distribution(chunks):
    from collections import Counter
    return dict(Counter(c["doc_type"] for c in chunks))

# @router.post("/explain-node")
# async def explain_node(
#     chunks: list = Body(...),
#     label: list[str] = Body(default=[])
# ):
#     explanation = summarize_concept(chunks)
#     return {
#         "label": label,
#         "explanation": explanation
#     }

@router.post("/concept-summary")
async def get_concept_summary(
    concept_id: str = Body(...),
    chunks: list = Body(...),
    label: list[str] = Body(default=[])
):
    try:
        explanation = summarize_concept(chunks, concept_id=concept_id)
    except ExplanationUnavailableError as e:
        # 503, not 500: the request was valid and the app is healthy; the
        # optional LLM dependency is missing or every configured model failed.
        # The frontend prefetches one of these per concept on every graph
        # render, so an unconfigured key used to produce a burst of 500s with
        # stack traces. The detail is short and safe -- no key, no upstream
        # response body.
        logger.warning("Explanation unavailable for %s: %s", concept_id, e)
        raise HTTPException(
            status_code=503,
            detail="Explanation is temporarily unavailable. Please try again shortly.",
        )
    return {
        "concept_id": concept_id,
        "label": label,
        "explanation": explanation
    }

# @router.post("/refresh-summary")
# async def refresh_concept_summary(
#     concept_id: str = Body(...),
#     chunks: list = Body(...),
#     label: list[str] = Body(default=[])
# ):
#     explanation = summarize_concept(chunks, label, concept_id=concept_id, force=True)
#     return {
#         "concept_id": concept_id,
#         "label": label,
#         "explanation": explanation
#     }

# What this endpoint reports when it has nothing it can honestly count.
#
# Zero rather than an error status on purpose: the frontend polls this every 3s
# while indexing runs, and "no files yet" is the ordinary state for most of that
# time. A 5xx here would turn a normal poll into an error the UI has to special-
# case. Corruption is logged, and /graph-data is where the user is told.
_NO_FILES = {
    "total_unique_files": 0,
    "code_files_count": 0,
    "doc_files_count": 0,
    # Chunk count, not just file count. File names are the wrong unit for
    # progress: /upload-text always labels its content "pasted_text", and a
    # re-uploaded archive repeats names it already has, so appending real
    # content can leave total_unique_files unchanged. Zero here for every
    # no-index / corrupt / unreadable case, exactly like the other counts --
    # a partial count from half a broken pair would be worse than none.
    "total_chunks": 0,
}


@router.get("/file-summary")
async def file_summary(user_id: str = Query(...)):
    try:
        index_path, meta_path = load_index_from_supabase_if_needed(user_id)
    except IndexCorruptionError as e:
        logger.error("Corrupt index for %s, reporting no files: %s", user_id, e)
        return _NO_FILES
    except Exception:
        # IndexNotFoundError and friends: the ordinary "hasn't uploaded yet"
        # case, and not worth a log line on a 3-second poll.
        return _NO_FILES

    if not os.path.exists(meta_path):
        return _NO_FILES

    # Read through the same mtime-keyed cache the query path uses rather than
    # unpickling again here. This endpoint fires on every mount of the query
    # screen, so it was repeating exactly the deserialize work that the cache
    # exists to avoid -- and after an upload it shares the invalidation, so the
    # refreshed file counts are still correct.
    #
    # There is deliberately no "read the metadata alone" fallback any more.
    # It looked harmless -- metadata is all this endpoint needs to count files --
    # but it meant a user whose FAISS side was unreadable saw a healthy file
    # summary from one half of a pair while /graph-data refused every query
    # against the other. Reporting counts for an index that cannot be searched
    # is worse than reporting none: it points away from the actual problem.
    try:
        _, metadata = load_index_and_meta(index_path, meta_path)
    except IndexCorruptionError as e:
        logger.error("Corrupt index for %s, reporting no files: %s", user_id, e)
        return _NO_FILES
    except Exception as e:
        # Anything else (a stat racing an in-flight write, say) is transient.
        # The poll will come back in three seconds.
        logger.warning("Could not read index for %s: %s", user_id, e)
        return _NO_FILES

    unique_sources = set()
    code_files = set()
    doc_files = set()

    for chunk in metadata:
        source = chunk.get("source")
        doc_type = chunk.get("doc_type")
        if source:
            unique_sources.add(source)

            if doc_type == "code":
                code_files.add(source)
            else:
                # Everything the chunker emits that isn't code is documentation:
                # "pdf", "readme", and "text" (the doc_type process_plaintext
                # assigns, e.g. pasted content or a doc sent through
                # /upload-text). The previous condition also required the
                # source to end in .pdf/.md, so a README indexed via
                # /upload-text -- doc_type "text", source "README.md" -- was
                # counted in the total but in neither column, and the UI showed
                # "12 files / 11 code / 0 documentation".
                doc_files.add(source)

    return {
        "total_unique_files": len(unique_sources),
        "code_files_count": len(code_files),
        "doc_files_count": len(doc_files),
        # Derived from the same validated pair already loaded above -- no second
        # unpickle, and no chunk content or metadata is exposed, only the count.
        "total_chunks": len(metadata),
    }

@router.get("/keep-alive")
async def health_check():
    return {"status": "ok"}