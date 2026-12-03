"""Pre-generate node explanations for the demo, once, ahead of time.

Why this exists
---------------
The explanation shown when you click a concept is the slowest and least
dependable thing in the app, and none of that is fixable at request time:

  * the free OpenRouter models measure 7-23s on a realistic prompt;
  * they rate-limit (HTTP 429) after one or two requests;
  * they sometimes return HTTP 200 with `content: null`, having spent the
    whole token budget on hidden reasoning;
  * and they get delisted without notice -- two of the three IDs this project
    shipped with started returning 404 between one session and the next.

No amount of model ordering or timeout tuning fixes a dependency that is
sometimes simply gone. But an explanation is a pure function of the chunk text
it was built from, so it only ever needs computing once. `core/explainer.py`
keys its cache on a hash of that text and persists it to
`vectorstore/explanations.json`, which means the work done here is permanent.

Run this once after indexing and before a demo. Every node click during the
demo is then a local dictionary lookup: instant, and incapable of failing or
rate-limiting in front of an audience.

Usage
-----
    python scripts/warm_explanations.py <user_id>

Re-running is cheap and safe: anything already cached is skipped, so this can
be re-run after adding content to fill in only what's new.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.classifier import classify_prompt
from core.clustering import cluster_chunks
from core.embedding import load_index_from_supabase_if_needed
from core.explainer import (
    ExplanationUnavailableError,
    _cache_key,
    _is_usable,
    summary_cache,
    summarize_concept,
)
from core.graph_builder import project_chunks_and_centroids
from core.retriever import EXAMPLE_QUERIES, retrieve_relevant_chunks


def warm(user_id: str) -> None:
    index_path, meta_path = load_index_from_supabase_if_needed(user_id)

    # Both intents, because the demo deliberately shows the same question
    # answered two ways -- and each produces a *different* set of concepts, so
    # each needs its own explanations warmed.
    intents = ["code_to_doc", "doc_to_code"]

    generated = skipped = failed = 0
    t_start = time.perf_counter()

    for query in EXAMPLE_QUERIES:
        for intent in intents:
            resolved = classify_prompt(query) if intent == "auto" else intent
            retrieved = retrieve_relevant_chunks(query, resolved, 15, index_path, meta_path)
            concepts = cluster_chunks(retrieved, min_cluster_size=2)
            layout = project_chunks_and_centroids(concepts)

            for concept in concepts:
                cid = concept["concept_id"]
                # Shape the payload exactly as the frontend does, so the hash
                # matches what a real click will look up. Anything else and
                # this warms entries nothing will ever hit.
                chunks = [c for c in layout["chunks"] if c["concept_id"] == cid]
                if not chunks:
                    continue

                # Same usability test the serving path applies, so a historical
                # too-short entry is re-generated here instead of being counted
                # as already warmed and left in place for the demo.
                if _is_usable(summary_cache.get(_cache_key(chunks))):
                    skipped += 1
                    continue

                label = concept["label"][0] if concept["label"] else cid
                print(f"  generating: {query[:38]:<38} [{intent:<12}] {label}", flush=True)
                try:
                    summarize_concept(chunks, concept_id=cid)
                except ExplanationUnavailableError as e:
                    failed += 1
                    print(f"    ^ FAILED ({e})", flush=True)
                else:
                    generated += 1
                # Space out requests: these endpoints 429 readily, and this
                # script is not in a hurry.
                time.sleep(2)

    elapsed = time.perf_counter() - t_start
    print(
        f"\nDone in {elapsed:.0f}s — {generated} generated, {skipped} already cached, "
        f"{failed} failed.\nCache: vectorstore/explanations.json ({len(summary_cache)} entries)"
    )
    if failed:
        print(
            "\nSome failed. That is expected with free-tier models — re-run this "
            "script and it will retry only the missing ones."
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        print("error: pass the Clerk user_id whose index should be warmed.")
        raise SystemExit(1)
    warm(sys.argv[1])
