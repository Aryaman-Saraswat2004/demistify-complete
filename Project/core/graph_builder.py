import numpy as np
import math
from sklearn.decomposition import PCA
from typing import List, Dict
from sklearn.metrics.pairwise import cosine_similarity

# Layout is PCA, always.
#
# This used to be PCA below 40 points and UMAP above it. UMAP was dropped
# entirely, for two reasons that happen to point the same way:
#
#   1. It was already the rare path. A single query's graph is top_k=15 chunks
#      plus a handful of centroids -- around 20 points -- so the PCA branch was
#      what actually ran on essentially every real request. UMAP was carrying
#      its cost without earning it.
#   2. umap-learn pulls in numba and llvmlite, whose JIT compile is a fixed
#      20-40s startup cost and roughly 100 MB of resident memory. On the former
#      512 MB hosted instance that was a meaningful fraction of the entire
#      budget, spent on a code path a demo query never reaches.
#
# PCA is also deterministic, which means the same query lays out the same way
# twice -- worth more in a live demo than manifold fidelity on 20 points.

def compute_centroid(vectors):
    return np.mean(vectors, axis=0)

def generate_equispaced_coords(n: int, radius: float = 1.0) -> List[List[float]]:
    """Generate equispaced (x, y) points on a circle."""
    if n == 1:
        return [[0.0, 0.0]]
    angle_step = 2 * math.pi / n
    return [
        [radius * math.cos(i * angle_step), radius * math.sin(i * angle_step)]
        for i in range(n)
    ]

def project_chunks_and_centroids(concepts: List[Dict]) -> Dict:
    all_chunk_embeddings = []
    all_chunk_info = []
    centroid_embeddings = []
    centroid_info = []

    for concept in concepts:
        concept_id = concept["concept_id"]
        chunks = concept["chunks"]
        embeddings = concept.get("embeddings")

        if embeddings is None:
            continue

        all_chunk_embeddings.extend(embeddings)
        all_chunk_info.extend([
            {
                "concept_id": concept_id,
                "type": "chunk",
                "chunk_index": i,
                "chunk_meta": chunks[i]
            } for i in range(len(chunks))
        ])

        centroid = compute_centroid(embeddings)
        centroid_embeddings.append(centroid)
        centroid_info.append({
            "concept_id": concept_id,
            "type": "centroid"
        })

    if not all_chunk_embeddings and not centroid_embeddings:
        return {
            "chunks": [],
            "centroids": []
        }

    try:
        all_embeddings = np.vstack(all_chunk_embeddings + centroid_embeddings)

        num_points = len(all_embeddings)
        if num_points < 3:
            raise ValueError("Too few points for a 2D projection")

        n_components = min(2, num_points, all_embeddings.shape[1])
        projections = PCA(n_components=n_components).fit_transform(all_embeddings)
        if n_components < 2:
            # PCA needs >=2 output dims for a 2D scatter; pad with zeros
            # in the pathological case of a single-dimension embedding.
            pad = np.zeros((num_points, 2 - n_components))
            projections = np.hstack([projections, pad])

        chunk_proj = projections[:len(all_chunk_embeddings)]
        centroid_proj = projections[len(all_chunk_embeddings):]

    except Exception as e:
        # Never return an empty canvas (CLAUDE.md). Fall back to laying the
        # chunks out on a circle so the graph still renders something honest.
        print(f"[WARNING] 2D projection failed, using circular layout: {e}")
        chunk_proj = np.array(generate_equispaced_coords(len(all_chunk_embeddings)))

        # Build a mapping from concept_id to list of chunk coordinates
        from collections import defaultdict
        concept_coords = defaultdict(list)
        for info, pt in zip(all_chunk_info, chunk_proj):
            concept_coords[info["concept_id"]].append(pt)

        # Compute centroid positions from chunk coordinates
        centroid_proj = []
        for c_info in centroid_info:
            coords = concept_coords.get(c_info["concept_id"], [])
            if coords:
                centroid_xy = np.mean(coords, axis=0)
            else:
                centroid_xy = np.array([0.0, 0.0])
            centroid_proj.append(centroid_xy)

    # Combine outputs
    chunk_points = [
        {**info, "x": float(pt[0]), "y": float(pt[1])}
        for info, pt in zip(all_chunk_info, chunk_proj)
    ]

    centroid_points = [
        {**info, "x": float(pt[0]), "y": float(pt[1])}
        for info, pt in zip(centroid_info, centroid_proj)
    ]

    return {
        "chunks": chunk_points,
        "centroids": centroid_points
    }

def compute_edges(concepts, top_n=3):
    """Semantic-similarity edges between concept centroids.

    Thresholding note (this is the interesting part): an *absolute* cosine
    cutoff does not discriminate here. Every concept in a graph is drawn from
    one corpus, so the centroids share vocabulary and register -- measured
    against this repo's own docs, all pairwise centroid similarities sit in
    roughly 0.63-0.85. The previous `similarity_threshold=0.2` therefore never
    excluded anything: 5 of 6 sampled queries produced a *complete* graph,
    every concept wired to every other, which tells the viewer nothing.

    So the cutoff is relative to this graph's own distribution instead: keep
    pairs that are more similar than average for this particular set of
    concepts. That is a claim about relative structure ("these two are closer
    than the corpus baseline") rather than an unanchored absolute number, and
    it adapts automatically to a corpus whose baseline similarity is higher or
    lower than this one's.

    Two guards on top of it, in priority order:
      - each concept always keeps its single strongest edge, so no node is
        ever orphaned (CLAUDE.md: never render a blank/disconnected graph);
      - at most `top_n` edges are added per concept, to cap visual density.
    """
    centroids = []
    id_map = []

    for c in concepts:
        emb = np.mean(c["embeddings"], axis=0)
        centroids.append(emb)
        id_map.append(c["concept_id"])
    if len(centroids) < 2:
        return []
    centroids = np.vstack(centroids)
    sim_matrix = cosine_similarity(centroids)

    n = len(centroids)
    # Upper-triangle pairwise similarities = this graph's own baseline.
    off_diagonal = [sim_matrix[i][j] for i in range(n) for j in range(i + 1, n)]
    threshold = float(np.mean(off_diagonal)) if off_diagonal else 0.0

    # `seen_pairs` holds plain (a, b) 2-tuples so membership checks actually
    # match. The previous version tested a 2-tuple against a set that only
    # ever contained 3-tuples (a, b, weight) -- `(a, b) not in edges` was
    # true unconditionally, so the dedup check never fired.
    seen_pairs = set()
    edges = []

    def add_pair(i, j, score):
        pair = tuple(sorted([id_map[i], id_map[j]]))
        if pair in seen_pairs:
            return False
        seen_pairs.add(pair)
        edges.append({"source": pair[0], "target": pair[1], "weight": float(score)})
        return True

    for i in range(n):
        sims = sim_matrix[i]
        ranked = sorted(
            [(j, sims[j]) for j in range(n) if j != i],
            key=lambda x: x[1],
            reverse=True
        )
        if not ranked:
            continue

        # Strongest neighbour is unconditional -- keeps every concept attached
        # to the graph even when its best match is below the mean.
        best_j, best_score = ranked[0]
        added = 1 if add_pair(i, best_j, best_score) else 0

        for j, score in ranked[1:]:
            if added >= top_n:
                break
            if score < threshold:
                break
            if add_pair(i, j, score):
                added += 1

    return edges

def compute_directed_edges(concepts, threshold=0):
    """
    Compute directed edges between concepts using detailed chunk positional info.
    Ensures only one direction between any two concepts: earlier -> later.
    """
    edges = []
    if not concepts:
        return []

    def get_earliest_position(concept, source):
        positions = []
        for chunk in concept["chunks"]:
            if chunk["source"] != source:
                continue

            if chunk["doc_type"] == "code":
                positions.append(chunk.get("index", 0))
            elif chunk["doc_type"] == "pdf":
                page = chunk.get("page", 0)
                idx = chunk.get("index", 0)
                positions.append(page * 1000 + idx)
            else:  # text/readme/plaintext
                positions.append(chunk.get("index", 0))

        return min(positions) if positions else None

    processed_pairs = set()

    for i, concept_a in enumerate(concepts):
        for j, concept_b in enumerate(concepts):
            if i == j:
                continue

            pair_key = tuple(sorted([concept_a["concept_id"], concept_b["concept_id"]]))
            if pair_key in processed_pairs:
                continue  # already decided direction for this pair

            sources_a = {c["source"] for c in concept_a["chunks"]}
            sources_b = {c["source"] for c in concept_b["chunks"]}
            common_sources = sources_a & sources_b

            chosen_edge = None

            for source in common_sources:
                pos_a = get_earliest_position(concept_a, source)
                pos_b = get_earliest_position(concept_b, source)

                if pos_a is None or pos_b is None:
                    continue

                if abs(pos_a - pos_b) > threshold:
                    if pos_a < pos_b:
                        chosen_edge = {
                            "source": concept_a["concept_id"],
                            "target": concept_b["concept_id"],
                            "source_file": source,
                            "weight": round(pos_b - pos_a, 2)
                        }
                    else:
                        chosen_edge = {
                            "source": concept_b["concept_id"],
                            "target": concept_a["concept_id"],
                            "source_file": source,
                            "weight": round(pos_a - pos_b, 2)
                        }
                    break  # once we have a temporal order, stop checking more sources

            if chosen_edge:
                edges.append(chosen_edge)
                processed_pairs.add(pair_key)

    return edges
