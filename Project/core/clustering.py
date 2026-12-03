import hashlib
import logging
import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
from core.models import get_embedder
import re

logger = logging.getLogger(__name__)

def split_identifier(name):
    """Split CamelCase, PascalCase, snake_case, and numeric parts."""
    # Split on underscores first
    name = name.replace("_", " ")
    # Split camel/pascal case
    name = re.sub(r'(?<!^)(?=[A-Z])', ' ', name)
    return name

def clean_code_text_keep_comments(text):
    # Remove HTML/SVG tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Extract comments
    comments = re.findall(r'//.*|/\*[\s\S]*?\*/', text)
    comments_text = " ".join(comments)

    # Remove comments from main code
    code_without_comments = re.sub(r'//.*|/\*[\s\S]*?\*/', ' ', text)

    # Expanded stopwords: syntax, HTML/SVG markup, asset extensions, common dev terms
    code_stopwords = {
        "export", "default", "import", "from", "class", "interface", "extends",
        "implements", "function", "return", "const", "let", "var", "public",
        "private", "protected", "static", "new", "this", "super", "props",
        "state", "data", "get", "set", "update", "fetch", "details", "info",
        "value", "type", "name", "id", "text", "svg", "png", "jpg", "jpeg",
        "gif", "abs", "div", "span", "path", "fill", "stroke", "width", "height",
        "classname", "style", "null", "undefined", "true", "false", "async", "await"
    }

    # Tokenize identifiers (at least 3 characters)
    tokens = re.findall(r'[A-Za-z_]{3,}', code_without_comments)
    cleaned_tokens = []
    for t in tokens:
        split_t = split_identifier(t).lower().split()
        for word in split_t:
            if len(word) > 2 and word not in code_stopwords and not word.isdigit():
                cleaned_tokens.append(word)

    # Deduplicate while preserving order
    seen = set()
    deduped_tokens = [t for t in cleaned_tokens if not (t in seen or seen.add(t))]

    combined_text = comments_text + " " + " ".join(deduped_tokens)
    return combined_text.strip()

# Batch signature -> list of label lists. Labels are computed for all concepts
# in a graph at once (see _label_concepts), so the cache key has to cover the
# whole batch: the same chunk group can legitimately earn a different label
# depending on which sibling concepts it is being contrasted against.
_label_cache = {}

# Require a real word: at least three letters, letter-initial. Without this the
# default token pattern happily promotes "0x1f", "utf", and stray hex to labels.
_LABEL_TOKEN_PATTERN = r"(?u)\b[A-Za-z][A-Za-z]{2,}\b"


def _fallback_label_from_tokens(cleaned_texts, top_n=2):
    """Derive a label from the chunk content itself instead of a generic
    placeholder. Used when there is no contrast to compute against (a single
    concept) or when the text is too thin to have a distinctive vocabulary at
    all. "Most frequent non-trivial token" is still real signal pulled from the
    actual chunks, which reads far better on the demo screen than the literal
    string "Code Concept" repeated on every thin cluster."""
    tokens = " ".join(cleaned_texts).split()
    if not tokens:
        return ["Untitled Snippet"]
    freq = Counter(tokens)
    top = [word.title() for word, _ in freq.most_common(top_n)]
    return top if top else ["Untitled Snippet"]


def _label_concepts(concept_texts, top_n=3):
    """Label every concept in one pass using class-based TF-IDF.

    Each concept becomes a single document; TF-IDF is then computed *across
    concepts*. A term scores highly for a concept when it is frequent inside
    that concept and rare in its siblings -- which is precisely the question a
    label should answer: not "what is this cluster about" in isolation, but
    "what distinguishes this cluster from the others on screen". This is the
    same c-TF-IDF idea BERTopic uses for topic naming.

    It replaced a KeyBERT call. KeyBERT embeds every candidate n-gram and ranks
    them by cosine against the document embedding, which is a better method in
    the abstract but costs one embedding pass per candidate per concept. On the
    former 0.1 vCPU hosted instance, that measured in seconds per concept --
    it was the single most expensive step on the query path. c-TF-IDF is pure
    sklearn, runs in milliseconds, needs no model, and on this corpus produces
    labels of comparable quality because it is exploiting the same signal.

    `concept_texts` is a list (one entry per concept) of lists of chunk texts.
    Returns a list of label lists, positionally aligned with the input.
    """
    cleaned_per_concept = [
        [clean_code_text_keep_comments(t) for t in texts] for texts in concept_texts
    ]
    documents = [" ".join(cleaned).strip() for cleaned in cleaned_per_concept]

    def fallback_for(i):
        return _fallback_label_from_tokens(cleaned_per_concept[i])

    # One concept means there is nothing to contrast against, and TF-IDF
    # degenerates to term frequency. Say so explicitly rather than relying on
    # the degenerate case happening to work.
    if len(documents) < 2 or not any(documents):
        return [fallback_for(i) for i in range(len(documents))]

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=_LABEL_TOKEN_PATTERN,
        )
        matrix = vectorizer.fit_transform(documents)
        terms = np.asarray(vectorizer.get_feature_names_out())
    except ValueError as e:
        # Raised when every document is empty or entirely stopwords.
        logger.warning("c-TF-IDF labelling failed (%s); using frequency labels.", e)
        return [fallback_for(i) for i in range(len(documents))]

    labels = []
    for row in range(matrix.shape[0]):
        weights = matrix.getrow(row).toarray().ravel()
        ranked = np.argsort(weights)[::-1][:top_n]
        picked = [terms[i].title() for i in ranked if weights[i] > 0]
        labels.append(picked if picked else fallback_for(row))
    return labels


def extract_keywords(texts, top_n=3):
    """Label a single concept in isolation.

    Kept for the "too few chunks to cluster" path, where there is exactly one
    concept and therefore no sibling to contrast against. Everything else goes
    through _label_concepts.
    """
    cache_key = hashlib.sha256("\x1f".join(sorted(texts)).encode("utf-8")).hexdigest()
    if cache_key in _label_cache:
        return _label_cache[cache_key]

    cleaned_texts = [clean_code_text_keep_comments(t) for t in texts]
    label = _fallback_label_from_tokens(cleaned_texts, top_n=min(top_n, 2))
    _label_cache[cache_key] = label
    return label

# Cosine distance threshold for the Agglomerative fallback (average linkage).
# cosine_distance = 1 - cosine_similarity. retriever.MIN_COSINE_SIMILARITY (0.2)
# is the floor for "relevant enough to retrieve at all"; being in the same
# concept is a stricter bar than being merely relevant to the query, so this
# requires >=50% cosine similarity before two chunks are folded into one
# cluster. Tied to a real, nameable quantity instead of an unexplained 0.35
# on a PCA-reduced, not-yet-normalized space.
AGGLOMERATIVE_COSINE_DISTANCE_THRESHOLD = 0.5


def _split_embedding(chunk):
    """Pop a pre-computed embedding (attached by retriever.retrieve_relevant_chunks
    via index.reconstruct) off a chunk dict, returning (clean_chunk, vector_or_None).

    The clean copy -- with no numpy array inside it -- is what ends up in
    concept_nodes/layout and eventually the /graph-data JSON response. Leaving
    the embedding attached would break JSON serialization on the very last
    step of the query path and bloat the payload for a field the frontend
    never uses.
    """
    if "embedding" in chunk:
        chunk = dict(chunk)
        return chunk, np.asarray(chunk.pop("embedding"))
    return chunk, None


def _resolve_chunks_and_embeddings(chunks):
    """Split (chunk, embedding) pairs. If every chunk already carries an
    embedding (the normal path, from retrieve_relevant_chunks), skip the
    encoder entirely -- those vectors already live in the FAISS index,
    reconstructed via index.reconstruct(). Falls back to encoding only for
    chunks (or callers) that don't provide one."""
    embedder = None
    clean_chunks, vectors = [], []
    for chunk in chunks:
        clean, vector = _split_embedding(chunk)
        clean_chunks.append(clean)
        vectors.append(vector)

    missing_idx = [i for i, v in enumerate(vectors) if v is None]
    if missing_idx:
        embedder = embedder or get_embedder()
        encoded = embedder.encode([clean_chunks[i]["content"] for i in missing_idx])
        for i, vec in zip(missing_idx, encoded):
            vectors[i] = np.asarray(vec)

    return clean_chunks, np.vstack(vectors)


def cluster_chunks(chunks, min_cluster_size=2):
    if not chunks:
        return []

    clean_chunks, original_embeddings = _resolve_chunks_and_embeddings(chunks)

    if len(clean_chunks) <= min_cluster_size:
        print("⚠️ Not enough data for clustering, assigning all to one cluster.")

        texts = [chunk["content"] for chunk in clean_chunks]
        label = extract_keywords(texts)

        return [{
            "concept_id": "concept_0",
            "label": label,
            "chunks": clean_chunks,
            "embeddings": [e.tolist() for e in original_embeddings],
        }]

    # Reduce dimensions only for clustering. Keep this small (<=5): with the
    # ~15-30 chunks a single query retrieves, projecting into 10 dimensions
    # spreads points so thin that HDBSCAN's density estimate sees noise
    # almost everywhere -- min_cluster_size=3 against top_k=15 was sending
    # most points to the "unclustered" bucket for exactly this reason.
    n_components = max(2, min(5, len(clean_chunks) - 1, original_embeddings.shape[1]))
    reduced_embeddings = PCA(n_components=n_components).fit_transform(original_embeddings)

    # Try HDBSCAN first. This is scikit-learn's own implementation (available
    # since sklearn 1.3) rather than the standalone `hdbscan` package: same
    # algorithm and the same -1-means-noise convention, one fewer compiled
    # dependency to install and keep pinned.
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        metric="euclidean"
    )
    labels = clusterer.fit_predict(reduced_embeddings)

    # Fallback if clustering fails or most are noise
    if len(set(labels)) <= 1 or sum(l == -1 for l in labels) > len(labels) // 2:
        print("⚠️ Falling back to Agglomerative clustering")
        from sklearn.cluster import AgglomerativeClustering
        # Cluster on the original (unit-normalized) embeddings with true
        # cosine distance -- not the PCA-reduced euclidean space, which was
        # only ever an approximation and, pre-normalization, an unreliable
        # one. sklearn >=1.4 renamed `affinity` to `metric`; support both.
        try:
            clusterer = AgglomerativeClustering(
                distance_threshold=AGGLOMERATIVE_COSINE_DISTANCE_THRESHOLD,
                n_clusters=None,
                metric='cosine',
                linkage='average'
            )
            labels = clusterer.fit_predict(original_embeddings)
        except TypeError:
            clusterer = AgglomerativeClustering(
                distance_threshold=AGGLOMERATIVE_COSINE_DISTANCE_THRESHOLD,
                n_clusters=None,
                affinity='cosine',
                linkage='average'
            )
            labels = clusterer.fit_predict(original_embeddings)

    clustered = {}
    for idx, (label, chunk) in enumerate(zip(labels, clean_chunks)):
        key = f"concept_{label}" if label != -1 else "unclustered"
        if key not in clustered:
            clustered[key] = {"chunks": [], "embeddings": []}
        clustered[key]["chunks"].append(chunk)
        clustered[key]["embeddings"].append(original_embeddings[idx])  # keep full vector

    # Label every real concept in one c-TF-IDF pass so each label is computed
    # against its siblings (see _label_concepts). The "unclustered" bucket is
    # excluded from that contrast deliberately -- it is a grab-bag, not a topic,
    # so letting its vocabulary influence the others' IDF would be noise.
    real_ids = [cid for cid in clustered if cid != "unclustered"]

    batch_key = hashlib.sha256(
        "\x1e".join(
            "\x1f".join(sorted(c["content"] for c in clustered[cid]["chunks"]))
            for cid in real_ids
        ).encode("utf-8")
    ).hexdigest()

    if batch_key in _label_cache:
        computed_labels = _label_cache[batch_key]
    else:
        computed_labels = _label_concepts(
            [[c["content"] for c in clustered[cid]["chunks"]] for cid in real_ids]
        )
        _label_cache[batch_key] = computed_labels

    labels_by_id = dict(zip(real_ids, computed_labels))

    # Build concept nodes
    concept_nodes = []
    for concept_id, group in clustered.items():
        if concept_id == "unclustered":
            # Deliberate, named bucket rather than an accidental grey blob:
            # these chunks didn't cohere into a topic, which is itself useful
            # signal for the interviewer to see labeled honestly.
            label = ["Miscellaneous"]
        else:
            label = labels_by_id.get(concept_id) or ["Untitled Snippet"]
        concept_nodes.append({
            "concept_id": concept_id,
            "label": label,
            "chunks": group["chunks"],
            "embeddings": [e.tolist() for e in group["embeddings"]],
        })

    return concept_nodes

# Removed: compute_avg_doc_position / the "doc_type_position" field it fed.
# It was computed for every concept on every query and read by nothing --
# not graph_builder, not the routers, not the frontend. Reading order is
# derived in graph_builder.compute_directed_edges straight from each chunk's
# `index`, which is the real source of truth; this was a parallel, unused,
# and quietly incomplete version of the same idea (it silently ignored
# doc_type == "code" entirely).
