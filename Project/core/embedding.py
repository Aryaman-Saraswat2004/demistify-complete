import faiss
import numpy as np
import uuid
import pickle
import os
import shutil
import logging
from core.supabase import supabase, SUPABASE_ENABLED
from core.models import get_embedder
from filelock import FileLock

logger = logging.getLogger(__name__)

# Path to save index and metadata
INDEX_PATH = "vectorstore/index.faiss"
META_PATH = "vectorstore/meta.pkl"

# Create directory if missing
os.makedirs("vectorstore", exist_ok=True)

def embed_chunks(chunks):
    if not chunks:
        return []
    model = get_embedder()
    texts = [chunk["content"] for chunk in chunks]
    # batch_size is clamped inside the embedder (core/models.py) -- the value
    # here is an upper bound, not a request. Left large so a machine with room
    # can use it; a memory-constrained container quietly caps it. The historical
    # 512 MB hosted target was the original motivation for that clamp.
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=False)
    return np.asarray(embeddings, dtype="float32")

class IndexCorruptionError(Exception):
    """The stored index and its metadata do not agree, or one of them is unreadable.

    Row *i* of the FAISS index and entry *i* of the metadata list are the same
    chunk -- that positional correspondence is the only thing tying a vector to
    the text it was built from. If the two files disagree, every retrieval is
    silently wrong: search returns row 40, metadata[40] is a different chunk,
    and the UI confidently displays a well-formed answer about the wrong part of
    the codebase. There is no error, no empty result, nothing to notice.

    This is raised rather than repaired because there is no safe repair. The
    previous code, on failing to read the metadata, kept the existing index and
    reset metadata to `[]` -- then appended the new chunks to both. That
    produces exactly the mismatch described above and calls it success.
    """


def _load_existing_pair(index_path: str, meta_path: str):
    """Load a stored (index, metadata) pair, or return (None, None) if the user
    has none yet. Raises IndexCorruptionError if a pair exists but is not sound.

    "Sound" means all three of: the index parses, the metadata unpickles into a
    list, and `index.ntotal == len(metadata)`. A half-present pair (one file
    missing while the other has content) is corruption too -- it is what an
    interrupted write leaves behind.
    """
    has_index = os.path.exists(index_path) and os.path.getsize(index_path) > 0
    has_meta = os.path.exists(meta_path) and os.path.getsize(meta_path) > 0

    if not has_index and not has_meta:
        return None, None

    if has_index != has_meta:
        raise IndexCorruptionError(
            f"index/metadata pair is incomplete (index present: {has_index}, "
            f"metadata present: {has_meta}). The last write was interrupted."
        )

    try:
        index = faiss.read_index(index_path)
    except Exception as e:
        raise IndexCorruptionError(f"FAISS index at {index_path} could not be read: {e}") from e

    try:
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)
    except Exception as e:
        raise IndexCorruptionError(f"metadata at {meta_path} could not be read: {e}") from e

    if not isinstance(metadata, list):
        raise IndexCorruptionError(
            f"metadata at {meta_path} is {type(metadata).__name__}, expected list."
        )

    if index.ntotal != len(metadata):
        raise IndexCorruptionError(
            f"index/metadata mismatch: {index.ntotal} vectors but "
            f"{len(metadata)} metadata entries. Retrieval would attach the "
            "wrong text to the wrong vector."
        )

    return index, metadata


def _write_pair_atomically(index, metadata, index_path: str, meta_path: str):
    """Promote a new (index, metadata) pair into place, or leave the old one intact.

    Two files cannot be swapped in one filesystem operation, so this cannot be
    perfectly atomic. What it *can* guarantee -- and what actually matters -- is
    that no interruption ever leaves a state that `_load_existing_pair` would
    accept as valid:

      1. write both to temp files and verify the pair reads back consistently,
         so a bad write never reaches the real paths at all;
      2. COPY the current pair to .bak, leaving the live pair in place;
      3. os.replace both temp files over the live paths;
      4. on failure, restore from .bak (or, when there was no previous pair,
         remove whatever partial output landed);
      5. delete the .bak copies.

    Step 2 is a copy, not a move, and that is the whole correction over the
    first version of this function. Moving both files aside first opened a
    window in which *neither* live path existed -- and `_load_existing_pair`
    reads "no index and no metadata" as "this user has never uploaded
    anything", which is the one interruption that would NOT have been
    detectable. Copying means the live pair is only ever replaced, never
    absent, so the worst reachable state is a half-new pair, whose counts
    disagree and which the load path refuses loudly.

    Moving was chosen originally to avoid copying a large file, and the cost of
    copying instead is worth stating accurately rather than waving away.

    An earlier version of this comment claimed MAX_CHUNKS_PER_UPLOAD caps the
    index at ~2 MB. That is wrong. MAX_CHUNKS_PER_UPLOAD caps a single *upload*
    at 1,500 chunks; the index is append-only across uploads, so a user who
    uploads repeatedly accumulates well past that. The real cost of the copy
    therefore scales with the user's accumulated index, not with one upload.

    It is still the right trade today, and here is the honest version of why:
    demo indexes are small, and the copy buys the failure semantics above,
    which are the entire point of the function. But it compounds with something
    already on the critical path -- indexing rewrites the complete FAISS pair
    once per 256-chunk slice -- so for a large accumulated index this becomes
    real, repeated I/O rather than a rounding error. Whether that matters is a
    measurement question, deferred to the performance phase along with the
    slicing itself. Neither is changed here.
    """
    tmp_index = index_path + ".tmp"
    tmp_meta = meta_path + ".tmp"
    bak_index = index_path + ".bak"
    bak_meta = meta_path + ".bak"

    def _quiet_remove(*paths):
        for path in paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                logger.warning("Could not remove %s", path)

    faiss.write_index(index, tmp_index)
    with open(tmp_meta, "wb") as f:
        pickle.dump(metadata, f)

    # Verify what was actually written, not what we believe we wrote. This is
    # the step that stops a truncated or short-written file from ever becoming
    # the live index.
    try:
        verify = faiss.read_index(tmp_index)
        with open(tmp_meta, "rb") as f:
            verify_meta = pickle.load(f)
    except Exception as e:
        _quiet_remove(tmp_index, tmp_meta)
        raise IndexCorruptionError(
            f"refusing to promote a pair that does not read back: {e}"
        ) from e

    # `isinstance` as well as the count. A non-list whose len() happens to
    # match would satisfy an arithmetic check and then break every consumer
    # that indexes into it -- and metadata[i] is the only thing tying a vector
    # to its text.
    if not isinstance(verify_meta, list) or verify.ntotal != len(verify_meta):
        _quiet_remove(tmp_index, tmp_meta)
        raise IndexCorruptionError(
            f"refusing to promote an inconsistent pair: wrote {verify.ntotal} "
            f"vectors against {type(verify_meta).__name__} of length "
            f"{len(verify_meta) if hasattr(verify_meta, '__len__') else 'unknown'}."
        )
    del verify, verify_meta

    had_previous = os.path.exists(index_path) and os.path.exists(meta_path)
    if had_previous:
        try:
            shutil.copy2(index_path, bak_index)
            shutil.copy2(meta_path, bak_meta)
        except Exception:
            # Nothing has been touched yet -- the live pair is exactly as it
            # was. Refuse the update rather than proceeding without a way back.
            _quiet_remove(tmp_index, tmp_meta, bak_index, bak_meta)
            raise

    try:
        os.replace(tmp_index, index_path)
        os.replace(tmp_meta, meta_path)
    except Exception:
        if had_previous:
            # Put the previous, known-good pair back. Never delete a valid
            # index because an update failed.
            for src, dst in ((bak_index, index_path), (bak_meta, meta_path)):
                try:
                    if os.path.exists(src):
                        shutil.copy2(src, dst)
                except OSError:
                    logger.error("Rollback failed restoring %s", dst)
        else:
            # There was no previous pair, so a partial promotion would leave a
            # lone index (or lone metadata) file. `_load_existing_pair` does
            # treat that as corruption rather than as valid, but "this user has
            # no index" is the truthful state and the one that lets them simply
            # upload again.
            _quiet_remove(index_path, meta_path)
        raise
    finally:
        _quiet_remove(tmp_index, tmp_meta)

    _quiet_remove(bak_index, bak_meta)


def build_or_update_index(embeddings, chunks, user_id: str):
    # Validate embeddings
    if embeddings is None or len(embeddings) == 0:
        return 0, None, None

    embeddings = np.array(embeddings).astype("float32")
    # BGE is trained for cosine similarity. Normalize once here, at storage
    # time, so every vector that ever comes back out of the index (via
    # search() or reconstruct()) is already unit-length -- callers never have
    # to remember to normalize themselves. Paired with IndexFlatIP below,
    # inner product on unit vectors == cosine similarity.
    faiss.normalize_L2(embeddings)

    # Prepare user-specific paths
    user_dir = os.path.join("vectorstore", user_id)
    os.makedirs(user_dir, exist_ok=True)
    index_path = os.path.join(user_dir, "index.faiss")
    meta_path = os.path.join(user_dir, "meta.pkl")
    lock_path = os.path.join(user_dir, "index.lock")

    # File lock to avoid concurrent writes
    with FileLock(lock_path):
        index, metadata = _load_existing_pair(index_path, meta_path)
        if index is None:
            index = faiss.IndexFlatIP(embeddings.shape[1])
            metadata = []

        # Add new chunks and embeddings
        ids = [str(uuid.uuid4()) for _ in range(len(embeddings))]
        for i, chunk in enumerate(chunks):
            metadata.append({
                "id": ids[i],
                **chunk
            })

        index.add(embeddings)

        if index.ntotal != len(metadata):
            # Caller passed mismatched embeddings and chunks. Refuse before
            # anything reaches disk.
            raise IndexCorruptionError(
                f"refusing to write: {index.ntotal} vectors against "
                f"{len(metadata)} metadata entries."
            )

        _write_pair_atomically(index, metadata, index_path, meta_path)

    return len(embeddings), index_path, meta_path


class IndexNotFoundError(Exception):
    """Raised when no index exists for a user, locally or (if enabled) remotely.

    A typed exception so callers (routers) can return a clean 404 instead of
    letting a raw network/IO error bubble up as an opaque 500.
    """


def clear_vectorstore(user_id: str):
    # Local deletion
    local_path = os.path.join("vectorstore", user_id)
    if os.path.exists(local_path):
        shutil.rmtree(local_path)

    if not SUPABASE_ENABLED:
        return True

    # Supabase deletion (optional if remote storage used)
    bucket = supabase.storage.from_("faiss-indexes")
    paths_to_delete = [f"{user_id}/index.faiss", f"{user_id}/meta.pkl"]
    try:
        # Remove only existing files in Supabase
        bucket.remove(paths_to_delete)
        return True
    except Exception as e:
        logger.error(f"Supabase deletion failed for {user_id}: {e}")
        return False

def load_index_from_supabase_if_needed(user_id: str):
    user_dir = f"vectorstore/{user_id}"
    index_path = os.path.join(user_dir, "index.faiss")
    meta_path = os.path.join(user_dir, "meta.pkl")

    has_index = os.path.exists(index_path)
    has_meta = os.path.exists(meta_path)

    # If both files exist, skip download. Their *contents* are validated later,
    # by the read path; this function only resolves which files to use.
    if has_index and has_meta:
        return index_path, meta_path

    # Exactly one present is corruption, not absence.
    #
    # The distinction decides what the user is told. "No index found -- upload
    # something first" (404) is wrong and unhelpful for a user who *did* upload
    # and whose index was damaged by an interrupted write; it sends them to
    # re-do an action whose result is sitting right there, half-written. Say
    # what actually happened instead, and let the router turn it into the
    # rebuild instruction.
    if has_index != has_meta:
        raise IndexCorruptionError(
            f"index/metadata pair for user '{user_id}' is incomplete "
            f"(index present: {has_index}, metadata present: {has_meta}). "
            "The last write was interrupted; rebuild the index."
        )

    if not SUPABASE_ENABLED:
        # Local mode: there is nowhere else to look. Fail clearly instead of
        # trying to reach a Supabase client that doesn't exist.
        raise IndexNotFoundError(
            f"No index found for user '{user_id}'. Upload content first."
        )

    os.makedirs(user_dir, exist_ok=True)
    bucket = supabase.storage.from_("faiss-indexes")

    try:
        # Download from Supabase
        index_bytes = bucket.download(f"{user_id}/index.faiss")
        meta_bytes = bucket.download(f"{user_id}/meta.pkl")
    except Exception as e:
        raise IndexNotFoundError(
            f"No index found for user '{user_id}' locally or in Supabase."
        ) from e

    with open(index_path, "wb") as f:
        f.write(index_bytes)

    with open(meta_path, "wb") as f:
        f.write(meta_bytes)

    return index_path, meta_path

def save_index_to_supabase(user_id: str, index_path: str, meta_path: str):
    if not SUPABASE_ENABLED:
        return

    folder = f"{user_id}/"
    bucket = supabase.storage.from_("faiss-indexes")

    #Uses HTTP PUT Request, Modifies or creates if not present
    with open(index_path, "rb") as index_file:
        bucket.update(folder + "index.faiss", index_file, {"content-type": "application/octet-stream"})

    with open(meta_path, "rb") as meta_file:
        bucket.update(folder + "meta.pkl", meta_file, {"content-type": "application/octet-stream"})

def cleanup_user_vectorstore(user_id: str):
    path = f"vectorstore/{user_id}"
    if os.path.exists(path):
        shutil.rmtree(path)
