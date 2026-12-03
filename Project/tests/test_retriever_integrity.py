"""The read path must refuse a mismatched index/metadata pair too.

`build_or_update_index` now guarantees consistency on the way in, but that is
only half of it: the retriever reads whatever is on disk, and a pair can also
become inconsistent through an interrupted write, a partial file copy, or a
restore from a stale backup. If the read path trusts what it finds, retrieval
silently attaches the wrong text to the right vector.

The cache matters here as much as the check. `load_index_and_meta` keeps parsed
indexes in memory for the life of the process, so caching a bad pair once would
serve wrong results until a restart.
"""

import os
import pickle
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from core.embedding import (  # noqa: E402
    IndexCorruptionError,
    IndexNotFoundError,
    build_or_update_index,
    load_index_from_supabase_if_needed,
)
from core.retriever import drop_index_cache, load_index_and_meta  # noqa: E402

DIM = 384
USER = "retriever_test_user"


class RetrieverIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="demistify-retriever-test-")
        self.cwd = os.getcwd()
        os.chdir(self.tmp)
        drop_index_cache()

        rng = np.random.default_rng(seed=7)
        chunks = [
            {"content": f"chunk {i}", "doc_type": "code", "source": "a.py", "index": i}
            for i in range(6)
        ]
        _, self.index_path, self.meta_path = build_or_update_index(
            rng.random((6, DIM)).astype("float32"), chunks, USER
        )

    def tearDown(self):
        drop_index_cache()
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_consistent_pair_loads(self):
        index, metadata = load_index_and_meta(self.index_path, self.meta_path)
        self.assertEqual(index.ntotal, 6)
        self.assertEqual(len(metadata), 6)

    def test_mismatched_pair_is_refused(self):
        with open(self.meta_path, "wb") as f:
            pickle.dump([{"content": "only one"}], f)
        with self.assertRaises(IndexCorruptionError):
            load_index_and_meta(self.index_path, self.meta_path)

    def test_a_refused_pair_is_not_cached(self):
        """A cached bad pair would be served for the life of the process, so the
        next read after a repair must go back to disk."""
        with open(self.meta_path, "wb") as f:
            pickle.dump([{"content": "only one"}], f)
        with self.assertRaises(IndexCorruptionError):
            load_index_and_meta(self.index_path, self.meta_path)

        # Repair by rebuilding the metadata to the right length.
        with open(self.meta_path, "wb") as f:
            pickle.dump(
                [{"content": f"chunk {i}", "doc_type": "code",
                  "source": "a.py", "index": i} for i in range(6)],
                f,
            )
        index, metadata = load_index_and_meta(self.index_path, self.meta_path)
        self.assertEqual((index.ntotal, len(metadata)), (6, 6))

    def test_non_list_metadata_is_refused(self):
        with open(self.meta_path, "wb") as f:
            pickle.dump({"not": "a list"}, f)
        with self.assertRaises(IndexCorruptionError):
            load_index_and_meta(self.index_path, self.meta_path)

    def test_unreadable_faiss_bytes_become_index_corruption(self):
        """Not a bare RuntimeError from FAISS. Left untyped it reached the
        router's generic handler and became 'Could not load your index. Please
        try again.' — advice that can never work for this condition."""
        with open(self.index_path, "wb") as f:
            f.write(b"this is definitely not a faiss index")
        with self.assertRaises(IndexCorruptionError) as ctx:
            load_index_and_meta(self.index_path, self.meta_path)
        self.assertIn("could not be read", str(ctx.exception))

    def test_unreadable_pickle_bytes_become_index_corruption(self):
        with open(self.meta_path, "wb") as f:
            f.write(b"\x80\x04 not a valid pickle stream at all")
        with self.assertRaises(IndexCorruptionError) as ctx:
            load_index_and_meta(self.index_path, self.meta_path)
        self.assertIn("could not be read", str(ctx.exception))

    def test_corruption_detail_does_not_echo_file_contents(self):
        """A metadata file is attacker-shaped bytes; its contents have no
        business in an exception message that may be logged or surfaced."""
        secret = b"\x80\x04SUPER_SECRET_MARKER_9f3a not a pickle"
        with open(self.meta_path, "wb") as f:
            f.write(secret)
        with self.assertRaises(IndexCorruptionError) as ctx:
            load_index_and_meta(self.index_path, self.meta_path)
        self.assertNotIn("SUPER_SECRET_MARKER", str(ctx.exception))

    def test_a_truncated_index_file_is_refused(self):
        with open(self.index_path, "rb") as f:
            good = f.read()
        with open(self.index_path, "wb") as f:
            f.write(good[: len(good) // 3])
        with self.assertRaises(IndexCorruptionError):
            load_index_and_meta(self.index_path, self.meta_path)


class LocalPairResolutionTests(unittest.TestCase):
    """`load_index_from_supabase_if_needed` decides which files to use, and its
    answer decides what the user is told.

    A half-present pair used to fall through to "no index found — upload
    something first", which sends a user who *did* upload off to redo an action
    whose half-written result is sitting on disk.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="demistify-pair-test-")
        self.cwd = os.getcwd()
        os.chdir(self.tmp)
        drop_index_cache()

        rng = np.random.default_rng(seed=11)
        chunks = [
            {"content": f"chunk {i}", "doc_type": "code", "source": "a.py", "index": i}
            for i in range(4)
        ]
        _, self.index_path, self.meta_path = build_or_update_index(
            rng.random((4, DIM)).astype("float32"), chunks, USER
        )

    def tearDown(self):
        drop_index_cache()
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_both_present_resolves_normally(self):
        index_path, meta_path = load_index_from_supabase_if_needed(USER)
        self.assertTrue(os.path.exists(index_path))
        self.assertTrue(os.path.exists(meta_path))

    def test_neither_present_is_not_found(self):
        with self.assertRaises(IndexNotFoundError):
            load_index_from_supabase_if_needed("a_user_with_no_index_at_all")

    def test_missing_metadata_is_corruption_not_absence(self):
        os.remove(self.meta_path)
        with self.assertRaises(IndexCorruptionError):
            load_index_from_supabase_if_needed(USER)

    def test_missing_index_is_corruption_not_absence(self):
        os.remove(self.index_path)
        with self.assertRaises(IndexCorruptionError):
            load_index_from_supabase_if_needed(USER)

    def test_corruption_is_not_a_subclass_of_not_found(self):
        """The router catches IndexNotFoundError first and answers 404. If
        corruption inherited from it, every corrupt index would be reported as
        'you haven't uploaded anything'."""
        self.assertFalse(issubclass(IndexCorruptionError, IndexNotFoundError))
        self.assertFalse(issubclass(IndexNotFoundError, IndexCorruptionError))


class FileSummaryContractTests(unittest.TestCase):
    """`/file-summary` must not report counts drawn from one half of a broken pair.

    Structural rather than behavioural: exercising the endpoint needs FastAPI,
    which is not installed in the sandbox this suite was written in. These
    assertions still catch the specific regression -- reinstating the
    metadata-only fallback -- and the endpoint itself is covered by a curl
    check in the native-Mac validation steps.
    """

    def setUp(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "routers", "query.py"), encoding="utf-8") as f:
            self.source = f.read()
        start = self.source.index("async def file_summary")
        self.body = self.source[start:]

    def test_no_metadata_only_fallback_remains(self):
        """The removed fallback unpickled meta.pkl directly when the paired
        read failed, so a user with an unreadable FAISS file saw a healthy file
        count for an index every query would refuse."""
        self.assertNotIn("pickle.load", self.body)
        self.assertNotIn("import pickle", self.source)

    def test_index_corruption_is_handled_before_the_generic_handler(self):
        self.assertIn("except IndexCorruptionError", self.body)
        corruption_at = self.body.index("except IndexCorruptionError")
        generic_at = self.body.index("except Exception")
        self.assertLess(
            corruption_at, generic_at,
            "a generic handler ahead of the typed one would swallow corruption",
        )

    def test_graph_data_answers_503_for_a_corrupt_index(self):
        graph = self.source[self.source.index("async def generate_graph"):
                            self.source.index("async def file_summary")]
        self.assertIn("except IndexCorruptionError", graph)
        self.assertIn("status_code=503", graph)


if __name__ == "__main__":
    unittest.main()
