"""FAISS index and metadata must never be served out of sync.

Row *i* of the index and entry *i* of the metadata list are the same chunk.
Nothing else ties a vector to its text, so a count mismatch means every result
is confidently wrong: search returns row 40, the UI renders metadata[40], and
there is no error anywhere to notice.

The previous code produced exactly that on a bad read -- it kept the existing
index, reset metadata to `[]`, and appended new chunks to both.

Every test runs inside its own temp directory (build_or_update_index writes to
`vectorstore/<user>` relative to the working directory), so the real
vectorstore is never read or written.
"""

import os
import pickle
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from core.embedding import (  # noqa: E402
    IndexCorruptionError,
    _load_existing_pair,
    _write_pair_atomically,
    build_or_update_index,
)

DIM = 384
USER = "test_user"


def vectors(n: int) -> np.ndarray:
    rng = np.random.default_rng(seed=n)
    return rng.random((n, DIM)).astype("float32")


def chunks(n: int, start: int = 0) -> list:
    return [
        {"content": f"chunk {start + i}", "doc_type": "code",
         "source": "a.py", "index": start + i}
        for i in range(n)
    ]


class IndexTestCase(unittest.TestCase):
    """Runs each test in a throwaway working directory."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="demistify-index-test-")
        self.cwd = os.getcwd()
        os.chdir(self.tmp)
        self.user_dir = os.path.join("vectorstore", USER)
        self.index_path = os.path.join(self.user_dir, "index.faiss")
        self.meta_path = os.path.join(self.user_dir, "meta.pkl")

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def read_meta(self):
        with open(self.meta_path, "rb") as f:
            return pickle.load(f)


class BuildAndUpdateTests(IndexTestCase):
    def test_first_build_writes_a_consistent_pair(self):
        count, index_path, meta_path = build_or_update_index(vectors(5), chunks(5), USER)
        self.assertEqual(count, 5)
        index, metadata = _load_existing_pair(index_path, meta_path)
        self.assertEqual(index.ntotal, 5)
        self.assertEqual(len(metadata), 5)

    def test_incremental_update_stays_consistent(self):
        build_or_update_index(vectors(5), chunks(5), USER)
        build_or_update_index(vectors(3), chunks(3, start=5), USER)
        index, metadata = _load_existing_pair(self.index_path, self.meta_path)
        self.assertEqual(index.ntotal, 8)
        self.assertEqual(len(metadata), 8)
        self.assertEqual(metadata[-1]["content"], "chunk 7")

    def test_every_metadata_entry_gets_an_id(self):
        build_or_update_index(vectors(4), chunks(4), USER)
        metadata = self.read_meta()
        ids = [m["id"] for m in metadata]
        self.assertEqual(len(set(ids)), 4)

    def test_empty_embeddings_are_a_no_op(self):
        self.assertEqual(build_or_update_index(np.empty((0, DIM), "float32"), [], USER),
                         (0, None, None))
        self.assertEqual(build_or_update_index(None, [], USER), (0, None, None))

    def test_mismatched_embeddings_and_chunks_are_refused_before_writing(self):
        with self.assertRaises(IndexCorruptionError):
            build_or_update_index(vectors(5), chunks(3), USER)
        self.assertFalse(os.path.exists(self.index_path),
                         "a refused write must not leave a partial index behind")

    def test_no_temp_or_backup_files_survive_a_successful_write(self):
        build_or_update_index(vectors(5), chunks(5), USER)
        leftovers = [f for f in os.listdir(self.user_dir)
                     if f.endswith((".tmp", ".bak"))]
        self.assertEqual(leftovers, [])


class CorruptionDetectionTests(IndexTestCase):
    def test_no_index_at_all_is_not_corruption(self):
        os.makedirs(self.user_dir, exist_ok=True)
        self.assertEqual(_load_existing_pair(self.index_path, self.meta_path), (None, None))

    def test_count_mismatch_is_detected(self):
        build_or_update_index(vectors(5), chunks(5), USER)
        # Simulate an interrupted write: metadata moved on, index did not.
        with open(self.meta_path, "wb") as f:
            pickle.dump(chunks(9), f)
        with self.assertRaises(IndexCorruptionError) as ctx:
            _load_existing_pair(self.index_path, self.meta_path)
        self.assertIn("mismatch", str(ctx.exception))

    def test_corrupt_metadata_is_never_paired_with_a_good_index(self):
        """The specific old behaviour this replaces: unreadable metadata used to
        be replaced with [] while the existing index was kept."""
        build_or_update_index(vectors(5), chunks(5), USER)
        with open(self.meta_path, "wb") as f:
            f.write(b"this is not a pickle")
        with self.assertRaises(IndexCorruptionError):
            _load_existing_pair(self.index_path, self.meta_path)

    def test_metadata_of_the_wrong_type_is_detected(self):
        build_or_update_index(vectors(5), chunks(5), USER)
        with open(self.meta_path, "wb") as f:
            pickle.dump({"not": "a list"}, f)
        with self.assertRaises(IndexCorruptionError):
            _load_existing_pair(self.index_path, self.meta_path)

    def test_corrupt_index_is_detected(self):
        build_or_update_index(vectors(5), chunks(5), USER)
        with open(self.index_path, "wb") as f:
            f.write(b"not a faiss index at all")
        with self.assertRaises(IndexCorruptionError):
            _load_existing_pair(self.index_path, self.meta_path)

    def test_half_present_pair_is_detected(self):
        build_or_update_index(vectors(5), chunks(5), USER)
        os.remove(self.meta_path)
        with self.assertRaises(IndexCorruptionError):
            _load_existing_pair(self.index_path, self.meta_path)

    def test_a_corrupt_pair_blocks_the_next_update_instead_of_compounding(self):
        """An update on top of corruption must fail, not append to a broken pair
        and call the result valid."""
        build_or_update_index(vectors(5), chunks(5), USER)
        with open(self.meta_path, "wb") as f:
            pickle.dump(chunks(2), f)
        with self.assertRaises(IndexCorruptionError):
            build_or_update_index(vectors(3), chunks(3, start=5), USER)


class WritePromotionTests(IndexTestCase):
    """Interruption safety of the two-file promotion.

    The invariant under test is not atomicity — two files cannot be swapped in
    one operation. It is that no interruption leaves a state
    `_load_existing_pair` would accept as valid. The dangerous one is
    *both live files missing*, because that reads as "this user has never
    uploaded anything" rather than as damage.
    """

    def new_index(self, n):
        import faiss
        idx = faiss.IndexFlatIP(DIM)
        idx.add(vectors(n))
        return idx

    def patched_replace(self, fail_on):
        """Return (patcher, state). `fail_on` is 1 or 2 — which promotion
        os.replace call should raise."""
        real_replace = os.replace
        state = {"calls": 0, "live_at_each_call": []}

        def flaky(src, dst):
            if str(src).endswith(".tmp"):
                state["calls"] += 1
                state["live_at_each_call"].append(
                    (os.path.exists(self.index_path), os.path.exists(self.meta_path))
                )
                if state["calls"] == fail_on:
                    raise OSError("simulated interruption")
            return real_replace(src, dst)

        return flaky, state, real_replace

    def test_failure_backing_up_the_previous_pair_leaves_it_intact(self):
        build_or_update_index(vectors(6), chunks(6), USER)
        original_meta = self.read_meta()

        with mock.patch("core.embedding.shutil.copy2", side_effect=OSError("no space")):
            with self.assertRaises(OSError):
                _write_pair_atomically(
                    self.new_index(20), chunks(20), self.index_path, self.meta_path
                )

        index, metadata = _load_existing_pair(self.index_path, self.meta_path)
        self.assertEqual((index.ntotal, len(metadata)), (6, 6))
        self.assertEqual(metadata, original_meta)
        self.assertEqual(
            [f for f in os.listdir(self.user_dir) if f.endswith((".tmp", ".bak"))], []
        )

    def test_failure_on_first_promotion_retains_the_old_pair(self):
        build_or_update_index(vectors(6), chunks(6), USER)
        original_meta = self.read_meta()

        flaky, state, real_replace = self.patched_replace(fail_on=1)
        os.replace = flaky
        try:
            with self.assertRaises(OSError):
                _write_pair_atomically(
                    self.new_index(20), chunks(20), self.index_path, self.meta_path
                )
        finally:
            os.replace = real_replace

        index, metadata = _load_existing_pair(self.index_path, self.meta_path)
        self.assertEqual((index.ntotal, len(metadata)), (6, 6))
        self.assertEqual(metadata, original_meta)

    def test_failure_on_second_promotion_restores_the_old_pair(self):
        """The worst case: halfway between the two files."""
        build_or_update_index(vectors(6), chunks(6), USER)
        original_meta = self.read_meta()

        flaky, state, real_replace = self.patched_replace(fail_on=2)
        os.replace = flaky
        try:
            with self.assertRaises(OSError):
                _write_pair_atomically(
                    self.new_index(20), chunks(20), self.index_path, self.meta_path
                )
        finally:
            os.replace = real_replace

        self.assertEqual(state["calls"], 2)
        index, metadata = _load_existing_pair(self.index_path, self.meta_path)
        self.assertEqual((index.ntotal, len(metadata)), (6, 6))
        self.assertEqual(metadata, original_meta)

    def test_the_live_pair_is_never_both_absent_during_promotion(self):
        """The specific hole this correction closes.

        The previous implementation moved BOTH old files to .bak before
        promoting anything. A crash in that window left neither live path
        present — and `_load_existing_pair` reads that as a brand-new user, so
        the interruption was undetectable and the index silently vanished.
        """
        build_or_update_index(vectors(6), chunks(6), USER)

        flaky, state, real_replace = self.patched_replace(fail_on=None)
        os.replace = flaky
        try:
            _write_pair_atomically(
                self.new_index(20), chunks(20), self.index_path, self.meta_path
            )
        finally:
            os.replace = real_replace

        self.assertEqual(state["calls"], 2)
        # At the moment of the first promotion both live files must still be
        # present; at the second, the index has been replaced and the metadata
        # is still the old one. Neither observation may be (False, False).
        self.assertEqual(state["live_at_each_call"][0], (True, True))
        self.assertNotIn((False, False), state["live_at_each_call"])

    def test_partial_promotion_with_no_previous_pair_is_not_silently_valid(self):
        """With nothing to roll back to, a half-written new pair must resolve to
        'no index' — which is the truth, and lets the user simply upload
        again — not to a lone file that some later reader might trust."""
        os.makedirs(self.user_dir, exist_ok=True)

        flaky, state, real_replace = self.patched_replace(fail_on=2)
        os.replace = flaky
        try:
            with self.assertRaises(OSError):
                _write_pair_atomically(
                    self.new_index(5), chunks(5), self.index_path, self.meta_path
                )
        finally:
            os.replace = real_replace

        self.assertEqual(_load_existing_pair(self.index_path, self.meta_path), (None, None))
        self.assertEqual(
            [f for f in os.listdir(self.user_dir) if f.endswith((".tmp", ".bak"))], []
        )

    def test_successful_write_leaves_no_stale_temp_or_backup_files(self):
        build_or_update_index(vectors(4), chunks(4), USER)
        _write_pair_atomically(
            self.new_index(9), chunks(9), self.index_path, self.meta_path
        )
        self.assertEqual(
            sorted(f for f in os.listdir(self.user_dir) if not f.endswith(".lock")),
            ["index.faiss", "meta.pkl"],
        )
        index, metadata = _load_existing_pair(self.index_path, self.meta_path)
        self.assertEqual((index.ntotal, len(metadata)), (9, 9))

    def test_inconsistent_pair_is_refused_before_promotion(self):
        build_or_update_index(vectors(4), chunks(4), USER)

        with self.assertRaises(IndexCorruptionError):
            _write_pair_atomically(
                self.new_index(10), chunks(4), self.index_path, self.meta_path
            )

        # The live pair is untouched, and no temp files are left lying around.
        index, metadata = _load_existing_pair(self.index_path, self.meta_path)
        self.assertEqual((index.ntotal, len(metadata)), (4, 4))
        self.assertEqual(
            [f for f in os.listdir(self.user_dir) if f.endswith((".tmp", ".bak"))], []
        )

    def test_non_list_metadata_is_refused_even_when_its_length_matches(self):
        """A count check alone is not enough. metadata[i] is the only thing
        tying vector i to its text, so the container has to be indexable by
        position — a dict of the right size would pass arithmetic and break
        every consumer."""
        build_or_update_index(vectors(3), chunks(3), USER)
        not_a_list = {"a": 1, "b": 2, "c": 3}  # len() == 3, same as the index

        with self.assertRaises(IndexCorruptionError) as ctx:
            _write_pair_atomically(
                self.new_index(3), not_a_list, self.index_path, self.meta_path
            )
        self.assertIn("dict", str(ctx.exception))

        index, metadata = _load_existing_pair(self.index_path, self.meta_path)
        self.assertEqual((index.ntotal, len(metadata)), (3, 3))


if __name__ == "__main__":
    unittest.main()
