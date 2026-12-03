"""The indexing-progress contract, on both sides of the wire.

The defect this covers was not a crash. Every piece worked in isolation:
/upload queued chunks, /file-summary reported files, the tracker polled. But the
UNIT was wrong. Progress was measured in unique file NAMES, and two ordinary
actions append real content without changing any name:

  * pasted text is always labelled "pasted_text", so a second paste adds chunks
    under a source the index already has;
  * re-uploading an archive repeats filenames already present.

In both cases total_unique_files never moves, so the tracker waits for growth
that will never arrive and then reports a timeout for an upload that in fact
succeeded. Chunk count moves whenever chunks are appended, which is why the
contract is now expressed in chunks.

Two further problems are covered here:

  * the baseline was read AFTER the upload POST returned, so a small job could
    finish inside that gap and be missed entirely;
  * the single status element lived inside the files-only branch of the
    files/text conditional, so pasted-text uploads ran the tracker while the
    user was looking at a view that could not display it -- and the pasted-text
    copy explicitly tells them to wait for it.

The backend half is exercised for real against a fixture index. The frontend
half is asserted against the source, deliberately: adding a JavaScript test
framework to this project for one component would mean a new toolchain, new
pinned dependencies and a second test runner, all to check facts that are
plainly visible in the file.
"""

import asyncio
import os
import pickle
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from core.embedding import build_or_update_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIM = 384
USER = "progress_contract_user"


def _vectors(n: int) -> np.ndarray:
    return np.random.default_rng(seed=n).random((n, DIM)).astype("float32")


def _chunks(n: int, source: str = "a.py", doc_type: str = "code") -> list:
    return [
        {"content": f"chunk {i}", "doc_type": doc_type, "source": source, "index": i}
        for i in range(n)
    ]


try:
    from routers.query import _NO_FILES, file_summary
    _ROUTER_IMPORTABLE = True
except Exception:  # pragma: no cover - only when FastAPI is absent
    _ROUTER_IMPORTABLE = False


@unittest.skipUnless(_ROUTER_IMPORTABLE, "routers.query needs FastAPI installed")
class FileSummaryChunkCountTests(unittest.TestCase):
    """/file-summary must report a chunk count, and never a partial one."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cwd = os.getcwd()
        os.chdir(self.tmp)          # build_or_update_index writes ./vectorstore/<user>

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_no_files_sentinel_includes_total_chunks_zero(self):
        """The no-index / corrupt / unreadable answer must carry the new field.

        A response missing it would make the frontend read `undefined`, and
        `undefined ?? 0` would silently become a baseline of 0 -- which then
        looks like "the whole index still has to be built"."""
        self.assertIn("total_chunks", _NO_FILES)
        self.assertEqual(_NO_FILES["total_chunks"], 0)

    def test_existing_fields_are_unchanged(self):
        """The field is additive. Any existing consumer keeps working."""
        for key in ("total_unique_files", "code_files_count", "doc_files_count"):
            self.assertIn(key, _NO_FILES)
            self.assertEqual(_NO_FILES[key], 0)

    def test_total_chunks_is_the_metadata_length(self):
        build_or_update_index(_vectors(7), _chunks(7), USER)
        summary = asyncio.run(file_summary(user_id=USER))
        self.assertEqual(summary["total_chunks"], 7)
        self.assertEqual(summary["total_unique_files"], 1)
        self.assertEqual(summary["code_files_count"], 1)
        self.assertEqual(summary["doc_files_count"], 0)

    def test_chunks_grow_when_file_count_does_not(self):
        """The exact case the old tracker could not see.

        Append more chunks under a source name the index already holds -- what
        a second pasted-text upload does -- and the file count is identical
        while the chunk count moves."""
        build_or_update_index(_vectors(4), _chunks(4, source="pasted_text",
                                                   doc_type="text"), USER)
        first = asyncio.run(file_summary(user_id=USER))

        build_or_update_index(_vectors(5), _chunks(5, source="pasted_text",
                                                   doc_type="text"), USER)
        second = asyncio.run(file_summary(user_id=USER))

        self.assertEqual(first["total_unique_files"], second["total_unique_files"],
                         "the file count is expected NOT to move here")
        self.assertGreater(second["total_chunks"], first["total_chunks"],
                           "chunk count must move when chunks are appended")
        self.assertEqual(second["total_chunks"], 9)

    def test_corrupt_pair_reports_zero_chunks_not_a_partial_count(self):
        """A count from half a broken pair points away from the real problem."""
        build_or_update_index(_vectors(6), _chunks(6), USER)
        meta_path = os.path.join("vectorstore", USER, "meta.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump(_chunks(3), f)      # now disagrees with the FAISS side

        summary = asyncio.run(file_summary(user_id=USER))
        self.assertEqual(summary["total_chunks"], 0)
        self.assertEqual(summary["total_unique_files"], 0)

    def test_missing_index_reports_zero_chunks(self):
        summary = asyncio.run(file_summary(user_id="nobody_has_this_id"))
        self.assertEqual(summary["total_chunks"], 0)


class FileSummarySourceContractTests(unittest.TestCase):
    """Structural guards on the endpoint, independent of FastAPI."""

    def setUp(self):
        with open(os.path.join(ROOT, "routers", "query.py"), encoding="utf-8") as f:
            self.source = f.read()
        self.body = self.source[self.source.index("async def file_summary"):]

    def test_total_chunks_comes_from_the_already_loaded_metadata(self):
        """Derived from the pair the endpoint already validated -- not a second
        unpickle, and not a raw directory read."""
        self.assertIn("len(metadata)", self.body)
        self.assertNotIn("pickle.load", self.body)
        self.assertNotIn("import pickle", self.source)

    def test_no_chunk_content_is_exposed(self):
        """Only a count. The endpoint polls every few seconds; returning chunk
        text would put the corpus on the wire repeatedly for no reason."""
        returned = self.body[self.body.index("return {"):]
        for leak in ('"chunks"', '"metadata"', '"content"', 'chunk["content"]'):
            self.assertNotIn(leak, returned)


class FrontendProgressContractTests(unittest.TestCase):
    """The browser half of the same contract, asserted against the source."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(ROOT, "frontend_app", "src", "components", "FileUpload.tsx")
        with open(path, encoding="utf-8") as f:
            cls.src = f.read()
        cls.lines = cls.src.splitlines()

    def test_progress_reads_total_chunks(self):
        self.assertIn("total_chunks", self.src)

    def test_progress_no_longer_depends_on_the_file_count(self):
        """total_unique_files may still be displayed elsewhere, but it must not
        be what completion is judged by."""
        reader = self.src[self.src.index("const readIndexedChunks"):]
        reader = reader[:reader.index("};")]
        self.assertIn("total_chunks", reader)
        self.assertNotIn("total_unique_files", reader)

    def test_baseline_is_captured_before_the_upload_post(self):
        """Reading it afterwards races the background worker: a small job can
        finish in the gap, and the tracker then sees no growth at all."""
        for marker in ("const baselineChunks = (await readIndexedChunks()) ?? 0;",):
            self.assertIn(marker, self.src)
        # file path
        base = self.src.index("const baselineChunks")
        post = self.src.index("/upload`", base)
        self.assertLess(base, post, "baseline must precede the file upload POST")
        # pasted-text path
        base2 = self.src.index("const baselineChunks", base + 1)
        post2 = self.src.index("/upload-text`", base2)
        self.assertLess(base2, post2, "baseline must precede the text upload POST")

    def test_returned_num_chunks_forms_the_target(self):
        self.assertIn("num_chunks", self.src)
        self.assertIn("baselineChunks + queuedChunks", self.src)

    def test_pasted_text_uses_the_same_mechanism(self):
        text_fn = self.src[self.src.index("const handleTextSubmit"):]
        self.assertIn("readIndexedChunks", text_fn)
        self.assertIn("showQueuedBadge(queuedChunks, baselineChunks + queuedChunks)", text_fn)

    def test_zero_chunk_upload_does_not_start_an_impossible_wait(self):
        """A successful queue can legitimately report zero chunks: nothing
        rejects an empty file or an archive with no indexable members."""
        badge = self.src[self.src.index("const showQueuedBadge"):]
        badge = badge[:badge.index("\n  };")]
        self.assertIn("queuedChunks <= 0", badge)
        self.assertIn("Nothing to index", badge)

    def test_exactly_one_index_status_block(self):
        self.assertEqual(self.src.count("{indexStatus && ("), 1)

    def test_index_status_is_outside_the_files_only_branch(self):
        """It must render in the text view too -- the pasted-text copy tells the
        user to wait for it."""
        start = next(i for i, l in enumerate(self.lines) if "activeTab === 'files' ? (" in l)
        els = next(i for i, l in enumerate(self.lines) if i > start and l.strip() == ") : (")
        end = next(i for i, l in enumerate(self.lines) if i > els and l.strip() == ")}")
        status = next(i for i, l in enumerate(self.lines) if "{indexStatus && (" in l)
        self.assertFalse(start < status < els, "status is trapped in the files branch")
        self.assertGreater(status, end, "status must sit after the files/text branch")

    def test_timeout_does_not_claim_done(self):
        tracker = self.src[self.src.index("const trackIndexing"):]
        tracker = tracker[:tracker.index("\n  };")]
        tail = tracker[tracker.index("for (let poll"):]
        self.assertIn("Still indexing", tail)


if __name__ == "__main__":
    unittest.main()
