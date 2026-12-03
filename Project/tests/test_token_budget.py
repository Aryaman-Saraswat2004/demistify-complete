"""Token-safe chunking: no emitted chunk may exceed the model's context window.

Two layers, deliberately separated:

  * the packing logic, tested against an injected counter so it runs anywhere
    and the arithmetic is exact and readable;
  * the hard postcondition, tested against the *real* BGE tokenizer, because
    "every chunk fits" is only a guarantee if it is checked with the tokenizer
    the embedder actually uses. That test skips if the tokenizer cannot be
    loaded (no model cache, no network) rather than passing vacuously.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import token_budget  # noqa: E402
from core.token_budget import (  # noqa: E402
    MODEL_CONTEXT_TOKENS,
    OVERLAP_TOKENS,
    TARGET_CHUNK_TOKENS,
    TokenBudgetConfigError,
    TokenBudgetUnavailableError,
    _segments_keeping_separator,
    _validate_budget,
    enforce_token_budget,
    get_length_tokenizer,
    split_to_token_budget,
)


def words(text: str) -> int:
    """Stand-in tokenizer: one token per whitespace-separated word.

    Makes every expectation below checkable by hand, which a real subword
    tokenizer does not.
    """
    return len(text.split())


class SplitToTokenBudgetTests(unittest.TestCase):
    def test_short_text_is_returned_unchanged(self):
        text = "def add(a, b):\n    return a + b"
        self.assertEqual(split_to_token_budget(text, words, max_tokens=100), [text])

    def test_empty_text_produces_nothing(self):
        self.assertEqual(split_to_token_budget("", words, max_tokens=100), [])

    def test_long_text_is_split_and_every_piece_fits(self):
        text = "\n\n".join(f"paragraph {i} " + "word " * 40 for i in range(20))
        pieces = split_to_token_budget(text, words, max_tokens=100, overlap_tokens=0)
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertLessEqual(words(piece), MODEL_CONTEXT_TOKENS)
            self.assertLessEqual(words(piece), 100)

    def test_content_is_preserved_in_order(self):
        """Splitting divides; it must never discard.

        NOTE: this assertion is deliberately weak and is kept only as a
        smoke test. Comparing `.split()` output normalizes away exactly the
        separators that the R3 defect deleted, so it passed against a splitter
        that was dropping ". " between pieces. `LosslessSplittingTests` below
        is the assertion that actually holds the line, on raw strings.
        """
        original = " ".join(f"w{i}" for i in range(500))
        pieces = split_to_token_budget(original, words, max_tokens=50, overlap_tokens=0)
        self.assertEqual(" ".join(pieces).split(), original.split())

    def test_prefers_blank_line_boundaries(self):
        """Two paragraphs that each fit should split between them, not mid-line."""
        para_a = "alpha " * 40
        para_b = "beta " * 40
        pieces = split_to_token_budget(
            f"{para_a.strip()}\n\n{para_b.strip()}", words, max_tokens=50, overlap_tokens=0
        )
        self.assertEqual(len(pieces), 2)
        self.assertNotIn("beta", pieces[0])
        self.assertNotIn("alpha", pieces[1])

    def test_overlap_carries_context_without_breaking_the_budget(self):
        text = "\n".join(f"line{i} padding padding padding" for i in range(120))
        pieces = split_to_token_budget(text, words, max_tokens=60, overlap_tokens=10)
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertLessEqual(words(piece), MODEL_CONTEXT_TOKENS)
        # Something from the tail of piece 0 should reappear at the head of 1.
        tail_words = set(pieces[0].split()[-12:])
        head_words = set(pieces[1].split()[:12])
        self.assertTrue(tail_words & head_words)

    def test_pathological_single_line_still_fits(self):
        """A minified bundle on one line has no separator at any level. The
        character fallback must still bound it -- and must not lose content."""
        blob = "x" * 5000  # one 'word', so `words` counts it as a single token

        def chars(text):
            return len(text)

        pieces = split_to_token_budget(blob, chars, max_tokens=100, overlap_tokens=0)
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertLessEqual(chars(piece), 100)
        self.assertEqual("".join(pieces), blob)


class EnforceTokenBudgetTests(unittest.TestCase):
    def counts(self, texts):
        return [words(t) for t in texts]

    def test_chunks_within_the_window_are_untouched(self):
        chunks = [
            {"content": "short one", "doc_type": "code", "source": "a.py", "index": 0},
            {"content": "short two", "doc_type": "code", "source": "a.py", "index": 1},
        ]
        result, stats = enforce_token_budget(
            chunks, count_batch=self.counts, count_one=words
        )
        self.assertEqual([c["content"] for c in result], ["short one", "short two"])
        self.assertEqual(stats["split_chunks"], 0)
        self.assertEqual([c["index"] for c in result], [0, 1])

    def test_oversized_chunk_is_subdivided(self):
        big = " ".join(f"w{i}" for i in range(2000))
        chunks = [{"content": big, "doc_type": "code", "source": "big.py", "index": 0}]
        result, stats = enforce_token_budget(
            chunks, count_batch=self.counts, count_one=words,
            max_tokens=100, hard_limit=120,
        )
        self.assertGreater(stats["split_chunks"], 0)
        self.assertGreater(len(result), 1)
        for chunk in result:
            self.assertLessEqual(words(chunk["content"]), 120)
        self.assertEqual(stats["max_final_tokens"], max(words(c["content"]) for c in result))

    def test_metadata_is_preserved_on_every_piece(self):
        big = " ".join(f"w{i}" for i in range(1000))
        chunks = [{
            "content": big, "doc_type": "pdf", "source": "docs/report.pdf",
            "file_name": "report.pdf", "page": 7, "index": 3,
        }]
        result, _ = enforce_token_budget(
            chunks, count_batch=self.counts, count_one=words,
            max_tokens=100, hard_limit=120,
        )
        self.assertGreater(len(result), 1)
        for chunk in result:
            self.assertEqual(chunk["doc_type"], "pdf")
            self.assertEqual(chunk["source"], "docs/report.pdf")
            self.assertEqual(chunk["file_name"], "report.pdf")
            self.assertEqual(chunk["page"], 7)

    def test_index_is_unique_and_ordered_per_source(self):
        """compute_directed_edges reads `index` to decide which concept comes
        first in a file. After subdivision it must stay a strict order, per
        source, or reading-order arrows are drawn from duplicates."""
        big = " ".join(f"w{i}" for i in range(600))
        chunks = [
            {"content": big, "doc_type": "code", "source": "a.py", "index": 0},
            {"content": "tail of a", "doc_type": "code", "source": "a.py", "index": 1},
            {"content": big, "doc_type": "code", "source": "b.py", "index": 0},
        ]
        result, _ = enforce_token_budget(
            chunks, count_batch=self.counts, count_one=words,
            max_tokens=100, hard_limit=120,
        )
        for source in ("a.py", "b.py"):
            indices = [c["index"] for c in result if c["source"] == source]
            self.assertEqual(indices, sorted(indices))
            self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(indices[0], 0)

    def test_empty_input(self):
        result, stats = enforce_token_budget([])
        self.assertEqual(result, [])
        self.assertEqual(stats["final_chunks"], 0)


class FailClosedTests(unittest.TestCase):
    """Measurement uses the exact tokenizer or it does not happen.

    An estimate calibrated on English prose and Python says nothing about
    minified JS, CJK, or base64 -- so approximating would downgrade the
    advertised guarantee from "verified" to "probably", silently, on exactly
    the inputs most likely to break it.
    """

    def setUp(self):
        self.saved = token_budget._tokenizer
        token_budget._tokenizer = None

    def tearDown(self):
        token_budget._tokenizer = self.saved

    def test_unavailable_tokenizer_raises_rather_than_estimating(self):
        with mock.patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")):
            with self.assertRaises(TokenBudgetUnavailableError):
                get_length_tokenizer()

    def test_counting_raises_when_the_tokenizer_is_unavailable(self):
        with mock.patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")):
            with self.assertRaises(TokenBudgetUnavailableError):
                token_budget.count_tokens("some text")
            with self.assertRaises(TokenBudgetUnavailableError):
                token_budget.count_tokens_batch(["some text"])

    def test_enforce_raises_rather_than_passing_chunks_through_unverified(self):
        chunks = [{"content": "x " * 5000, "doc_type": "code",
                   "source": "a.py", "index": 0}]
        with mock.patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")):
            with self.assertRaises(TokenBudgetUnavailableError):
                enforce_token_budget(chunks)

    def test_no_character_estimate_remains_in_the_module(self):
        """A chars-per-token constant is the shape of the fallback that was
        removed; its reappearance would silently restore fail-open."""
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "core", "token_budget.py",
        )
        with open(path, encoding="utf-8") as f:
            source = f.read()
        self.assertNotIn("_FALLBACK_CHARS_PER_TOKEN", source)
        self.assertNotIn("_estimate_tokens", source)

    def test_failure_is_not_cached_so_a_transient_outage_can_recover(self):
        """A cold cache plus one network blip must not disable indexing until
        the backend is restarted."""
        with mock.patch("huggingface_hub.snapshot_download", side_effect=OSError("blip")):
            with self.assertRaises(TokenBudgetUnavailableError):
                get_length_tokenizer()
        # No patch this time: the real tokenizer must still be reachable.
        self.assertIsNotNone(get_length_tokenizer())


def chars(text: str) -> int:
    """Character counter. Makes the losslessness budgets below exact and
    readable — a word counter cannot express "split between these two
    characters", which is where separator loss lives."""
    return len(text)


class LosslessSplittingTests(unittest.TestCase):
    """Splitting must divide, never delete.

    Every assertion here compares **raw strings**. The pre-existing
    `test_content_is_preserved_in_order` compared `.split()` output, which
    normalizes away whitespace and punctuation runs — i.e. precisely the
    characters that were being lost — so it passed throughout the defect.
    """

    def assert_lossless(self, original, max_tokens, counter=chars, hard_limit=10_000):
        pieces = split_to_token_budget(
            original, counter, max_tokens=max_tokens, overlap_tokens=0,
            hard_limit=hard_limit,
        )
        self.assertGreater(len(pieces), 1, "budget did not actually force a split")
        self.assertEqual(
            "".join(pieces), original,
            "pieces do not reassemble into the exact original",
        )
        for piece in pieces:
            self.assertLessEqual(counter(piece), max_tokens)
        return pieces

    # --- A. the architect's exact counterexample --------------------------

    def test_period_space_separator_survives_a_split(self):
        """R2 produced ['aaaaa', 'bbbbb'] here: the '. ' belonged to neither
        piece and was silently gone."""
        original = "aaaaa. bbbbb"
        pieces = split_to_token_budget(original, chars, max_tokens=7,
                                       overlap_tokens=0, hard_limit=12)
        self.assertEqual("".join(pieces), original)
        self.assertIn(". ", "".join(pieces))
        self.assertEqual(pieces, ["aaaaa. ", "bbbbb"])

    # --- B/C/D. each natural boundary ------------------------------------

    def test_blank_line_boundary_is_lossless(self):
        original = "\n\n".join(f"paragraph {i} body text" for i in range(8))
        self.assert_lossless(original, max_tokens=60)

    def test_newline_boundary_is_lossless(self):
        original = "\n".join(f"line {i} with some content" for i in range(20))
        self.assert_lossless(original, max_tokens=60)

    def test_sentence_boundary_is_lossless(self):
        original = ". ".join(f"sentence number {i} of the paragraph" for i in range(12))
        self.assert_lossless(original, max_tokens=70)

    def test_space_boundary_is_lossless(self):
        original = " ".join(f"token{i}" for i in range(60))
        self.assert_lossless(original, max_tokens=40)

    # --- E. trailing delimiters ------------------------------------------

    def test_trailing_delimiters_are_preserved(self):
        base = ". ".join(f"sentence {i} of this text" for i in range(10))
        for suffix in (". ", "\n", "\n\n", " ", "\n\n\n"):
            with self.subTest(suffix=repr(suffix)):
                self.assert_lossless(base + suffix, max_tokens=70)

    def test_leading_delimiters_are_preserved(self):
        base = ". ".join(f"sentence {i} of this text" for i in range(10))
        for prefix in (". ", "\n", "\n\n", " "):
            with self.subTest(prefix=repr(prefix)):
                pieces = self.assert_lossless(prefix + base, max_tokens=70)
                self.assertTrue(pieces[0].startswith(prefix[0]))

    # --- F. repeated separators / empty segments -------------------------

    def test_consecutive_separators_are_preserved(self):
        """A `split()` implementation drops the delimiter around an empty
        segment without leaving any trace that it did."""
        original = "alpha\n\n\n\nbeta\n\n\n\ngamma\n\n\n\ndelta\n\n\n\nepsilon"
        self.assert_lossless(original, max_tokens=12)

    def test_runs_of_spaces_are_preserved(self):
        original = "word     " * 20
        pieces = self.assert_lossless(original, max_tokens=25)
        self.assertEqual("".join(pieces).count(" "), original.count(" "))

    def test_mixed_consecutive_separators_are_preserved(self):
        original = "a. . b\n\n\nc.  d\n\ne. . . f"
        pieces = split_to_token_budget(original, chars, max_tokens=8,
                                       overlap_tokens=0, hard_limit=10_000)
        self.assertEqual("".join(pieces), original)

    def test_text_that_is_only_separators_is_preserved(self):
        original = "\n\n\n\n\n\n\n\n\n\n\n\n"
        pieces = split_to_token_budget(original, chars, max_tokens=3,
                                       overlap_tokens=0, hard_limit=10_000)
        self.assertEqual("".join(pieces), original)

    # --- G. character fallback -------------------------------------------

    def test_character_fallback_remains_lossless(self):
        original = "x" * 500  # no separator at any level
        pieces = split_to_token_budget(original, chars, max_tokens=40,
                                       overlap_tokens=0, hard_limit=10_000)
        self.assertGreater(len(pieces), 1)
        self.assertEqual("".join(pieces), original)

    # --- I. realistic code and documentation -----------------------------

    REALISTIC_CODE = '''\
def build_index(chunks, user_id):
    """Build a FAISS index from chunks.

    Notes. The index is append-only. Metadata order matters.
    """
    vectors = []
    for chunk in chunks:
        text = chunk["content"].strip()
        if not text:
            continue
        vectors.append(embed(text))

    if not vectors:
        return None

    index = faiss.IndexFlatIP(384)
    index.add(numpy.asarray(vectors, dtype="float32"))
    return index
'''

    REALISTIC_DOC = """\
# Architecture

The backend chunks source files, embeds them, and stores vectors in FAISS.

## Retrieval

Queries are embedded with the same model. Results are re-ranked by intent.
Cosine similarity below 0.2 is treated as noise. That threshold is empirical.

## Notes

Indexing runs in the background.  Progress is polled every three seconds.
"""

    def test_realistic_code_sample_is_lossless(self):
        original = self.REALISTIC_CODE * 3
        self.assert_lossless(original, max_tokens=200)

    def test_realistic_documentation_sample_is_lossless(self):
        original = self.REALISTIC_DOC * 3
        self.assert_lossless(original, max_tokens=200)

    def test_realistic_samples_are_lossless_across_many_budgets(self):
        """Different budgets force the split onto different separator levels,
        so the property has to hold at each of them, not just one."""
        for original in (self.REALISTIC_CODE * 2, self.REALISTIC_DOC * 2):
            for max_tokens in (30, 60, 120, 250, 400):
                with self.subTest(max_tokens=max_tokens, kind=original[:12]):
                    pieces = split_to_token_budget(
                        original, chars, max_tokens=max_tokens,
                        overlap_tokens=0, hard_limit=10_000,
                    )
                    self.assertEqual("".join(pieces), original)
                    for piece in pieces:
                        self.assertLessEqual(len(piece), max_tokens)

    # --- overlap path: nothing original is deleted -----------------------

    def test_with_overlap_no_original_content_is_deleted(self):
        """Overlap duplicates context, so exact concatenation no longer holds.
        What must still hold is that every piece of the zero-overlap split is
        present, in order, inside the overlapped output."""
        original = self.REALISTIC_DOC * 3
        plain = split_to_token_budget(original, chars, max_tokens=200,
                                      overlap_tokens=0, hard_limit=10_000)
        overlapped = split_to_token_budget(original, chars, max_tokens=200,
                                           overlap_tokens=20, hard_limit=10_000)
        self.assertEqual(len(plain), len(overlapped))
        for plain_piece, overlap_piece in zip(plain, overlapped):
            self.assertIn(plain_piece, overlap_piece)

    def test_overlap_pieces_still_respect_the_hard_limit(self):
        original = self.REALISTIC_CODE * 3
        pieces = split_to_token_budget(original, chars, max_tokens=200,
                                       overlap_tokens=20, hard_limit=512)
        for piece in pieces:
            self.assertLessEqual(len(piece), 512)


class SeparatorSegmentationTests(unittest.TestCase):
    """The primitive underneath the fix, tested directly on its edge cases."""

    def test_join_reproduces_the_input(self):
        cases = [
            ("a. b", ". ", ["a. ", "b"]),
            ("a. b. ", ". ", ["a. ", "b. "]),
            (". a", ". ", [". ", "a"]),
            ("a\n\nb", "\n", ["a\n", "\n", "b"]),
            ("\n", "\n", ["\n"]),
            ("a", "\n", ["a"]),
            ("a  b", " ", ["a ", " ", "b"]),
            ("x\n\n\ny", "\n\n", ["x\n\n", "\ny"]),
        ]
        for text, sep, expected in cases:
            with self.subTest(text=repr(text), sep=repr(sep)):
                segments = _segments_keeping_separator(text, sep)
                self.assertEqual(segments, expected)
                self.assertEqual("".join(segments), text)

    def test_no_segment_is_ever_empty(self):
        """An empty segment would be a wasted piece and, worse, a sign the
        delimiter accounting is off."""
        for text in ("a\n\n\n\nb", "...  ", "   ", "a. . b"):
            for sep in ("\n\n", "\n", ". ", " "):
                with self.subTest(text=repr(text), sep=repr(sep)):
                    self.assertNotIn("", _segments_keeping_separator(text, sep))

    def test_absent_separator_returns_the_text_unchanged(self):
        self.assertEqual(_segments_keeping_separator("abc", "\n"), ["abc"])


class BudgetConfigurationTests(unittest.TestCase):
    """`max_tokens` above `hard_limit` silently disabled the whole guarantee.

    `split_to_token_budget` returns text unsplit when it measures at or under
    `max_tokens`. With `max_tokens=600` and a 512-token window, a 550-token
    chunk therefore came straight back out of the early return and was
    truncated at embedding time — exactly the defect this module exists to
    prevent, re-enabled by one environment variable.
    """

    def counts(self, texts):
        return [words(t) for t in texts]

    def test_max_tokens_above_the_hard_limit_is_rejected(self):
        with self.assertRaises(TokenBudgetConfigError) as ctx:
            _validate_budget(600, 32, 512)
        self.assertIn("600", str(ctx.exception))
        self.assertIn("512", str(ctx.exception))

    def test_max_tokens_equal_to_the_hard_limit_is_valid(self):
        _validate_budget(512, 32, 512)  # must not raise

    def test_max_tokens_below_the_hard_limit_is_valid(self):
        _validate_budget(480, 32, 512)  # must not raise

    def test_non_positive_max_tokens_is_rejected(self):
        for bad in (0, -1):
            with self.subTest(max_tokens=bad):
                with self.assertRaises(TokenBudgetConfigError):
                    _validate_budget(bad, 0, 512)

    def test_non_positive_hard_limit_is_rejected(self):
        for bad in (0, -512):
            with self.subTest(hard_limit=bad):
                with self.assertRaises(TokenBudgetConfigError):
                    _validate_budget(10, 0, bad)

    def test_overlap_at_or_above_max_tokens_is_rejected(self):
        """At or above it there is no room for new content, so splitting cannot
        make progress."""
        for bad in (480, 500):
            with self.subTest(overlap=bad):
                with self.assertRaises(TokenBudgetConfigError):
                    _validate_budget(480, bad, 512)

    def test_negative_overlap_is_rejected(self):
        with self.assertRaises(TokenBudgetConfigError):
            _validate_budget(480, -1, 512)

    def test_zero_overlap_is_valid(self):
        _validate_budget(480, 0, 512)  # must not raise

    def test_the_default_application_configuration_is_valid(self):
        _validate_budget(TARGET_CHUNK_TOKENS, OVERLAP_TOKENS, MODEL_CONTEXT_TOKENS)
        self.assertLessEqual(TARGET_CHUNK_TOKENS, MODEL_CONTEXT_TOKENS)

    def test_a_direct_split_call_cannot_exceed_the_hard_limit(self):
        """The reproduction from the architect's review: 550 tokens, max=600,
        hard=512 used to come back as one unsplit piece."""
        text = " ".join(f"w{i}" for i in range(550))
        with self.assertRaises(TokenBudgetConfigError):
            split_to_token_budget(text, words, max_tokens=600, overlap_tokens=32,
                                  hard_limit=512)

    def test_a_valid_direct_split_call_still_respects_the_hard_limit(self):
        text = " ".join(f"w{i}" for i in range(550))
        for max_tokens in (512, 480, 100):
            with self.subTest(max_tokens=max_tokens):
                pieces = split_to_token_budget(
                    text, words, max_tokens=max_tokens, overlap_tokens=32,
                    hard_limit=512,
                )
                self.assertTrue(pieces)
                for piece in pieces:
                    self.assertLessEqual(words(piece), 512)
                    self.assertLessEqual(words(piece), max_tokens)

    def test_enforce_token_budget_rejects_the_same_configuration(self):
        chunks = [{"content": "x " * 600, "doc_type": "code",
                   "source": "a.py", "index": 0}]
        with self.assertRaises(TokenBudgetConfigError):
            enforce_token_budget(chunks, count_batch=self.counts, count_one=words,
                                 max_tokens=600, hard_limit=512)

    def test_an_invalid_budget_is_rejected_even_with_no_chunks(self):
        """Otherwise the misconfiguration stays hidden until the first non-empty
        upload, which may be in production."""
        with self.assertRaises(TokenBudgetConfigError):
            enforce_token_budget([], max_tokens=600, hard_limit=512)

    def test_module_import_validates_the_environment_configuration(self):
        """A bad MAX_CHUNK_TOKENS must stop the backend at import, not produce a
        healthy-looking process that quietly indexes truncated chunks.

        Run in a subprocess rather than via importlib.reload: reloading rebinds
        the module's globals in place, which resets the cached tokenizer and
        leaves every already-imported reference (core.chunker's included)
        pointing at stale function objects. A separate interpreter is both
        properly isolated and a closer match to what actually happens — the
        backend process refuses to come up.
        """
        import subprocess

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, MAX_CHUNK_TOKENS="600")
        result = subprocess.run(
            [sys.executable, "-c", "import core.token_budget"],
            cwd=root, env=env, capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0, "import should have failed")
        self.assertIn("TokenBudgetConfigError", result.stderr)
        self.assertIn("600", result.stderr)

    def test_a_valid_environment_configuration_still_imports(self):
        """The guard must not be so eager that a legitimate override fails."""
        import subprocess

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, MAX_CHUNK_TOKENS="256")
        result = subprocess.run(
            [sys.executable, "-c",
             "import core.token_budget as t; print(t.TARGET_CHUNK_TOKENS)"],
            cwd=root, env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "256")


class ConstantDriftTests(unittest.TestCase):
    def test_token_budget_and_embedder_agree_on_the_context_window(self):
        """`MODEL_CONTEXT_TOKENS` is duplicated so this module stays importable
        without numpy/ONNX. If the embedder's window ever moves and this does
        not, chunks would be checked against the wrong number and silent
        truncation would come straight back."""
        from core.models import MAX_SEQUENCE_LENGTH
        self.assertEqual(MODEL_CONTEXT_TOKENS, MAX_SEQUENCE_LENGTH)

    def test_target_leaves_headroom_below_the_hard_limit(self):
        self.assertLess(token_budget.TARGET_CHUNK_TOKENS, MODEL_CONTEXT_TOKENS)
        self.assertLess(token_budget.OVERLAP_TOKENS, token_budget.TARGET_CHUNK_TOKENS)


class RealTokenizerTests(unittest.TestCase):
    """The hard acceptance criterion, measured with the exact BGE tokenizer."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.tokenizer = get_length_tokenizer()
        except TokenBudgetUnavailableError as e:
            raise unittest.SkipTest(f"BGE tokenizer unavailable: {e}")

    def bge_len(self, text):
        return len(self.tokenizer.encode(text).ids)

    def test_tokenizer_does_not_truncate(self):
        """If truncation were left on, everything long would measure exactly
        512 and this whole stage would never fire."""
        self.assertGreater(self.bge_len("word " * 4000), MODEL_CONTEXT_TOKENS)

    def test_real_source_splits_losslessly_under_the_real_tokenizer(self):
        """The strongest form of the R3 property: real project files, measured
        with the exact BGE tokenizer, split with overlap off, reassembled
        character for character."""
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        checked = 0
        for rel in ("core/models.py", "core/chunker.py", "core/embedding.py",
                    "core/token_budget.py", "README.md"):
            path = os.path.join(here, rel)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            if self.bge_len(text) <= MODEL_CONTEXT_TOKENS:
                continue
            checked += 1
            pieces = split_to_token_budget(text, overlap_tokens=0)
            self.assertEqual("".join(pieces), text, rel)
            for piece in pieces:
                self.assertLessEqual(self.bge_len(piece), MODEL_CONTEXT_TOKENS, rel)
        self.assertGreater(checked, 0, "no oversized real file was exercised")

    def test_every_chunk_fits_the_context_window(self):
        """The Phase 1A finding, reproduced and then fixed: real source files
        that measured 500-4000+ tokens must all come out at <= 512."""
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sources = []
        for rel in ("core/models.py", "core/chunker.py", "core/embedding.py",
                    "core/token_budget.py", "README.md"):
            path = os.path.join(here, rel)
            if os.path.exists(path):
                with open(path, encoding="utf-8", errors="ignore") as f:
                    sources.append((rel, f.read()))
        self.assertTrue(sources, "no source files found to exercise")

        chunks = [
            {"content": text, "doc_type": "code", "source": rel, "index": i}
            for i, (rel, text) in enumerate(sources)
        ]
        oversized_before = sum(
            1 for c in chunks if self.bge_len(c["content"]) > MODEL_CONTEXT_TOKENS
        )
        self.assertGreater(
            oversized_before, 0,
            "test corpus has no oversized input, so it proves nothing",
        )

        result, stats = enforce_token_budget(chunks)

        for chunk in result:
            self.assertLessEqual(
                self.bge_len(chunk["content"]), MODEL_CONTEXT_TOKENS,
                f"chunk from {chunk['source']} still exceeds the context window",
            )
        self.assertLessEqual(stats["max_final_tokens"], MODEL_CONTEXT_TOKENS)
        self.assertGreaterEqual(stats["split_chunks"], oversized_before)


if __name__ == "__main__":
    unittest.main()
