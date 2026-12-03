"""Explanation generation: fail gracefully, never cache a non-answer.

Verified in Phase 1A: with OPENROUTER_API_KEY absent, the frontend's automatic
per-node prefetch drove /concept-summary into an unhandled ValueError, and
FastAPI answered every one with HTTP 500 and a stack trace. Separately, one
model returned HTTP 200 with empty content, and the on-disk cache still holds a
42-character fragment from an earlier run -- permanently, because the cache is
permanent.

No test here makes a network call. `requests.post` is patched in every case,
and `_CACHE_PATH` is redirected to a temp file so the real
`vectorstore/explanations.json` is never written.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import explainer  # noqa: E402
from core.explainer import (  # noqa: E402
    MIN_EXPLANATION_CHARS,
    ExplanationUnavailableError,
    _is_usable,
    summarize_concept,
    summary_cache,
)

GOOD = (
    "This module reads chunks of source code and produces a short explanation "
    "of what they do. It walks the retrieved chunks, joins them into a single "
    "prompt, and asks a language model to describe the shared concept."
)
TOO_SHORT = "It handles the data."


def chunks(text="def handler(request):\n    return process(request)"):
    return [{"chunk_meta": {"content": text}}]


def response(status=200, content=GOOD, choices=True):
    fake = mock.Mock()
    fake.status_code = status
    fake.text = "error body"
    fake.json.return_value = (
        {"choices": [{"message": {"content": content}}]} if choices else {}
    )
    return fake


class ExplainerTestCase(unittest.TestCase):
    """Isolates the module's global cache and its on-disk path."""

    def setUp(self):
        self.saved_cache = dict(summary_cache)
        summary_cache.clear()
        self.tmpdir = tempfile.mkdtemp(prefix="demistify-explainer-test-")
        self.saved_path = explainer._CACHE_PATH
        explainer._CACHE_PATH = os.path.join(self.tmpdir, "explanations.json")
        self.env = mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        explainer._CACHE_PATH = self.saved_path
        summary_cache.clear()
        summary_cache.update(self.saved_cache)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class MissingKeyTests(ExplainerTestCase):
    def test_missing_key_raises_a_typed_error_not_valueerror(self):
        self.env.stop()
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ExplanationUnavailableError):
                summarize_concept(chunks())
        self.env.start()

    def test_missing_key_does_not_attempt_a_request(self):
        self.env.stop()
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(explainer.requests, "post") as post:
            with self.assertRaises(ExplanationUnavailableError):
                summarize_concept(chunks())
            post.assert_not_called()
        self.env.start()

    def test_a_cached_explanation_is_served_even_with_no_key(self):
        """The demo path. Warmed explanations must keep working when the key is
        absent -- that is the entire reason the cache is persisted."""
        with mock.patch.object(explainer.requests, "post", return_value=response()):
            summarize_concept(chunks())
        self.env.stop()
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(explainer.requests, "post") as post:
            self.assertEqual(summarize_concept(chunks()), GOOD)
            post.assert_not_called()
        self.env.start()


class ModelFallthroughTests(ExplainerTestCase):
    def test_empty_content_falls_through_to_the_next_model(self):
        replies = [response(content=None), response(content=GOOD)]
        with mock.patch.object(explainer.requests, "post", side_effect=replies) as post:
            self.assertEqual(summarize_concept(chunks()), GOOD)
            self.assertEqual(post.call_count, 2)

    def test_too_short_content_falls_through_to_the_next_model(self):
        replies = [response(content=TOO_SHORT), response(content=GOOD)]
        with mock.patch.object(explainer.requests, "post", side_effect=replies) as post:
            self.assertEqual(summarize_concept(chunks()), GOOD)
            self.assertEqual(post.call_count, 2)

    def test_http_error_falls_through(self):
        replies = [response(status=429), response(content=GOOD)]
        with mock.patch.object(explainer.requests, "post", side_effect=replies):
            self.assertEqual(summarize_concept(chunks()), GOOD)

    def test_exception_falls_through(self):
        replies = [ConnectionError("boom"), response(content=GOOD)]
        with mock.patch.object(explainer.requests, "post", side_effect=replies):
            self.assertEqual(summarize_concept(chunks()), GOOD)

    def test_all_models_failing_raises_rather_than_returning_a_sentinel(self):
        with mock.patch.object(explainer.requests, "post", return_value=response(status=500)):
            with self.assertRaises(ExplanationUnavailableError):
                summarize_concept(chunks())

    def test_successful_model_is_logged_by_name(self):
        """Previously only failures were logged, so after a fallthrough there
        was no record of which model actually answered."""
        replies = [response(content=None), response(content=GOOD)]
        with mock.patch.object(explainer.requests, "post", side_effect=replies):
            with self.assertLogs("core.explainer", level="INFO") as logs:
                summarize_concept(chunks())
        success_lines = [line for line in logs.output if "Explanation generated by" in line]
        self.assertEqual(len(success_lines), 1)
        # The second configured model answered; the log must say which.
        self.assertIn(explainer_second_model(), success_lines[0])

    def test_no_api_key_is_ever_logged(self):
        replies = [response(status=401), response(content=GOOD)]
        with mock.patch.object(explainer.requests, "post", side_effect=replies):
            with self.assertLogs("core.explainer", level="INFO") as logs:
                summarize_concept(chunks())
        self.assertNotIn("test-key", "\n".join(logs.output))

    def test_raw_upstream_response_body_is_never_logged(self):
        """The body is arbitrary text from a third party. A logging contract
        should not depend on OpenRouter's error format staying harmless."""
        marker = "UPSTREAM_BODY_MARKER_7f2c"
        failing = response(status=500)
        failing.text = f'{{"error":"{marker}","echo":"internal detail"}}'
        with mock.patch.object(explainer.requests, "post",
                               side_effect=[failing, response(content=GOOD)]):
            with self.assertLogs("core.explainer", level="INFO") as logs:
                summarize_concept(chunks())
        captured = "\n".join(logs.output)
        self.assertNotIn(marker, captured)
        self.assertNotIn("internal detail", captured)
        # The diagnosis that matters is still there.
        self.assertIn("500", captured)
        self.assertIn("failed with HTTP", captured)

    def test_exception_messages_do_not_leak_a_response_fragment(self):
        """A JSON parse error over a malformed reply is the obvious way for a
        body fragment to reach a log through an exception message."""
        marker = "EXC_BODY_MARKER_31ab"
        with mock.patch.object(
            explainer.requests, "post",
            side_effect=[ValueError(f"Expecting value: {marker}"), response(content=GOOD)],
        ):
            with self.assertLogs("core.explainer", level="INFO") as logs:
                summarize_concept(chunks())
        captured = "\n".join(logs.output)
        self.assertNotIn(marker, captured)
        self.assertIn("ValueError", captured)  # the type is the diagnosis

    def test_prompt_and_source_chunks_are_never_logged(self):
        secret_code = "def LEAKED_FUNCTION_NAME_44b():\n    return SECRET_CONSTANT_99"
        with mock.patch.object(explainer.requests, "post",
                               side_effect=[response(status=429), response(content=GOOD)]):
            with self.assertLogs("core.explainer", level="INFO") as logs:
                summarize_concept(chunks(secret_code))
        captured = "\n".join(logs.output)
        self.assertNotIn("LEAKED_FUNCTION_NAME_44b", captured)
        self.assertNotIn("SECRET_CONSTANT_99", captured)

    def test_response_text_is_not_referenced_in_the_module(self):
        """Source-level, because the regression is a single reintroduced
        f-string and nothing about the runtime would look different until an
        upstream body happened to contain something sensitive."""
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "core", "explainer.py",
        )
        with open(path, encoding="utf-8") as f:
            code = "\n".join(
                line for line in f.read().splitlines()
                if not line.lstrip().startswith("#")
            )
        self.assertNotIn("response.text", code)
        self.assertNotIn("response.content", code)


class CacheQualityTests(ExplainerTestCase):
    def test_successful_explanation_is_cached_and_reused_without_a_request(self):
        with mock.patch.object(explainer.requests, "post", return_value=response()) as post:
            first = summarize_concept(chunks())
            self.assertEqual(post.call_count, 1)
        with mock.patch.object(explainer.requests, "post") as post:
            second = summarize_concept(chunks())
            post.assert_not_called()
        self.assertEqual(first, second)

    def test_failure_is_not_cached(self):
        with mock.patch.object(explainer.requests, "post", return_value=response(status=500)):
            with self.assertRaises(ExplanationUnavailableError):
                summarize_concept(chunks())
        self.assertEqual(summary_cache, {})

    def test_a_short_entry_already_on_disk_is_treated_as_a_miss(self):
        """The 42-character fragment in the real cache is the case this covers:
        it must be regenerated once, not served forever."""
        key = explainer._cache_key(chunks())
        summary_cache[key] = TOO_SHORT
        with mock.patch.object(explainer.requests, "post", return_value=response()) as post:
            self.assertEqual(summarize_concept(chunks()), GOOD)
            self.assertEqual(post.call_count, 1)
        self.assertEqual(summary_cache[key], GOOD)

    def test_different_content_does_not_collide(self):
        with mock.patch.object(explainer.requests, "post", return_value=response()):
            summarize_concept(chunks("first body of code"))
        other = GOOD.replace("module", "component")
        with mock.patch.object(explainer.requests, "post", return_value=response(content=other)):
            self.assertEqual(summarize_concept(chunks("a completely different body")), other)
        self.assertEqual(len(summary_cache), 2)

    def test_usability_floor(self):
        self.assertFalse(_is_usable(None))
        self.assertFalse(_is_usable(""))
        self.assertFalse(_is_usable("x" * (MIN_EXPLANATION_CHARS - 1)))
        self.assertFalse(_is_usable(" " * 200))
        self.assertTrue(_is_usable("x" * MIN_EXPLANATION_CHARS))

    def test_no_chunks_returns_a_message_rather_than_raising(self):
        self.assertIn("No content", summarize_concept([]))


def explainer_second_model() -> str:
    """The second entry of the configured model list, read from the source of
    truth rather than restated here -- a test that hardcodes the id would start
    passing for the wrong reason the next time the list is reordered."""
    import re
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "core", "explainer.py")
    with open(path, encoding="utf-8") as f:
        block = re.search(r"models_to_try = \[(.*?)\]", f.read(), re.S).group(1)
    return re.findall(r'"([^"]+)"', block)[1]


if __name__ == "__main__":
    unittest.main()
