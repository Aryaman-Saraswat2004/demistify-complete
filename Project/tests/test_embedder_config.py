"""Embedder configuration: the padding fix and the measured M1 defaults.

These are **configuration and behaviour** tests, not benchmarks. Nothing here
measures wall-clock time: a timing threshold in an automated suite is a flaky
test that fails on a loaded CI box and teaches people to ignore it. The
measurements that justify these values were taken natively on the target
MacBook Air M1 and are recorded in the phase handoff, not asserted here.

What *is* asserted is the thing a benchmark cannot check on its own: that the
length-aware batch planner receives real sequence lengths, that the platform
defaults resolve to the measured values, and that an operator override still
wins.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from core import models  # noqa: E402
from core.models import (  # noqa: E402
    EMBEDDING_DIM,
    MAX_SEQUENCE_LENGTH,
    EmbedderConfigError,
    OnnxEmbedder,
    _build_tokenizer,
    _default_batch_tokens,
    _default_threads,
    _resolve_batch_tokens,
    _resolve_threads,
)

# Cleared rather than merely absent: the sandbox or the developer's shell may
# already export one of these, and a test that silently inherits it is testing
# the machine rather than the code.
_NO_OVERRIDES = {"ONNX_THREADS": "", "MAX_BATCH_TOKENS": ""}


def platform_as(system: str, machine: str, cpus: int = 10):
    """Context managers pretending to be a given host.

    `cpus` defaults to 10 so the non-Apple path resolves to 8 (its cap) rather
    than coincidentally matching the Apple default of 4 — otherwise a test
    could pass on a 4-core machine without the Apple branch running at all.
    """
    return (
        mock.patch.object(models.sys, "platform", system),
        mock.patch.object(models.platform, "machine", return_value=machine),
        mock.patch.object(models.os, "cpu_count", return_value=cpus),
        mock.patch.object(models, "_cgroup_cpu_limit", return_value=None),
        mock.patch.object(models, "_cgroup_memory_limit_mb", return_value=None),
    )


class _PlatformCase(unittest.TestCase):
    def resolve(self, system, machine, cpus=10, env=None):
        patches = platform_as(system, machine, cpus)
        with mock.patch.dict(os.environ, {**_NO_OVERRIDES, **(env or {})}):
            for p in patches:
                p.start()
            try:
                return _resolve_threads(), _resolve_batch_tokens()
            finally:
                for p in patches:
                    p.stop()


class AppleSiliconDefaultsTests(_PlatformCase):
    """The measured target-machine profile becomes the default on Darwin+arm64.

    4 threads and a 4,096-token batch budget are what the M1 measured — 7.29
    chunks/s against 5.41 at 8 threads, and a warm query median of 7.99 ms
    against 20.40 ms. They are not a claim about Apple Silicon in general.
    """

    def test_darwin_arm64_defaults_to_four_threads(self):
        threads, _ = self.resolve("darwin", "arm64")
        self.assertEqual(threads, 4)

    def test_darwin_arm64_defaults_to_4096_batch_tokens(self):
        _, batch = self.resolve("darwin", "arm64")
        self.assertEqual(batch, 4096)

    def test_the_apple_branch_is_what_produces_four_not_the_core_count(self):
        """Guards a test that would pass for the wrong reason on a 4-core host."""
        for cpus in (2, 8, 10, 16):
            with self.subTest(cpus=cpus):
                threads, _ = self.resolve("darwin", "arm64", cpus=cpus)
                self.assertEqual(threads, 4)


class NonAppleDefaultsArePreservedTests(_PlatformCase):
    """Nothing outside Darwin+arm64 was measured, so nothing outside it changes."""

    def test_linux_x86_keeps_the_previous_defaults(self):
        threads, batch = self.resolve("linux", "x86_64", cpus=10)
        self.assertEqual(threads, 8)      # min(8, cpu_count), unchanged
        self.assertEqual(batch, 16384)    # unchanged

    def test_linux_arm64_keeps_the_previous_defaults(self):
        """The deploy target is Linux/ARM. It must not pick up the laptop
        profile just because the architecture string matches."""
        threads, batch = self.resolve("linux", "aarch64", cpus=10)
        self.assertEqual(threads, 8)
        self.assertEqual(batch, 16384)

    def test_intel_mac_keeps_the_previous_defaults(self):
        threads, batch = self.resolve("darwin", "x86_64", cpus=10)
        self.assertEqual(threads, 8)
        self.assertEqual(batch, 16384)

    def test_small_core_count_is_still_respected_off_apple(self):
        threads, _ = self.resolve("linux", "x86_64", cpus=2)
        self.assertEqual(threads, 2)

    def test_a_cpu_quota_still_wins_over_the_platform_default(self):
        """A container with a CPU quota is the case the previous logic existed
        for; the Apple branch must not shadow it."""
        with mock.patch.dict(os.environ, _NO_OVERRIDES), \
                mock.patch.object(models.sys, "platform", "darwin"), \
                mock.patch.object(models.platform, "machine", return_value="arm64"), \
                mock.patch.object(models, "_cgroup_cpu_limit", return_value=1.0):
            self.assertEqual(_resolve_threads(), 1)

    def test_a_memory_constrained_container_still_gets_the_small_budget(self):
        with mock.patch.dict(os.environ, _NO_OVERRIDES), \
                mock.patch.object(models.sys, "platform", "darwin"), \
                mock.patch.object(models.platform, "machine", return_value="arm64"), \
                mock.patch.object(models, "_cgroup_memory_limit_mb", return_value=512):
            self.assertEqual(_resolve_batch_tokens(), 1024)


class EnvironmentOverrideTests(_PlatformCase):
    """An operator who sets a value gets that value."""

    def test_onnx_threads_override_wins_on_apple_silicon(self):
        threads, _ = self.resolve("darwin", "arm64", env={"ONNX_THREADS": "2"})
        self.assertEqual(threads, 2)

    def test_max_batch_tokens_override_wins_on_apple_silicon(self):
        _, batch = self.resolve("darwin", "arm64", env={"MAX_BATCH_TOKENS": "8192"})
        self.assertEqual(batch, 8192)

    def test_the_deploy_can_still_pin_threads_back_to_one(self):
        threads, _ = self.resolve("linux", "x86_64", env={"ONNX_THREADS": "1"})
        self.assertEqual(threads, 1)

    def test_an_explicit_argument_beats_the_environment(self):
        with mock.patch.dict(os.environ, {"ONNX_THREADS": "7"}):
            self.assertEqual(_resolve_threads(3), 3)

    def test_blank_and_whitespace_values_fall_back_to_the_default(self):
        for raw in ("", "   "):
            with self.subTest(raw=repr(raw)):
                threads, batch = self.resolve(
                    "darwin", "arm64",
                    env={"ONNX_THREADS": raw, "MAX_BATCH_TOKENS": raw},
                )
                self.assertEqual((threads, batch), (4, 4096))


class ConfigurationValidationTests(unittest.TestCase):
    """Reject, do not coerce. A typo in an operator-set value should say so
    rather than silently becoming a number nobody chose."""

    def test_non_positive_thread_counts_are_rejected(self):
        for raw in ("0", "-1"):
            with self.subTest(raw=raw):
                with mock.patch.dict(os.environ, {"ONNX_THREADS": raw}):
                    with self.assertRaises(EmbedderConfigError):
                        _resolve_threads()

    def test_a_non_integer_thread_count_is_rejected(self):
        with mock.patch.dict(os.environ, {"ONNX_THREADS": "four"}):
            with self.assertRaises(EmbedderConfigError):
                _resolve_threads()

    def test_an_explicit_non_positive_argument_is_rejected(self):
        with self.assertRaises(EmbedderConfigError):
            _resolve_threads(0)

    def test_batch_tokens_below_the_model_window_are_rejected(self):
        """A budget that cannot hold one maximum-length sequence would make the
        packer emit a batch of one and exceed the budget anyway, so the setting
        would not mean what it says."""
        with mock.patch.dict(os.environ, {"MAX_BATCH_TOKENS": "256"}):
            with self.assertRaises(EmbedderConfigError) as ctx:
                _resolve_batch_tokens()
        self.assertIn("512", str(ctx.exception))

    def test_batch_tokens_exactly_at_the_model_window_are_accepted(self):
        with mock.patch.dict(os.environ, {"MAX_BATCH_TOKENS": str(MAX_SEQUENCE_LENGTH)}):
            self.assertEqual(_resolve_batch_tokens(), MAX_SEQUENCE_LENGTH)

    def test_a_non_integer_batch_budget_is_rejected(self):
        with mock.patch.dict(os.environ, {"MAX_BATCH_TOKENS": "lots"}):
            with self.assertRaises(EmbedderConfigError):
                _resolve_batch_tokens()

    def test_defaults_are_self_consistent_on_every_simulated_platform(self):
        for system, machine in (("darwin", "arm64"), ("darwin", "x86_64"),
                                ("linux", "x86_64"), ("linux", "aarch64")):
            with self.subTest(system=system, machine=machine):
                patches = platform_as(system, machine)
                for p in patches:
                    p.start()
                try:
                    self.assertGreaterEqual(_default_threads(), 1)
                    self.assertGreaterEqual(_default_batch_tokens(), MAX_SEQUENCE_LENGTH)
                finally:
                    for p in patches:
                        p.stop()


class TokenizerPaddingTests(unittest.TestCase):
    """The bug this phase exists to fix.

    `enable_padding()` made every sequence in an encode_batch the length of the
    longest text in the whole call, so the length-aware batch planner in
    `encode` saw one value for the entire corpus. Measured on the M1: 187
    chunks with real lengths spanning 11-494 tokens all reported 494.
    """

    @classmethod
    def setUpClass(cls):
        try:
            from huggingface_hub import snapshot_download
            local_dir = snapshot_download(
                repo_id=models._MODEL_REPO,
                allow_patterns=[models._TOKENIZER_FILE],
            )
            cls.tokenizer = _build_tokenizer(local_dir)
        except Exception as e:  # pragma: no cover - environment dependent
            raise unittest.SkipTest(f"BGE tokenizer unavailable: {e}")

        cls.short = "hello"
        cls.medium = "def handler(request):\n    return process(request)\n" * 4
        cls.long = "word " * 1200  # longer than the model window

    def lengths(self, texts):
        return [len(e.ids) for e in self.tokenizer.encode_batch(texts)]

    def test_differently_sized_inputs_report_different_lengths(self):
        lengths = self.lengths([self.short, self.medium, self.long])
        self.assertEqual(len(set(lengths)), 3, f"all sequences measured {lengths}")
        self.assertLess(lengths[0], lengths[1])
        self.assertLess(lengths[1], lengths[2])

    def test_short_input_is_not_inflated_to_the_longest(self):
        """The exact failure mode: 11-token and 494-token chunks both reading
        as 494."""
        alone = self.lengths([self.short])[0]
        together = self.lengths([self.short, self.long])[0]
        self.assertEqual(alone, together)
        self.assertLess(together, 20)

    def test_the_tokenizer_still_truncates_at_the_model_window(self):
        self.assertLessEqual(self.lengths([self.long])[0], MAX_SEQUENCE_LENGTH)

    def test_padding_is_not_globally_enabled(self):
        self.assertIsNone(
            self.tokenizer.padding,
            "global padding defeats the length-aware batch planner",
        )

    def test_truncation_is_still_configured(self):
        self.assertIsNotNone(self.tokenizer.truncation)
        self.assertEqual(
            self.tokenizer.truncation["max_length"], MAX_SEQUENCE_LENGTH
        )

    def test_the_source_does_not_re_enable_global_padding(self):
        """A one-line regression that would look harmless in review and would
        only show up as a throughput loss nobody attributes to it.

        Checked by parsing for an actual call rather than by searching text —
        the identifier appears in prose explaining why it must not be called,
        and a string match cannot tell the two apart.
        """
        import ast

        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "core", "models.py",
        )
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())

        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "enable_padding"
        ]
        self.assertEqual(
            calls, [],
            "enable_padding() makes every sequence the corpus-wide longest, "
            "which reduces the length-aware batch planner to a constant",
        )

    def test_the_source_still_calls_enable_truncation(self):
        """The counterpart: truncation must stay. Same AST check, so this
        cannot pass on prose either."""
        import ast

        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "core", "models.py",
        )
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())

        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "enable_truncation"
        ]
        self.assertEqual(len(calls), 1)


class BatchTensorConstructionTests(unittest.TestCase):
    """Per-batch padding must still happen — it is what makes a valid ONNX
    tensor. Removing global padding must not have removed this too.

    Exercises the real `_encode_batch` against a stand-in session, so no ONNX
    runtime and no model file are needed.
    """

    @classmethod
    def setUpClass(cls):
        try:
            from huggingface_hub import snapshot_download
            local_dir = snapshot_download(
                repo_id=models._MODEL_REPO,
                allow_patterns=[models._TOKENIZER_FILE],
            )
            cls.tokenizer = _build_tokenizer(local_dir)
        except Exception as e:  # pragma: no cover - environment dependent
            raise unittest.SkipTest(f"BGE tokenizer unavailable: {e}")

    def make_embedder(self, input_names=("input_ids", "attention_mask")):
        """An OnnxEmbedder with a recording fake session, built without
        __init__ so nothing native is required."""
        embedder = OnnxEmbedder.__new__(OnnxEmbedder)
        embedder._tokenizer = self.tokenizer
        embedder._input_names = set(input_names)
        embedder._trim_after_batch = False
        captured = {}

        class FakeSession:
            def run(self, _outputs, feed):
                captured["feed"] = feed
                rows, width = feed["input_ids"].shape
                hidden = np.arange(
                    rows * width * EMBEDDING_DIM, dtype="float32"
                ).reshape(rows, width, EMBEDDING_DIM)
                return [hidden]

        embedder._session = FakeSession()
        return embedder, captured

    def test_batch_is_padded_to_its_own_longest_member_not_the_corpus_max(self):
        embedder, captured = self.make_embedder()
        encodings = self.tokenizer.encode_batch(["hi", "a somewhat longer sentence here"])
        embedder._encode_batch(encodings)

        expected_width = max(len(e.ids) for e in encodings)
        self.assertEqual(captured["feed"]["input_ids"].shape[1], expected_width)
        self.assertEqual(captured["feed"]["attention_mask"].shape[1], expected_width)

    def test_attention_mask_marks_padding_as_absent(self):
        embedder, captured = self.make_embedder()
        encodings = self.tokenizer.encode_batch(["hi", "a somewhat longer sentence here"])
        embedder._encode_batch(encodings)

        mask = captured["feed"]["attention_mask"]
        short_len = len(encodings[0].ids)
        self.assertTrue((mask[0, :short_len] == 1).all())
        self.assertTrue((mask[0, short_len:] == 0).all(),
                        "padding positions must be masked out")
        self.assertTrue((mask[1] == 1).all())

    def test_padding_positions_are_the_pad_id(self):
        embedder, captured = self.make_embedder()
        encodings = self.tokenizer.encode_batch(["hi", "a somewhat longer sentence here"])
        embedder._encode_batch(encodings)

        ids = captured["feed"]["input_ids"]
        short_len = len(encodings[0].ids)
        self.assertTrue((ids[0, short_len:] == 0).all())

    def test_token_type_ids_are_supplied_only_when_the_model_wants_them(self):
        embedder, captured = self.make_embedder(
            input_names=("input_ids", "attention_mask", "token_type_ids"))
        embedder._encode_batch(self.tokenizer.encode_batch(["hello there"]))
        self.assertIn("token_type_ids", captured["feed"])

        embedder, captured = self.make_embedder()
        embedder._encode_batch(self.tokenizer.encode_batch(["hello there"]))
        self.assertNotIn("token_type_ids", captured["feed"])

    def test_output_shape_and_normalization_are_unchanged(self):
        """Embedding semantics were not part of this phase; pin them."""
        embedder, _ = self.make_embedder()
        encodings = self.tokenizer.encode_batch(["hi", "a longer sentence", "third"])
        vectors = embedder._encode_batch(encodings)

        self.assertEqual(vectors.shape, (3, EMBEDDING_DIM))
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), rtol=1e-5)

    def test_cls_pooling_is_still_used(self):
        """BGE pools on the [CLS] token. Mean-pooling instead would not raise —
        it would quietly return worse vectors."""
        embedder, _ = self.make_embedder()
        encodings = self.tokenizer.encode_batch(["hello there"])
        vectors = embedder._encode_batch(encodings)

        width = len(encodings[0].ids)
        hidden = np.arange(width * EMBEDDING_DIM, dtype="float32").reshape(
            1, width, EMBEDDING_DIM)
        cls = hidden[:, 0]
        expected = cls / np.linalg.norm(cls, axis=1, keepdims=True)
        np.testing.assert_allclose(vectors, expected, rtol=1e-6)


class ProviderTests(unittest.TestCase):
    """CoreML was measured and rejected: with the provider explicitly enabled,
    the ONNX Runtime profile recorded 0 CoreML node events against 1,095 CPU
    node events for this quantized graph. No provider-selection complexity was
    added."""

    def test_cpu_execution_provider_only(self):
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "core", "models.py",
        )
        with open(path, encoding="utf-8") as f:
            code = "\n".join(
                line for line in f.read().splitlines()
                if not line.lstrip().startswith("#")
            )
        self.assertIn('providers=["CPUExecutionProvider"]', code)
        self.assertNotIn("CoreMLExecutionProvider", code)


if __name__ == "__main__":
    unittest.main()
