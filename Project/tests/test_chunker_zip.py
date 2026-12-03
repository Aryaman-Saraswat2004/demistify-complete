"""ZIP processing: documentation is indexed, paths are real, archives are safe.

Covers the two verified defects and the extraction hardening:

  * a README.md inside a project ZIP was silently dropped while the same file
    uploaded directly was indexed;
  * every chunk's `source` was the bare basename, so `api/utils.py` and
    `frontend/utils.py` became one file;
  * `extractall` wrote attacker-controlled paths to disk and decompressed the
    whole archive before any filter ran.
"""

import io
import os
import sys
import unittest
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import chunker  # noqa: E402
from core.chunker import (  # noqa: E402
    ArchiveTooLargeError,
    UnsafeArchiveError,
    process_code_zip,
)

PY_SOURCE = '''\
def compute_totals(rows):
    """Add up a column of rows and return the running total for each one."""
    running = 0
    output = []
    for row in rows:
        running += row.get("amount", 0)
        output.append((row, running))
    return output
'''

README = """# Project Title

This project indexes source code and documentation into a concept map.

## Architecture

The backend chunks files, embeds them, and stores the vectors in FAISS.
"""

NOTES = """Deployment notes.

The service runs behind a single worker. Restarting it drops the in-memory
index cache, which is rebuilt on the next query without any manual step.
"""


def make_zip(members: dict) -> bytes:
    """Build an in-memory ZIP from {path: text}."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, text in members.items():
            z.writestr(path, text)
    return buf.getvalue()


class ZipDocumentationTests(unittest.TestCase):
    def test_readme_inside_a_zip_is_indexed_as_documentation(self):
        chunks = process_code_zip(
            make_zip({"proj/service.py": PY_SOURCE, "proj/README.md": README}),
            source="proj.zip",
        )
        doc_types = {c["doc_type"] for c in chunks}
        self.assertIn("readme", doc_types, "README.md inside the ZIP was dropped")
        self.assertIn("code", doc_types)

    def test_readme_in_zip_matches_a_direct_markdown_upload(self):
        """The inconsistency, stated as an equality: the same bytes must produce
        the same doc_type either way in."""
        direct = chunker.process_markdown(README, source="proj/README.md")
        in_zip = [
            c for c in process_code_zip(
                make_zip({"proj/README.md": README}), source="proj.zip"
            )
            if c["source"] == "proj/README.md"
        ]
        self.assertEqual(
            [c["doc_type"] for c in direct], [c["doc_type"] for c in in_zip]
        )
        self.assertEqual(
            [c["content"] for c in direct], [c["content"] for c in in_zip]
        )

    def test_plain_text_inside_a_zip_is_documentation(self):
        chunks = process_code_zip(
            make_zip({"docs/notes.txt": NOTES}), source="proj.zip"
        )
        self.assertTrue(chunks)
        self.assertEqual({c["doc_type"] for c in chunks}, {"text"})

    def test_markdown_variant_extension(self):
        chunks = process_code_zip(
            make_zip({"docs/guide.markdown": README}), source="proj.zip"
        )
        self.assertTrue(chunks)
        self.assertEqual({c["doc_type"] for c in chunks}, {"readme"})


class ZipSourcePathTests(unittest.TestCase):
    def test_duplicate_basenames_keep_distinct_sources(self):
        chunks = process_code_zip(
            make_zip({
                "api/utils.py": PY_SOURCE,
                "frontend/utils.py": PY_SOURCE,
            }),
            source="proj.zip",
        )
        sources = {c["source"] for c in chunks}
        self.assertEqual(sources, {"api/utils.py", "frontend/utils.py"})

    def test_source_is_a_relative_posix_path_not_an_extracted_location(self):
        chunks = process_code_zip(
            make_zip({"pkg/sub/service.py": PY_SOURCE}), source="proj.zip"
        )
        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertEqual(chunk["source"], "pkg/sub/service.py")
            self.assertFalse(os.path.isabs(chunk["source"]))
            self.assertNotIn("\\", chunk["source"])

    def test_leading_dot_slash_is_normalized(self):
        chunks = process_code_zip(
            make_zip({"./pkg/service.py": PY_SOURCE}), source="proj.zip"
        )
        self.assertTrue(chunks)
        self.assertEqual({c["source"] for c in chunks}, {"pkg/service.py"})


class ZipFilteringTests(unittest.TestCase):
    def test_dependency_and_build_directories_are_ignored(self):
        chunks = process_code_zip(
            make_zip({
                "app/service.py": PY_SOURCE,
                "node_modules/pkg/index.js": "function x(){ return 1; }",
                "venv/lib/thing.py": PY_SOURCE,
                ".git/hooks/pre-commit.py": PY_SOURCE,
                "build/out.py": PY_SOURCE,
            }),
            source="proj.zip",
        )
        self.assertEqual({c["source"] for c in chunks}, {"app/service.py"})

    def test_generated_bundles_are_ignored(self):
        chunks = process_code_zip(
            make_zip({
                "app/service.py": PY_SOURCE,
                "static/app.min.js": "var a=1;" * 200,
                "static/vendor.bundle.js": "var b=2;" * 200,
            }),
            source="proj.zip",
        )
        self.assertEqual({c["source"] for c in chunks}, {"app/service.py"})

    def test_unsupported_extensions_are_ignored(self):
        chunks = process_code_zip(
            make_zip({"app/service.py": PY_SOURCE, "assets/logo.svg": "<svg/>"}),
            source="proj.zip",
        )
        self.assertEqual({c["source"] for c in chunks}, {"app/service.py"})

    def test_oversized_member_is_skipped_not_fatal(self):
        chunks = process_code_zip(
            make_zip({
                "app/service.py": PY_SOURCE,
                "app/huge.py": PY_SOURCE + ("\n# pad" * 200_000),
            }),
            source="proj.zip",
        )
        self.assertEqual({c["source"] for c in chunks}, {"app/service.py"})


class ZipSafetyTests(unittest.TestCase):
    def test_traversal_member_is_rejected(self):
        with self.assertRaises(UnsafeArchiveError):
            process_code_zip(
                make_zip({"../escaped.py": PY_SOURCE}), source="evil.zip"
            )

    def test_deep_traversal_member_is_rejected(self):
        with self.assertRaises(UnsafeArchiveError):
            process_code_zip(
                make_zip({"a/../../escaped.py": PY_SOURCE}), source="evil.zip"
            )

    def test_backslash_traversal_is_rejected(self):
        """Windows-style separators are normalized before the `..` check, so a
        `..\\` member cannot slip past a rule that only looks for `../`."""
        with self.assertRaises(UnsafeArchiveError):
            process_code_zip(
                make_zip({"a\\..\\..\\escaped.py": PY_SOURCE}), source="evil.zip"
            )

    def test_absolute_member_is_rejected(self):
        with self.assertRaises(UnsafeArchiveError):
            process_code_zip(
                make_zip({"/tmp/escaped.py": PY_SOURCE}), source="evil.zip"
            )

    def test_inner_dotdot_is_rejected_even_though_it_normalizes_inside(self):
        """`a/../service.py` resolves to a safe path, and is still rejected.

        The policy judges the raw component, not the normalized result: a `..`
        in an uploaded source archive means the archive was not produced by an
        ordinary tool, and accepting it would make member safety depend on
        normalization behaving identically in every consumer downstream.
        """
        for name in ("a/../service.py", "src/../README.md", "a/b/../c.py"):
            with self.subTest(name=name):
                with self.assertRaises(UnsafeArchiveError):
                    process_code_zip(make_zip({name: PY_SOURCE}), source="proj.zip")

    def test_harmless_single_dot_components_are_still_accepted(self):
        """`.` is not `..` — normalizing it away is safe and must not be
        collateral damage of the stricter rule."""
        chunks = process_code_zip(
            make_zip({"./src/./service.py": PY_SOURCE}), source="proj.zip"
        )
        self.assertEqual({c["source"] for c in chunks}, {"src/service.py"})

    def test_symlink_member_is_rejected(self):
        """A symlink's stored content is a target path, so inside an uploaded
        source archive its only purpose is to name a file that is not in the
        archive. The whole archive is refused, not just the member."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("app/service.py", PY_SOURCE)
            link = zipfile.ZipInfo("app/secrets.py")
            link.create_system = 3  # Unix
            link.external_attr = (0o120777 << 16)  # S_IFLNK | 0777
            z.writestr(link, "/etc/passwd")
        with self.assertRaises(UnsafeArchiveError) as ctx:
            process_code_zip(buf.getvalue(), source="proj.zip")
        self.assertIn("symlink", str(ctx.exception))

    def test_a_plain_file_is_not_mistaken_for_a_symlink(self):
        """Guards the rejection above from becoming a false positive: archives
        written by non-Unix tools leave the mode bits zero."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            plain = zipfile.ZipInfo("app/service.py")
            plain.create_system = 3
            plain.external_attr = (0o100644 << 16)  # S_IFREG
            z.writestr(plain, PY_SOURCE)
            z.writestr("app/other.py", PY_SOURCE)  # no mode bits at all
        chunks = process_code_zip(buf.getvalue(), source="proj.zip")
        self.assertEqual(
            {c["source"] for c in chunks}, {"app/service.py", "app/other.py"}
        )

    def test_total_uncompressed_limit_is_enforced(self):
        original = chunker.MAX_ZIP_UNCOMPRESSED_BYTES
        chunker.MAX_ZIP_UNCOMPRESSED_BYTES = 4096
        try:
            members = {f"pkg/mod{i}.py": PY_SOURCE * 20 for i in range(40)}
            with self.assertRaises(ArchiveTooLargeError):
                process_code_zip(make_zip(members), source="bomb.zip")
        finally:
            chunker.MAX_ZIP_UNCOMPRESSED_BYTES = original

    def test_oversized_members_are_charged_against_the_total_budget(self):
        """The limit bypass found in review.

        Bytes read from a member that is then skipped for exceeding the
        per-file cap were not charged to `total_bytes`, so an archive of many
        just-oversized members was decompressed in full while the archive-wide
        ceiling stayed at zero and never fired.

        Every member here is oversized under the patched per-file cap, so under
        the old accounting *none* of them counted and the archive was accepted
        after reading all of it. The total limit must trigger instead.
        """
        orig_total = chunker.MAX_ZIP_UNCOMPRESSED_BYTES
        orig_file = chunker.MAX_SOURCE_FILE_BYTES
        chunker.MAX_SOURCE_FILE_BYTES = 2048
        chunker.MAX_ZIP_UNCOMPRESSED_BYTES = 8192
        try:
            # Each ~3 KB: over the 2 KB per-file cap, so each is skipped —
            # but each still costs a ~2 KB read. Five of them exceed 8 KB.
            members = {f"pkg/big{i}.py": "x = 1\n" * 500 for i in range(5)}
            with self.assertRaises(ArchiveTooLargeError):
                process_code_zip(make_zip(members), source="bypass.zip")
        finally:
            chunker.MAX_SOURCE_FILE_BYTES = orig_file
            chunker.MAX_ZIP_UNCOMPRESSED_BYTES = orig_total

    def test_declared_member_size_is_never_consulted(self):
        """No permission decision may depend on `info.file_size`.

        It is attacker-controlled metadata, and the version of this loop that
        trusted it is exactly how a just-oversized member came to cost zero
        against the archive budget. The bound has to come from bytes read.
        """
        import inspect
        src = inspect.getsource(chunker.process_code_zip)
        code = "\n".join(
            line for line in src.splitlines() if not line.strip().startswith("#")
        )
        self.assertNotIn("file_size", code)

    def test_total_read_is_bounded_regardless_of_per_file_outcomes(self):
        """Whatever mix of kept and skipped members an archive contains, total
        decompression stays inside the archive budget plus one member."""
        orig_total = chunker.MAX_ZIP_UNCOMPRESSED_BYTES
        orig_file = chunker.MAX_SOURCE_FILE_BYTES
        chunker.MAX_SOURCE_FILE_BYTES = 4096
        chunker.MAX_ZIP_UNCOMPRESSED_BYTES = 8192
        try:
            members = {}
            for i in range(10):
                # Alternating: some within the per-file cap (kept), some over
                # it (skipped). Both cost a read, so both must be charged.
                members[f"pkg/small{i}.py"] = "x = 1\n" * 200   # ~1.2 KB, kept
                members[f"pkg/big{i}.py"] = "y = 2\n" * 1000    # ~6 KB, skipped
            with self.assertRaises(ArchiveTooLargeError):
                process_code_zip(make_zip(members), source="mixed.zip")
        finally:
            chunker.MAX_SOURCE_FILE_BYTES = orig_file
            chunker.MAX_ZIP_UNCOMPRESSED_BYTES = orig_total

    def test_member_count_limit_is_enforced(self):
        original = chunker.MAX_ZIP_MEMBERS
        chunker.MAX_ZIP_MEMBERS = 5
        try:
            members = {f"pkg/mod{i}.py": PY_SOURCE for i in range(20)}
            with self.assertRaises(ArchiveTooLargeError):
                process_code_zip(make_zip(members), source="many.zip")
        finally:
            chunker.MAX_ZIP_MEMBERS = original

    def test_nothing_is_written_to_disk(self):
        """The archive is read out of the ZipFile; no temp tree is created."""
        import tempfile

        before = set(os.listdir(tempfile.gettempdir()))
        process_code_zip(
            make_zip({"app/service.py": PY_SOURCE, "app/README.md": README}),
            source="proj.zip",
        )
        after = set(os.listdir(tempfile.gettempdir()))
        self.assertEqual(before, after)


class ZipOrderingTests(unittest.TestCase):
    def test_chunk_order_is_deterministic(self):
        members = {
            "z/last.py": PY_SOURCE,
            "a/first.py": PY_SOURCE,
            "m/middle.py": PY_SOURCE,
        }
        first = [c["source"] for c in process_code_zip(make_zip(members), "p.zip")]
        second = [c["source"] for c in process_code_zip(make_zip(members), "p.zip")]
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))

    def test_indices_are_ordered_within_each_source(self):
        chunks = process_code_zip(
            make_zip({"app/service.py": PY_SOURCE, "app/README.md": README}),
            source="proj.zip",
        )
        by_source = {}
        for chunk in chunks:
            by_source.setdefault(chunk["source"], []).append(chunk["index"])
        for source, indices in by_source.items():
            self.assertEqual(indices, sorted(indices), source)
            self.assertEqual(len(indices), len(set(indices)), source)


if __name__ == "__main__":
    unittest.main()
