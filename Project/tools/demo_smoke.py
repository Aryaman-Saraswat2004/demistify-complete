#!/usr/bin/env python3
"""Exercise the real demo without touching any recipient's index or credentials.

Run with venv/bin/python -B tools/demo_smoke.py from Project after setup. This is an
API integration test with a synthetic namespace, not a Clerk authentication test.
"""
import os
from pathlib import Path
import sys
import tempfile

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP / "tools"))
from handoff import environment

# Keep service credentials out of this test even when invoked from a customized
# Terminal. Model resources belong to this package's own installation.
clean = environment()
os.environ.clear()
os.environ.update(clean)
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(APP))


def main():
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="Demistify isolated demo ") as folder:
        try:
            os.chdir(folder)
            from fastapi.testclient import TestClient
            from main import app
            from core.supabase import SUPABASE_ENABLED
            assert not SUPABASE_ENABLED
            with TestClient(app) as client:
                archive = APP.parent / "Demo/LendingDesk.zip"
                response = client.post("/upload", data={"user_id": "handoff_demo_test"},
                                       files={"file": (archive.name, archive.read_bytes(), "application/zip")})
                assert response.status_code == 200, response.status_code
                queued = response.json()["num_chunks"]
                assert queued > 0
                summary = client.get("/file-summary", params={"user_id": "handoff_demo_test"}).json()
                assert summary["total_chunks"] == queued
                assert summary["code_files_count"] > 0 and summary["doc_files_count"] > 0
                other = client.get("/file-summary", params={"user_id": "handoff_other_test"}).json()
                assert other["total_chunks"] == 0
                concepts = []
                for intent in ("doc_to_code", "code_to_doc"):
                    graph = client.post("/graph-data", json={"user_id": "handoff_demo_test", "user_query": "When does a waiting reader block a loan renewal?", "intent": intent})
                    assert graph.status_code == 200, graph.status_code
                    body = graph.json()
                    assert body["num_concepts"] > 0 and body["layout"]["chunks"]
                    concepts.append(body["num_concepts"])
                unavailable = client.post("/concept-summary", json={"concept_id": "test", "label": [], "chunks": body["layout"]["chunks"]})
                assert unavailable.status_code == 503
                assert not Path("vectorstore/explanations.json").exists()
                print("PASS: actual demo upload, background indexing, isolated namespace, both retrieval intents, graph construction and optional explanation 503.")
                print("Observed chunks:", queued, "files:", summary["total_unique_files"], "concept counts:", concepts)
                print("NOT VERIFIED: browser/Clerk sign-in. Test index is disposable and is never packaged.")
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main()
