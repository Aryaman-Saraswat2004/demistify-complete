#!/usr/bin/env python3
"""Exercise actual native imports, downloaded model, and token-budget contract."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"


def main():
    import nltk
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find("tokenizers/" + resource, paths=[os.environ["NLTK_DATA"]])
        except LookupError:
            if "--offline" in sys.argv or not nltk.download(resource, download_dir=os.environ["NLTK_DATA"], quiet=True):
                raise RuntimeError("Required NLTK resource unavailable")
    for name in ("fastapi", "uvicorn", "numpy", "scipy", "faiss", "sklearn", "onnxruntime", "tokenizers", "supabase", "routers.upload", "routers.query"):
        __import__(name)
    import numpy as np
    from core.models import get_embedder
    from core.token_budget import count_tokens, split_to_token_budget
    from core.supabase import SUPABASE_ENABLED
    if SUPABASE_ENABLED:
        raise RuntimeError("Supabase synchronization must stay disabled")
    vectors = get_embedder().encode(["concept maps", "Python code"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    chunks = split_to_token_budget("def process_request(): return parse_document()\n" * 200)
    assert chunks and all(count_tokens(c) <= 512 for c in chunks)
    print("PASS: native imports, local-only persistence, NLTK, real 384-D unit vectors and token-budget postcondition.")


if __name__ == "__main__":
    main()
