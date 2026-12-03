import pickle
import os
import re
import logging
import numpy as np
from core.models import get_embedder

logger = logging.getLogger(__name__)

# Load once at module level
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # goes from core/ to backend/
MODEL_PATH = os.path.join(BASE_DIR, "intent_classifier.pkl")

clf = None

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
else:
    logger.warning(f"{MODEL_PATH} not found — classify_prompt will use the keyword fallback.")

# Keyword fallback, used whenever the trained classifier is unavailable.
# "doc_to_code" — the user describes behavior and wants the implementation.
_DOC_TO_CODE_HINTS = (
    "find code", "where is", "implementation of", "implements", "how is",
    "code that", "function that", "which file", "which function", "locate",
)
# "code_to_doc" — the user points at code/an identifier and wants an explanation.
_CODE_TO_DOC_HINTS = (
    "what does", "explain", "how does", "what is", "describe", "documentation",
    "walk me through", "summarize",
)


def _classify_by_keywords(prompt: str) -> str:
    text = prompt.lower()
    if any(hint in text for hint in _DOC_TO_CODE_HINTS):
        return "doc_to_code"
    if any(hint in text for hint in _CODE_TO_DOC_HINTS):
        return "code_to_doc"
    # No strong signal either way — default to the more common query shape.
    return "code_to_doc"


def classify_prompt(prompt: str) -> str:
    if clf is None:
        return _classify_by_keywords(prompt)

    try:
        embedder = get_embedder()
        embedding = embedder.encode([prompt])
        prediction = clf.predict(embedding)
        return prediction[0]
    except Exception as e:
        logger.error(f"classify_prompt failed, falling back to keywords: {e}")
        return _classify_by_keywords(prompt)
