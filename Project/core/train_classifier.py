import json
import pickle
import os
import sys

# Ensure backend root is in PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.models import get_embedder
from sklearn.linear_model import LogisticRegression

def train():
    print("Loading embedding model...")
    embedder = get_embedder()

    dataset_path = os.path.join(os.path.dirname(__file__), "../data/dataset.jsonl")
    
    prompts = []
    labels = []
    
    print("Reading dataset...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            prompts.append(data["prompt"])
            labels.append(data["label"])
            
    print(f"Loaded {len(prompts)} examples.")
    
    print("Generating embeddings (this may take a moment)...")
    X = embedder.encode(prompts, show_progress_bar=True)
    
    print("Training classifier...")
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X, labels)
    
    # Save only the classifier -- the 3.8 KB LogisticRegression.
    #
    # This used to also pickle the embedder itself to intent_encoder.pkl. That
    # produced a 134 MB file containing a second, redundant copy of a model
    # core/models.py already loads, and Phase 1 purged it from git history for
    # exactly that reason. It is also no longer possible: the embedder now wraps
    # a live ONNX Runtime InferenceSession, which is not picklable. Loading the
    # model is get_embedder()'s job, in this process, once.
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    classifier_path = os.path.join(base_dir, "intent_classifier.pkl")

    print(f"Saving classifier to {classifier_path}...")
    with open(classifier_path, "wb") as f:
        pickle.dump(clf, f)

    print("Training complete.")

if __name__ == "__main__":
    train()
