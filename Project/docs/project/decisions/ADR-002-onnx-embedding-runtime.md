# Encode with ONNX Runtime

## Decision

The embedder loads the quantized BGE-small export, pools the first token, and normalizes each result. Sorting batches by length and limiting the padded token budget bounds the work per inference call. The model and tokenizer must be available before offline use. Changing the encoder can change the meaning of every stored vector even if its dimension stays 384.

## Revisit when

A different language mix or an evaluation on a labeled workload justifies a new encoder. Plan to re-index and re-evaluate retrieval for that change.

## Source

[models.py](../../../core/models.py) and [embedding.py](../../../core/embedding.py).
