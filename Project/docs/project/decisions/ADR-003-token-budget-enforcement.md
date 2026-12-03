# Split oversized chunks before indexing

## Decision

File-aware chunking preserves source boundaries, but a small line count can still encode to many tokens. A second pass measures candidate chunks with the embedding tokenizer. It divides oversized text before metadata and vectors are persisted together. The encoder remains bounded by its context window. Splitting can separate nearby evidence and overlap can repeat a passage in a result.

## Revisit when

The encoder’s tokenization or context window changes, or labeled examples reveal that the split damages retrieval.

## Source

[chunker.py](../../../core/chunker.py) and [token_budget.py](../../../core/token_budget.py).
