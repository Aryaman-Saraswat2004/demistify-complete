# Store the index locally

## Decision

Each namespace has a FAISS index and a metadata sidecar under vectorstore. Local files keep the common upload and search paths available without a hosted database. A file lock coordinates writes and the index and metadata must agree on row count. Optional Supabase code is present. It requires private configuration and separate infrastructure. The supplied installer uses local storage.

## Revisit when

Multiple service instances need shared, authenticated storage, recovery guarantees or coordinated reads and writes.

## Source

[embedding.py](../../../core/embedding.py) and [retriever.py](../../../core/retriever.py).
