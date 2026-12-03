# Build a graph for each question

## Decision

The retrieval path chooses candidate passages for the current question and intent. Clustering and layout operate on that subset. This keeps a result navigable and brings related code and prose into the same view. Cluster IDs, coordinates and links are specific to the current result. They do not supply a stable global taxonomy or a program dependency graph.

## Revisit when

A workflow needs persistent concepts across questions or a static dependency analysis. Verify the new semantics against the tasks users actually perform.

## Source

[clustering.py](../../../core/clustering.py) and [graph_builder.py](../../../core/graph_builder.py).
