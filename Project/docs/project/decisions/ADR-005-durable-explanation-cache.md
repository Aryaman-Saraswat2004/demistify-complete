# Reuse explanations by content

## Decision

A content-derived key allows equivalent concept material to reuse an explanation. The backend consults memory and a local JSON cache. The frontend can request explanations as soon as graph data arrives. A cache miss with an enabled provider can send excerpts to the remote service. Cache contents and machine state belong to the individual installation.

## Revisit when

Users need isolated per-account caching, explicit model-version invalidation or different retention and concurrency guarantees.

## Source

[explainer.py](../../../core/explainer.py) and [graph_builder.py](../../../core/graph_builder.py).
