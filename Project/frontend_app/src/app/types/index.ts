/** Chunk doc types emitted by core/chunker.py. */
export type DocType = 'code' | 'pdf' | 'readme' | 'text';

/**
 * `/graph-data` returns a Counter over the doc_types actually present in a
 * concept, so any given key may be absent -- a concept drawn entirely from a
 * README comes back as `{ readme: 4 }`, with no `code` or `text` key at all.
 * Declaring `text` and `code` as required (the previous shape) told the
 * compiler those fields were always there and would have made
 * `dist.code.toFixed()` type-check while throwing at runtime.
 */
export type DocTypeDistribution = Partial<Record<DocType, number>>;

export interface Chunk {
  id: string;
  content: string;
  doc_type: DocType;
  source: string;
  /** Set by the chunker for code chunks only; absent for pdf/readme/text. */
  file_name?: string;
  /** Present on pdf chunks only. */
  page?: number;
  /** Position within `source` -- load-bearing for reading-order edges. */
  index: number;
}

export interface Concept {
  concept_id: string;
  label: string[];
  doc_type_distribution: DocTypeDistribution;
  chunks: Chunk[];
  num_chunks: number;
}

export interface QueryResponse {
  intent: string;
  concepts: Concept[];
  num_chunks: number;
  num_concepts: number;
}

export interface GraphNode {
  concept_id: string;
  type: string;
  chunk_index?: number;
  chunk_meta?: Chunk;
  x: number;
  y: number;
}

/**
 * Semantic-similarity edge. `weight` is a cosine similarity in [0, 1].
 */
export interface GraphEdge {
  source: string;
  target: string;
  weight: number;
}

/**
 * Reading-order edge. Deliberately a separate type from GraphEdge even though
 * the field names match: `weight` here is a raw chunk-index delta -- an
 * unbounded positive integer, not a [0,1] similarity. Treating the two as
 * interchangeable is what produced 65px-wide "edges" in the topological view.
 */
export interface DirectedGraphEdge {
  source: string;
  target: string;
  /** Chunk-index distance within `source_file`. Unbounded, >= 1. */
  weight: number;
  /** The file whose ordering decided this edge's direction. */
  source_file: string;
}

export interface GraphData {
  intent: string;
  num_concepts: number;
  concepts: Array<{
    concept_id: string;
    label: string[];
    doc_type_distribution: DocTypeDistribution;
    num_chunks: number;
  }>;
  layout: {
    chunks: GraphNode[];
    centroids: GraphNode[];
  };
  edges: GraphEdge[];
  directed_edges: DirectedGraphEdge[];
}

export interface ConceptExplanation {
  concept_id: string;
  label: string[];
  explanation: string;
}