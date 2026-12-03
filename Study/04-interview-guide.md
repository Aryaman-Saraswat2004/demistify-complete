# Technical interview field guide

Start with one question about a project and finish at a piece of source that answers it. In an interview, that concrete trace makes the architecture easier to explain. The examples below use neutral descriptions of the software. Personal experience belongs in an answer only when the speaker can describe work they actually performed.

## Two ways to introduce the project

**About 30 seconds.** “Demistify helps someone explore an unfamiliar codebase alongside its documentation. A user indexes source and text locally, asks a question, then explores groups of relevant excerpts on an interactive map. The map shows both semantic relationships and possible reading order. I can open the source behind a node and check the evidence for myself. A separate service can generate a prose explanation when configured.”

**About two minutes.** “Suppose a new maintainer wants to know where a file becomes searchable. They can upload a small source ZIP containing functions and a README. The backend extracts passages with their source paths, checks that each fits the encoder's token window, and runs a pretrained CPU model to obtain normalized vectors. It stores the vectors in an exact FAISS index and saves the corresponding metadata beside it. A question is embedded and matched to up to 30 initial candidates. The selected intent can favor documentation or implementation before the best 15 surviving passages go forward.

“The backend groups this small result set, derives labels from distinctive terms and projects chunks and concept centers into two dimensions. The browser can switch between semantic connections and arrows inferred from positions in a shared file. A selected group exposes its excerpts. Optionally, the backend can send those excerpts to OpenRouter for a summary and reuse the answer when the same ordered content recurs. I would judge the system by whether its cited passages answer the question and whether the reader can find the implementation. The labels and positions are aids to inspection.” [Query path](../Project/routers/query.py) · [ML and retrieval chapter](03-ml-and-retrieval.md)

## Foundations

### What problem does the map solve?

An unfamiliar identifier may appear only in code while a README describes the same behavior in ordinary language. Dense retrieval can bring both types of evidence into one view. A reader can inspect a group, compare source files and follow a reading-order hint. **Follow-up.** For a known function name, an ordinary exact text search can be simpler. Demistify becomes interesting when the question describes behavior in different words. [Retriever](../Project/core/retriever.py) · [Concept detail panel](../Project/frontend_app/src/components/ConceptDetails.tsx)

### What exactly is one search result?

One result is a retained chunk such as a function body or document paragraph, together with its type, source and position. A concept collects some of those chunks for one question. **Follow-up.** A single source can appear in several concepts when different passages address different parts of the question. Click through to the individual passages to support an explanation. [Chunkers](../Project/core/chunker.py) · [Concept grouping](../Project/core/clustering.py)

### What is the difference between an embedding and a keyword?

A BGE embedding is a fixed-length numeric representation used to compare passages. A displayed keyword is a word or phrase selected *after* retrieval to distinguish a group from the other groups. **Follow-up.** Removing a common stop word in the labeler changes labels. The retrieval encoder still reads the passage as supplied. [Encoder](../Project/core/models.py) · [Labeler](../Project/core/clustering.py)

### Does an upload train the AI?

The upload runs an existing encoder and appends new records. A separate training script can fit logistic regression on labeled question embeddings to predict an intent. A query can also request a direction explicitly. **Follow-up.** Finding a new method in a query result is evidence that the method was indexed. It does not demonstrate any change in model weights. [Index writer](../Project/core/embedding.py) · [Intent trainer](../Project/core/train_classifier.py)

### Where does the visible graph come from?

The FastAPI query route returns concepts, chunk and centroid coordinates, and both edge lists. A React component draws an SVG and handles the pan, zoom, selection and view mode. **Follow-up.** Switching from semantic to reading-order edges on an existing graph uses data already present in the response. Submitting a different query asks the backend for another graph. [Graph route](../Project/routers/query.py) · [Map UI](../Project/frontend_app/src/components/ConceptMap.tsx)

### What would work without the explanation provider?

With the model assets, local dependencies and index available, the backend can still retrieve chunks, group them, produce labels and return a map. The summary route can reuse an adequate cached explanation. A fresh summary needs a configured provider. A browser session also has its own Clerk setup requirement. **Follow-up.** A successful health response demonstrates that a process answered a lightweight endpoint. Demonstrating retrieval requires a graph request over indexed material. [API routes](../Project/routers/query.py) · [Explanation cache](../Project/core/explainer.py)

## Implementation questions

### Follow one method from ZIP to screen

The ZIP reader keeps the method's relative file path. Python AST traversal extracts the method if it meets the size condition. The token pass may divide it into overlapping pieces and numbers these per source. The worker encodes a slice, appends each vector and its metadata, then the retriever can reconstruct a shortlisted vector by row ID. The graph response exposes the chunk text through `layout.chunks[].chunk_meta`. **Follow-up.** Two files with the same basename remain distinct because their ZIP-relative paths differ. [ZIP reader](../Project/core/chunker.py) · [Writer](../Project/core/embedding.py) · [Graph layout](../Project/core/graph_builder.py)

### Why do word count and token count both appear?

Sentence grouping gives prose a readable first cut. The encoder tokenizes into subwords and truncates at 512 tokens, so each final chunk needs an exact count. A 500-token chunk fits. A chunk above 512 is subdivided using a target of 480 and some preceding context. **Follow-up.** A truncating counting tokenizer could report 512 for every long passage and let missing suffixes go undetected. Read the regression that checks a counting tokenizer on long text. [Budget](../Project/core/token_budget.py) · [Budget tests](../Project/tests/test_token_budget.py)

### Why can inner product provide cosine ranking?

For two unit vectors their dot product is their cosine similarity. FAISS `IndexFlatIP` compares this quantity directly. The query is encoded with a passage-retrieval instruction and normalized. **Follow-up.** Normalizing passages but leaving query lengths variable could preserve ordering within some single-query comparisons while changing the meaning of a fixed raw-score cutoff across queries. Normalizing both sides makes 0.2 a comparable cosine threshold. [Embedding storage](../Project/core/embedding.py) · [Query encoding](../Project/core/retriever.py)

### How can a less similar document outrank code?

Suppose code scores 0.72 and a PDF scores 0.48. In documentation-seeking mode the PDF's adjusted score is 0.96, above 0.72. In implementation-seeking mode the code's score becomes 1.44 and the PDF stays at 0.48. **Follow-up.** In either mode, a raw 0.19 would be discarded first. Weighting can only reorder the surviving shortlist, and two modes may produce the same chunks on an all-code corpus. These numbers illustrate the calculation. [Scoring loop](../Project/core/retriever.py)

### Why split a batch by tokens as well as chunks?

An index write slice contains up to 256 chunks. A single encoder call has a separate padded-token budget. Sorting by length and filling a batch according to rows times padded width avoids paying for heavily padded short texts. The wrapper writes results back into their original input slots. **Follow-up.** If that last step vanished, row counts could still agree while every vector pointed at the wrong metadata. A test should check row-to-input correspondence with distinctive controlled inputs. [Batch planner](../Project/core/models.py) · [Background worker](../Project/routers/upload.py)

### Why do two PCA fits appear in one question?

The first uses only retrieved chunk vectors and reduces the dimensions for density clustering. The second places both chunks and their centers in two dimensions for display. Semantic edge weights still use centroid similarity in the original space. **Follow-up.** Two visually close points can differ along axes omitted from the display. Inspect the listed excerpts and edge data before drawing a conclusion. [Clustering PCA](../Project/core/clustering.py) · [Display PCA](../Project/core/graph_builder.py)

### How does the UI know indexing finished?

It reads the current chunk total before upload, adds the queued count from the response, then polls `/file-summary` for that target. File counts can stay constant when the same source name contributes new passages. **Follow-up.** The target is a per-user aggregate. Concurrent uploads from another tab could advance it. A durable per-job ID and job-specific counter would support stronger completion reporting. [Upload UI](../Project/frontend_app/src/components/FileUpload.tsx) · [Progress contract tests](../Project/tests/test_indexing_progress_contract.py)

## Architecture, ML and security

### Why try HDBSCAN and then agglomerative clustering?

HDBSCAN can find a variable number of dense groups and mark noise. A neighborhood of at most 15 passages sometimes offers too little density structure. With one distinct label or a majority of noise, Demistify switches to average-linkage clustering with cosine distance 0.5 on original vectors. **Follow-up.** Fixed-k k-means would require choosing how many topics each question should contain. Compare candidate methods on manually judged result sets, including a single-topic query and one with unrelated matches. [Partition selection](../Project/core/clustering.py)

### Is a reading-order edge a dependency?

It records which concept appears earlier according to the earliest positions the extractor assigned in a shared source. The weight is a positional gap. **Follow-up.** A helper can be defined after its caller, and Python AST traversal order for nested definitions can differ from physical line order. For a dependency map, add explicitly typed import or call edges from a language-aware analysis and evaluate ambiguous cases separately. [Directed edges](../Project/core/graph_builder.py) · [Python extraction](../Project/core/chunker.py)

### Why can two explanations labeled “concept_0” differ?

Concept IDs restart within each query. The server hashes the first ten ordered chunk texts to identify the evidence used in a summary. Distinct inputs can therefore have the same display ID and get different answers. **Follow-up.** The key omits the model name and prompt version. A future version can include a prompt revision and provider policy in the cache key when reproducibility or regeneration matters. [Summary cache](../Project/core/explainer.py) · [Cache tests](../Project/tests/test_explainer.py)

### How are interrupted writes handled?

Writers lock per user, write a temporary index and metadata file, re-open them and check the row count, preserve the previous pair, then replace each file. The read path rejects partial or inconsistent pairs. **Follow-up.** Two file renames leave an interval between promotions. For a stronger snapshot contract, write a versioned immutable pair and atomically switch one pointer to the complete generation. Compare extra storage costs, cleanup and recovery behavior. [Writer and rollback](../Project/core/embedding.py) · [Reader integrity tests](../Project/tests/test_retriever_integrity.py)

### What do Clerk and the backend each verify?

Clerk protects the browser dashboard route. The UI retrieves a user ID and sends it in its requests. The Python routes use the supplied ID to locate data and do not verify a Clerk session token. CORS constrains which browser origins can read cross-origin responses. It does not authenticate a caller. **Follow-up.** A shared deployment would need verified server-side identities, authorization of each data operation and safe mapping from identities to storage keys. The present design fits a trusted local demonstration. [Browser middleware](../Project/frontend_app/src/middleware.ts) · [Backend middleware](../Project/main.py) · [Routes](../Project/routers/upload.py)

### Where can uploaded material travel?

The local pair includes source text in the metadata. If optional remote storage is enabled, index and metadata can be copied to its bucket. With OpenRouter configured, a cache miss sends up to ten concept excerpts in the explanation prompt. Automatic prefetch can do this as soon as the graph appears. **Follow-up.** A digest used as a cache key does not anonymize the source text in the prompt or the saved answer. For a local-only demonstration, use suitable sample data and leave optional external integrations unconfigured. [Storage code](../Project/core/embedding.py) · [Provider request](../Project/core/explainer.py) · [Prefetch](../Project/frontend_app/src/app/dashboard/page.tsx)

### Which costs grow with the corpus?

Exact similarity search scans all indexed vectors for a question. An append slice also requires reading and rewriting the accumulated pair. The 1,500-chunk default applies per upload. Multiple uploads can grow well beyond it. **Follow-up.** HNSW or an external vector store could reduce large-scale query cost. First measure latency, memory, disk writes and relevance at increasing corpus sizes while keeping the pipeline and questions fixed. Per-query clustering already runs on a small shortlist. [Index lifecycle](../Project/core/embedding.py) · [Retrieval](../Project/core/retriever.py)

### How would you establish model quality?

For intent prediction, separate near-duplicate prompts before selecting test data, keep a keyword baseline and inspect class-specific errors. For retrieval, ask maintainers to identify relevant passages independently of the displayed result, then compute recall@k and reciprocal rank. For summaries, check each factual claim against the supplied excerpts and record unsupported statements. **Follow-up.** Passing a unit test for scoring arithmetic or a successful demo run establishes behavior on those inputs. An accuracy or latency claim needs a defined dataset, protocol and reported observations. [Trainer](../Project/core/train_classifier.py) · [Study and evaluation examples](03-ml-and-retrieval.md)

## Debugging at the whiteboard

| Observation | First discriminating check | What you can infer |
| --- | --- | --- |
| Upload returns “queued” but no map is available | Compare baseline, queued chunks and current total. Inspect the local worker's completion or error message. | Parsing can succeed while a later embed or write fails. A zero-chunk upload schedules no useful work. |
| `/file-summary` shows zero for prior data | Compare the graph endpoint's status with the summary count. Use the project's diagnostics on a trusted local copy. | A 404 on local query suggests absence. A 503 with an inconsistent-index detail calls for rebuilding from the input. |
| An index exists but a question yields zero concepts | Check represented source paths, then use a question about a known passage and inspect the cutoff. | Parsing omissions, the upload sample or the raw similarity floor can each limit the result. |
| The map loads and the description panel reports unavailable | Confirm whether a key is intentionally absent. Check provider status or exception type in backend logs. | A 503 from the summary route can coexist with useful local retrieval. Never print a key to diagnose it. |
| Labels look generic, while returned chunks answer the question | Compare the labels with cleaned identifier tokens and the other groups' vocabulary. | Frequency fallback or common terms can explain a poor label. A retrieval change may be unnecessary. |
| Second upload of the same archive increases chunk count | Compare source names and chunk totals before and after the operation. | Appends create additional rows. Refresh affects the stored index, so any demonstration reset belongs in a disposable workspace. |

For any one row, identify the first function you would inspect and state which observation would disprove your initial explanation. [Upload route](../Project/routers/upload.py) · [Query route](../Project/routers/query.py) · [Retriever](../Project/core/retriever.py)

## A demonstration you can rehearse

1. **Set the question.** Choose an included, shareable sample in which a behavior appears both in prose and a function. Pick a question before looking at the map. Record one path you expect to be relevant. If using the app's own source as a study example, “How does the retriever re-rank results by intent?” is an available UI query.
2. **Show the evidence entering the system.** On a configured local installation, note the starting chunk count, upload the sample and observe its queued count and progress. Explain the difference between a source file and a stored chunk. For an offline reading rehearsal, trace the same action in the upload route.
3. **Compare the two directions.** Run the same question with explicit documentation and implementation intents. Name a file actually present in each result. If both look similar, inspect the returned source types and available candidates before promising that a toggle must change the picture.
4. **Read one link honestly.** Select one semantic relationship, find a phrase in each endpoint's supporting evidence and explain what they share. Switch to reading order and locate the source where that order is meaningful. A graph with no shared source can have no reading-order arrows.
5. **Finish at the code.** Use the details panel to inspect chunks. Locate the corresponding file in the handover and point to the relevant operation. If live explanations are unavailable, the label, source and excerpts still support this step. If a summary appears, cross-check a claim against the evidence.

Use observed queries, results and file names when presenting a live run. For a paper walkthrough, state that the example is illustrative. [Example queries](../Project/frontend_app/src/components/QueryInterface.tsx) · [Detail panel](../Project/frontend_app/src/components/ConceptDetails.tsx)

## A practical study sequence

| Session | Read and practice | Evidence of understanding |
| --- | --- | --- |
| 1. Request contract | Start at the dashboard, trace upload and query handlers, and sketch the wire payloads. | Explain how the UI knows an upload was queued and which response first contains a map. |
| 2. Input and index | Follow one Python method or Markdown paragraph through the chunker, token budget and append logic. | Name the metadata fields that survive and explain how a vector finds its text again. |
| 3. Ranking and grouping | Reproduce the worked score example, then outline the two PCA stages and clustering fallback. | Predict which mode favors each passage and what happens with zero, two or many hits. |
| 4. Boundaries and failures | Read the middleware, persistence path and explanation tests. Work through two debugging rows. | Distinguish local state, browser authentication, optional service traffic and server authorization. |
| 5. Practice and extend | Give both project introductions, perform the demo or offline trace, and design one judged retrieval experiment. | Defend one design choice, name its cost and state what evidence could justify changing it. |

For a final check, close the guide and draw the entire flow from memory. Mark the place where the model first sees source text, the place that chooses the top 15, the points at which PCA runs, and the optional outbound explanation request. Then verify the drawing against the implementation. [Upload route](../Project/routers/upload.py) · [Query route](../Project/routers/query.py) · [Explanation service](../Project/core/explainer.py)
