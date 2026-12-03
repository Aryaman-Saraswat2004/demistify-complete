# Reading the source

Start with one user action and follow the data it produces. The central relationship is a normalized vector paired with a source chunk at the same row position. Ingestion creates that pair, retrieval chooses rows, clustering groups their contents, and the browser displays the supporting text.

## A map of the source tree

All paths in this chapter are relative to the handover folder. `Project/` contains the application. Keep the folder open alongside the guide and search for the exact function names shown here.

| Location under Project | What to read there |
| --- | --- |
| `main.py` and `routers/` | App startup, HTTP schemas, ingestion, querying and explanation routes |
| `core/` | Format-specific parsing, length control, embedding, persistence, search, concept formation and summaries |
| `data/` | Labeled prompt examples used by the optional intent classifier training script |
| `frontend_app/src/app/` | Shared layout, public landing screen, dashboard controller and graph wire types |
| `frontend_app/src/components/` | Uploader, question form, map, details panel and sidebar |
| `frontend_app/public/` and frontend configuration | Static SVG assets, TypeScript configuration, Next options, PostCSS and global styling |
| `scripts/` and launchers | Project diagnostics, readiness checks, operator tools and optional explanation warming |
| `tests/` | Python regression tests covering core behavior and selected cross-layer contracts |

## First pass through the application

1. Open `app = FastAPI(...)` and the two `include_router` calls. Then find the decorators in each router. This reveals the entire application-specific HTTP surface without starting a server. [Entry point](../Project/main.py) · [Upload router](../Project/routers/upload.py) · [Query router](../Project/routers/query.py)
2. Open `handleQuery` in the dashboard and the `GraphData` interface. Find `concepts`, `layout`, `edges` and `directed_edges` in the dictionary returned by `generate_graph`. The other two fields record the resolved intent and the number of concepts. [Dashboard](../Project/frontend_app/src/app/dashboard/page.tsx) · [Frontend wire types](../Project/frontend_app/src/app/types/index.ts)
3. Read `process_code_zip`, `enforce_token_budget` and `build_or_update_index`. Trace the fields that survive a split into the metadata list. [Chunker](../Project/core/chunker.py) · [Token budget](../Project/core/token_budget.py) · [Index writer](../Project/core/embedding.py)
4. Follow `retrieve_relevant_chunks` into `cluster_chunks` and the three graph builder calls. Observe where the original 384 coordinates are still available and where the API finally emits two display coordinates. [Retriever](../Project/core/retriever.py) · [Clustering](../Project/core/clustering.py) · [Graph builder](../Project/core/graph_builder.py)
5. Follow a concept click into `ConceptDetails`. Match the exact excerpts on screen to their origin in `layout.chunks`. The generated explanation has its own request, failure handling and cache. [Details](../Project/frontend_app/src/components/ConceptDetails.tsx) · [Explanation service](../Project/core/explainer.py)

## Backend entry point and boundaries

`main.py` builds the ASGI application Uvicorn runs. It loads environment settings, ensures the NLTK sentence resources are available and registers a startup lifespan. `_warm_up` requests a dummy embedding, then attempts to cache embeddings for the example questions. A failed warm-up is logged and later requests may retry. The lightweight status routes identify the process. They cannot establish that model assets, index files or optional services are healthy. Importing this entry point may access NLTK resources and importing its dependencies may create a runtime directory. Use a recipient working copy for execution. [Entry point](../Project/main.py)

The upload router owns request validation, parsing dispatch and scheduling. The query router composes the services and translates known failures into HTTP responses. Most data-processing logic lives in ordinary Python functions under `core/`. You can inspect `cluster_chunks` and `compute_edges` without understanding the entire FastAPI lifecycle. [Upload router](../Project/routers/upload.py) · [Query router](../Project/routers/query.py)

## Trace one uploaded document

Consider a synthetic ZIP containing `guide/README.md` and a Python module. The following is a source trace. Its output counts depend on the actual contents.

1. `FileUpload.handleIndexFiles` reads a chunk-count baseline, checks file size and posts one multipart request per selected file. `upload_file` reads bytes in one-MiB pieces and runs its parse function in Starlette's thread pool. [Uploader](../Project/frontend_app/src/components/FileUpload.tsx) · [Upload handler](../Project/routers/upload.py)
2. `process_code_zip` sorts normalized member paths, excludes unsupported or generated files, and routes eligible members to a parser. For `guide/README.md`, `_markdown_chunks` converts Markdown to HTML and takes the text of headings at levels 1 through 3 and paragraphs. The source is the member's relative path. `extract_python_chunks` walks the Python AST for class preambles, functions and async functions, retaining sufficiently long spans. An invalid Python syntax tree can yield zero code chunks for that member. [Parsers](../Project/core/chunker.py)
3. `_finalize` delegates to `enforce_token_budget`. It measures against the untruncated tokenizer, splits over-window chunks and renumbers the emission index per source. Metadata such as `source` and `page` accompanies each resulting piece. A 500-token semantic chunk already fits the 512-token hard limit. The 480-token target guides subdivision of over-window inputs. [Token enforcement](../Project/core/token_budget.py)
4. `cap_chunks` samples across sources if the cap is exceeded. The response reports both the queued and dropped counts. `_process_and_index` discards the in-memory index cache before working through the queued list. For each slice, `embed_chunks` passes only the content strings to the model. [Upload worker](../Project/routers/upload.py) · [Embedding and storage](../Project/core/embedding.py)
5. `OnnxEmbedder.encode` groups similar-length inputs under a padded token budget. `_encode_batch` creates input IDs and attention masks, runs CPU inference, takes the first token's vector and normalizes it. The caller receives vectors restored to the original input order. This restoration is essential because the index writer pairs vectors with chunks by position. [Encoder](../Project/core/models.py)
6. `build_or_update_index` adds normalized float32 vectors to `IndexFlatIP` and appends chunk records with generated IDs. `_write_pair_atomically` reopens temporary output to validate it before replacing the live files. At the end of the worker, `save_index_to_supabase` runs only when configured. `file_summary` returns counts from a readable pair. [Index writer](../Project/core/embedding.py) · [Summary endpoint](../Project/routers/query.py)

### How parsing depends on input

| Input | Extraction unit and source detail |
| --- | --- |
| Direct PDF | PyPDF2 extracts text page by page. Paragraphs and sentences produce chunks with a one-based page number. Image-only pages need separate OCR before upload. |
| Direct Markdown | Headings and paragraphs selected by the Markdown/Beautiful Soup path. Some list, table or code-block material can fall outside that selector. |
| Pasted text or ZIP text member | Paragraphs and NLTK sentences are grouped around a 75-word target before token budgeting. Pasted text defaults to the source label `pasted_text`. |
| Python in a ZIP | AST-based spans with a minimum content length. The extraction scope can omit short definitions, imports or module-level statements. |
| JavaScript or TypeScript in a ZIP | Pattern and brace scanning for recognized declarations, including eligible JSX/TSX files. Coverage depends on syntax. |
| Other supported ZIP code | Java, C++ and assembly extensions enter a heuristic fallback. Small regions and unrecognized files can yield no chunks. |

## Four positions and an ID

Several fields point to different things. Mixing them up can make a correct map look as though it shows the wrong passage.

| Value | Meaning | Scope |
| --- | --- | --- |
| FAISS result row | Numeric position used as `metadata[row]` and for vector reconstruction | An accumulated index |
| `chunk_meta.index` | Emission position within the source for this parse | A source in one upload |
| `chunk_index` | Position of the chunk in its concept's current list | One graph response |
| `concept_id` | Cluster label such as `concept_0` or the residual `unclustered` group | One graph response |
| `chunk_meta.id` | Generated UUID of the stored chunk record | One appended chunk |

The reading-order code uses `chunk_meta.index` and PDF page information. The details panel uses the chunk's ID to manage expanded rows. A new query can create a different `concept_0`, and re-uploading the same file can introduce a fresh set of chunk IDs with repeated source names and positions. [Index writer](../Project/core/embedding.py) · [Graph builder](../Project/core/graph_builder.py) · [Details panel](../Project/frontend_app/src/components/ConceptDetails.tsx)

## Trace a question and a click

The query form trims the question and passes one of three modes to the dashboard. Enter submits, Shift+Enter inserts a newline, and the example questions can populate the form. The dashboard posts the user ID, text and mode to `/graph-data`. A successful response containing concepts changes the dashboard to visualization. An empty result leaves a notice on the query screen. [Question form](../Project/frontend_app/src/components/QueryInterface.tsx) · [Dashboard controller](../Project/frontend_app/src/app/dashboard/page.tsx)

For `auto`, `classify_prompt` uses a locally trained classifier when present and otherwise follows keyword rules. `retrieve_relevant_chunks` resolves the validated pair, embeds the question with the BGE query prefix, searches by inner product, filters, then reranks. Its chunk copies get a reconstructed embedding. `_resolve_chunks_and_embeddings` strips that temporary field from the public record. The stored metadata stays usable when the next query selects another set. [Intent selection](../Project/core/classifier.py) · [Retriever](../Project/core/retriever.py) · [Clustering](../Project/core/clustering.py)

For each group, `project_chunks_and_centroids` emits a list of chunk points with their original records and a list of centroid points. `compute_edges` chooses semantic neighbors. `compute_directed_edges` compares earliest positions where two concepts share a source. The graph response's `concepts` array contains labels and counts. The actual text is under `layout.chunks[].chunk_meta.content`. This distinction also explains why the frontend's `GraphData` interface is the best guide to the active endpoint. [Graph response](../Project/routers/query.py) · [GraphData type](../Project/frontend_app/src/app/types/index.ts)

`ConceptMap` fits returned coordinates to its SVG viewport, chooses edge styles for the selected view, and handles zoom, pan, hover and selection. The sidebar computes a possible reading order with Kahn's algorithm. `ConceptDetails` looks up neighbors in the two edge collections and displays chunk sources and content alongside the explanation. [SVG rendering](../Project/frontend_app/src/components/ConceptMap.tsx) · [Sidebar](../Project/frontend_app/src/components/Sidebar.tsx) · [Concept details](../Project/frontend_app/src/components/ConceptDetails.tsx)

The dashboard starts a sequential summary prefetch for a new nonempty graph. A new prefetch generation supersedes later requests in the previous loop, and two consecutive failures end the current loop. Clicking a node can also request its summary. Both paths submit that concept's chunk objects. `summarize_concept` hashes up to ten ordered excerpts and returns a usable cached entry first. On an eligible miss it tries configured OpenRouter models in order, rejects short or unsuccessful output, and persists a usable answer. A provider failure can therefore appear in the details panel while source excerpts and graph navigation still work. [Dashboard controller](../Project/frontend_app/src/app/dashboard/page.tsx) · [Explanation generation](../Project/core/explainer.py)

## Source files for a second pass

| Follow-up question | Where to look |
| --- | --- |
| How does the UI establish a session? | Read the Clerk provider, public landing-page buttons and route matcher. [Layout](../Project/frontend_app/src/app/layout.tsx) · [Landing page](../Project/frontend_app/src/app/page.tsx) · [Middleware](../Project/frontend_app/src/middleware.ts) |
| Which math changes the result? | Compare the raw similarity floor, intent multipliers, cluster fallback and edge construction. [Retriever](../Project/core/retriever.py) · [Clusters](../Project/core/clustering.py) · [Edges](../Project/core/graph_builder.py) |
| What can actually be trained here? | `train()` reads labeled prompts, embeds them, fits logistic regression and writes a local classifier. Runtime encoding uses pretrained ONNX weights. [Training script](../Project/core/train_classifier.py) · [Labeled examples](../Project/data/dataset.jsonl) |
| What information can leave the process? | Compare storage initialization and conditional index synchronization with the explanation request body. [Storage client](../Project/core/supabase.py) · [Index I/O](../Project/core/embedding.py) · [Explanation I/O](../Project/core/explainer.py) |
| Why do memory numbers differ across systems? | `memory_usage` distinguishes current RSS from Linux's process data, peak RSS on Darwin and an unavailable reading. [Memory telemetry](../Project/core/telemetry.py) |
| Which rules describe the frontend build? | Next options, TypeScript paths, Tailwind/PostCSS and the CSS imported by the root layout. [Next config](../Project/frontend_app/next.config.ts) · [TypeScript config](../Project/frontend_app/tsconfig.json) · [PostCSS](../Project/frontend_app/postcss.config.mjs) · [Global CSS](../Project/frontend_app/src/app/globals.css) |

The project diagnostics provide another view of the assumptions behind the application. The project doctor checks source shape and contracts and has additional runtime checks. The readiness checker looks at local prerequisites, model assets, demo state and services. The explanation warmer runs the sample-query pipeline and can call a provider when configured. The recipient installation controller lives in `Project/tools/`. Use the installation and operation chapter for its entry points and acceptance checks. [Project doctor](../Project/scripts/project_doctor.py) · [Readiness checker](../Project/scripts/readiness_check.py) · [Explanation warmer](../Project/scripts/warm_explanations.py) · [Installation and operation](05-install-and-operate.md)

## Read the tests as specifications

Each row identifies a claim you can check in source. A test definition explains the intended behavior. Consult the separate verification material to determine which tests ran against this handover.

| Contract | Test modules |
| --- | --- |
| Same basenames in distinct directories keep distinct source paths. Long chunks preserve content, ordering and token bounds. | [ZIP parsing](../Project/tests/test_chunker_zip.py) · [Token budgets](../Project/tests/test_token_budget.py) |
| Indexing preserves row correspondence and refuses inconsistent data. The reader validates a pair before caching it. | [Writer integrity](../Project/tests/test_index_integrity.py) · [Reader integrity](../Project/tests/test_retriever_integrity.py) |
| A repeated source name can add chunks without increasing the file count. | [UI and API progress contract](../Project/tests/test_indexing_progress_contract.py) |
| An unavailable key or failed model produces a recoverable condition. A usable cached entry can satisfy an explanation request. | [Explanation tests](../Project/tests/test_explainer.py) |
| Encoder defaults, explicit configuration and platform-specific memory reporting have distinct behaviors. | [Embedder configuration](../Project/tests/test_embedder_config.py) · [Memory telemetry](../Project/tests/test_telemetry.py) |
| Startup scripts, control-center actions and diagnostics have explicit checks. | [Backend startup](../Project/tests/test_startup_script.py) · [Control center](../Project/tests/test_control_center.py) · [Doctor](../Project/tests/test_project_doctor.py) · [Readiness](../Project/tests/test_readiness_check.py) |

## A practical reading exercise

Pick a question about one concept in the demo. Find the field that selects an intent weight, the condition that drops a weak match, the call that reconstructs the stored vector and the statement that attaches the source text to a point. Then sketch how the same point appears on a graph with one concept and on a graph with several. You should be able to explain why the single-concept response can still have evidence and an explanation even when its two edge lists are empty. [Retrieval](../Project/core/retriever.py) · [Graph construction](../Project/core/graph_builder.py) · [ML and retrieval study](03-ml-and-retrieval.md)
