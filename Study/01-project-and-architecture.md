# Project and architecture

Demistify turns a question about a collection of source code and documents into an interactive map of relevant passages. A reader can inspect the passages behind each concept, compare related concepts, and see where material occurs within a shared file. This chapter traces the journey from an upload to the evidence displayed in the browser.

## The problem and the product

A reader who knows a function name can search for it directly. Someone learning an unfamiliar project often starts with a question such as “Where does the app decide what to keep from an upload?” That decision may appear under different names in the parser, upload handler and README. Demistify searches across those representations, groups the results for that question, and keeps a link between each group and its source text.

| Reader's objective | What the application provides |
| --- | --- |
| Locate an implementation from a description | Semantic retrieval with a mode that favors code |
| Understand code in context | A mode that favors documentation and allows related code to appear |
| Decide what to read next | A graph of related concepts and a second view based on order in shared sources |
| Check an interpretation | Original chunk text, source names, document types and optional generated explanations |

Typical uses include onboarding to a small repository, preparing a source-backed technical demonstration, and comparing a README with its implementation. Each query produces a new map. A different question or another upload can change which chunks qualify, how they group and which labels appear.

## Requirements expressed in the implementation

| Requirement | Observable behavior |
| --- | --- |
| Add source material | Accept a PDF with extractable text, a Markdown file, a supported code ZIP, or a text paste |
| Keep a usable local index | Append normalized vectors and corresponding chunk records, reopening both on subsequent requests |
| Keep the upload interface responsive | Parse in a worker thread, queue embedding after parsing, and publish completed index slices |
| Bound resource usage | Limit upload reads and ZIP members, subdivide long chunks, cap chunks per upload, and batch by padded token count |
| Preserve search integrity | Reject unreadable index pairs or a count mismatch before serving chunk text |
| Handle scarce evidence | Return fewer results or an empty map when candidates fall below the similarity floor |
| Keep explanations optional | Serve retrieval, graph data and source text independently of an OpenRouter response |

The source specifies these behaviors. Benchmarks, machine compatibility and results from executed checks belong in the handover's verification material.

## System map

The Next.js application and the Python service are separate processes. The browser sends fetch requests to FastAPI directly. Clerk participates in the web session. The encoder and FAISS search run in the Python process. Supabase Storage and OpenRouter each have a separate, optional role.

```mermaid
flowchart TD
    UI[Browser dashboard] -->|Page and assets| Web[Next.js server]
    Web -->|Route protection| Clerk[Clerk]
    UI -->|Web session| Clerk
    UI -->|HTTP requests| API[FastAPI routes]
    API -->|Index and query| ML[Local encoder and retrieval]
    ML -->|Vectors and chunk records| Disk[Local vectorstore]
    API -->|Optional index sync| Cloud[Supabase Storage]
    API -->|Concept summary| Summary[Explanation cache]
    Summary -->|Cache miss with key| Provider[OpenRouter]
```

| Layer | Technologies and responsibilities |
| --- | --- |
| Web application | Next.js App Router, React, TypeScript and Tailwind CSS. React renders an interactive SVG map. |
| HTTP service | FastAPI, Pydantic, Uvicorn, Starlette thread-pool parsing and in-process background tasks. |
| Parsing | Python AST, a JavaScript/TypeScript block scanner, NLTK sentence tokenization, PyPDF2, Markdown and Beautiful Soup. |
| Embedding and search | Quantized BGE-small-en-v1.5 via CPU ONNX Runtime, Hugging Face tokenizers, NumPy and a FAISS flat inner-product index. |
| Concepts and coordinates | scikit-learn PCA, HDBSCAN, agglomerative clustering and TF-IDF. Directed edges also use source positions. |
| Persistence and integration | FAISS and pickle files, file locks, a JSON explanation cache, optional Supabase Storage and OpenRouter's chat API. |

Direct Python dependencies are pinned. The frontend's manifest gives allowed version ranges and its npm lockfile records the resolved tree. [Python requirements](../Project/requirements.txt) · [Frontend manifest](../Project/frontend_app/package.json) · [npm lockfile](../Project/frontend_app/package-lock.json)

## Authentication, authorization and data destinations

The root layout wraps the web app with `ClerkProvider`. The landing page offers modal sign-in and sign-up, then sends an authenticated visitor to `/dashboard`. Middleware allows the landing page and protects other matched routes with `auth.protect()`. The dashboard waits for Clerk to load, obtains `userId`, and passes it to the upload and query components. [Root layout](../Project/frontend_app/src/app/layout.tsx) · [Route middleware](../Project/frontend_app/src/middleware.ts) · [Dashboard](../Project/frontend_app/src/app/dashboard/page.tsx)

The API uses the caller-supplied `user_id` to select an index directory. It has no independent Clerk token verification or ownership check. Its CORS settings control which browser origins can read responses. The default allowed origin is `http://localhost:3000`, with credentials disabled. Treat the backend, its local files and any configured storage bucket as a trusted local workspace. A shared deployment would need verified identities and server-side authorization for every index operation. [App and CORS configuration](../Project/main.py) · [Upload routes](../Project/routers/upload.py) · [Query routes](../Project/routers/query.py)

| Operation | Data destination |
| --- | --- |
| Upload or paste | The local service receives content. The local metadata file retains chunk text and source names. |
| Search | The local encoder produces the query vector. The browser receives selected chunks, graph labels and coordinates. |
| Sign in | The web application uses the recipient's Clerk instance. |
| Enable Supabase | The server can sync both the index and its text-bearing metadata to the configured bucket. |
| Enable OpenRouter | A summary cache miss can send up to the first ten selected chunks of a concept to a provider. The dashboard starts prefetching after a successful graph. |

For a local, source-only demonstration, leave optional provider credentials unset. First use may still need access to model, tokenizer, NLTK, frontend font or Clerk resources. The supplied installation controller uses local index storage and expects the Supabase settings to be blank. [Installation and operation](05-install-and-operate.md) · [Embedding runtime](../Project/core/models.py) · [Explanation service](../Project/core/explainer.py) · [Frontend layout](../Project/frontend_app/src/app/layout.tsx)

## From upload to searchable evidence

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as Upload route
    participant Worker as Index worker
    participant Store as Local index
    UI->>API: Read baseline chunk count
    UI->>API: Upload file or paste text
    API->>API: Parse, enforce token budget, cap
    API-->>UI: Queued count and dropped count
    API->>Worker: Run background task
    par Each slice of up to 256 chunks
        Worker->>Store: Embed, append and verify pair
    and While indexing runs
        UI->>API: Poll file summary
        API->>Store: Load validated pair
        API-->>UI: Current total chunks
    end
```

The browser reads the current count before posting. The upload route reads file data within a default 25 MiB ceiling and selects a parser by filename extension. It runs parsing and token budgeting before returning. ZIP processing reads selected members without extracting a directory tree. The default ceilings are 5,000 members, 100 MiB of cumulative bytes read from eligible members and 500 KiB per source file. A round-robin cap selects up to 1,500 chunks per upload, preserving the selected chunks' original order. More source files than the cap can still leave some files unrepresented. [Upload handler](../Project/routers/upload.py) · [Chunker](../Project/core/chunker.py)

The queued count is the number of accepted chunks. The background worker encodes them in slices of up to 256 and publishes a new local pair for each slice. The browser polls every three seconds for up to 80 polls and compares the latest readable count with the baseline plus the queued count. This is aggregate progress for the index. Concurrent uploads or a failed baseline read can make it a poor measure of any one job. An interrupted job can leave an earlier slice available for search. The worker records failures in the server log. [Progress UI](../Project/frontend_app/src/components/FileUpload.tsx) · [Index writer](../Project/core/embedding.py)

## From question to graph

```mermaid
flowchart TD
    Query[Question and intent] --> Search[Encode query and search FAISS]
    Search --> Select[Filter and reweight candidates]
    Select --> Group[Cluster and label retrieved chunks]
    Group --> Project[Project chunks and centroids]
    Group --> Similar[Compare concept centroids]
    Group --> Order[Compare shared source positions]
    Project --> Map[Graph response and source chunks]
    Similar --> Map
    Order --> Map
```

`generate_graph` resolves an automatic or explicit intent and requests up to 15 chunks. The retriever first asks FAISS for up to 30 candidate row positions, applies a raw similarity floor and reranks by document type. The clustering code can reuse each candidate's stored vector. The graph builder derives coordinates, semantic edges and reading-order edges from the selected concepts. [Graph endpoint](../Project/routers/query.py) · [Retriever](../Project/core/retriever.py) · [Graph builder](../Project/core/graph_builder.py)

In semantic view, a line joins concepts whose full-dimensional centroids the edge algorithm selects by cosine similarity. In reading-order view, an arrow records which concept first appeared earlier in one source shared by the pair. The arrow's weight is a source-position difference, and the UI scales stroke widths for the current edge set. The sidebar computes an ordering and marks partial paths when directed edges form a cycle. File order is evidence of reading context. It cannot establish a call graph or a prerequisite between two ideas. [SVG map](../Project/frontend_app/src/components/ConceptMap.tsx) · [Ordering and navigation](../Project/frontend_app/src/components/Sidebar.tsx)

## HTTP contract

All paths below are relative to the backend origin in `NEXT_PUBLIC_BACKEND_URL`. The upload and query routers register directly on the app. FastAPI also exposes its generated OpenAPI schema and documentation at its default development URLs. [App entry point](../Project/main.py)

| Method and path | Request | Successful response |
| --- | --- | --- |
| GET `/` | None | `status` and `service` identifying the backend |
| GET `/keep-alive` | None | `status` equal to `ok` |
| POST `/upload` | Multipart `file` and `user_id` | Queue status, user ID, `num_chunks`, `dropped_chunks`, message |
| POST `/upload-text` | JSON `user_id`, `text`, optional `label` | Same queue shape. Default label is `pasted_text`. |
| GET `/file-summary` | Query parameter `user_id` | Unique sources, code sources, document sources and total chunks |
| POST `/graph-data` | JSON `user_id`, `user_query`, `intent` | Resolved intent, concepts, count, layout and both edge sets |
| POST `/concept-summary` | JSON `concept_id`, `chunks`, optional string array `label` | Concept ID, label and explanation string |
| POST `/refresh-index` | JSON `user_id` | Message after clearing that user's local index and configured remote pair |

The graph query requires at least two characters. Valid intents are `auto`, `code_to_doc` and `doc_to_code`. The summary route accepts a generic list and expects each item to be a graph layout chunk object containing `chunk_meta.content`. Its label defaults to an empty array. [Wire types](../Project/frontend_app/src/app/types/index.ts) · [Query routes](../Project/routers/query.py)

| Response | How to interpret it |
| --- | --- |
| 200 with zero queued chunks | Parsing found no indexable content. This can happen with an image-only PDF. |
| 200 with zero summary counts | No readable pair is available, or the index contains no chunks. The summary deliberately uses zeros for read failures too. |
| 200 with zero concepts | The query ran against an available pair and no candidates cleared the filter. |
| 400 or 413 on a file | Check whether the format can be parsed, then the archive and size limits. The standalone file route accepts ZIP, PDF and Markdown. Plain text can be pasted or included in a ZIP. |
| 404 or 503 on a graph | Missing index usually yields 404. An inconsistent pair or a load/retrieval problem can yield 503. |
| 422 | Inspect the request schema, including the query length and allowed intent values. |
| 503 on upload or summary | An upload can lack a usable length tokenizer. A summary can lack its key or an acceptable provider response. These are distinct dependencies. |

## Persistence and operating limits

Within the running project, `vectorstore/<user_id>/index.faiss` stores vectors and `meta.pkl` stores the corresponding list of chunks. Row position ties the files together. A writer takes a per-index lock, checks the previous pair, validates temporary output, preserves the old pair during replacement and attempts rollback on a promotion error. A pair of filesystem renames cannot form one transaction. Readers reject structural mismatches, but equal-length unrelated files cannot be identified by a count check alone. Only load stores created and controlled by the same trusted installation. [Index writer](../Project/core/embedding.py) · [Index reader](../Project/core/retriever.py)

The server's optional explanation cache lives at `vectorstore/explanations.json`. Its keys depend on ordered chunk contents, so a recurring concept can reuse an explanation across queries. It is shared across index directories. Clearing one user's index leaves this separate cache in place. With both Supabase settings present, the backend also uses the `faiss-indexes` bucket. Local files take precedence when both exist. A partially present local pair is treated as inconsistent. [Explanation cache](../Project/core/explainer.py) · [Optional storage client](../Project/core/supabase.py)

Three limits shape the conclusions a reader can draw. First, additions append to the index, so re-uploading can duplicate passages. Second, the graph describes a small retrieved subset and its coordinates are fit again for each question. Third, the explanation is generated from selected excerpts and may miss relationships outside them. Use the source filenames, chunk text and actual repository to check any consequential interpretation. The next chapter follows those records through the code. [Source walkthrough](02-source-walkthrough.md)
