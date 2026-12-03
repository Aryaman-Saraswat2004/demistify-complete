# How Demistify turns a question into a map

A maintainer searching for “where are the uploaded files indexed?” may need a Python function, a paragraph from a README and the connection between them. Demistify first finds candidate passages in the material that person indexed. It groups the returned evidence into concepts, assigns short labels and offers two ways to inspect the relationships. This chapter follows the data that makes those steps possible. [Query orchestration](../Project/routers/query.py)

## What is learned, stored and recomputed

| Stage | Unit of work | Output |
| --- | --- | --- |
| Pretrained encoder inference | One passage or question | A 384-value vector |
| Index construction | One accepted upload slice | More rows in a per-user FAISS index and its metadata list |
| Retrieval | One question and one intent | Up to 15 passages selected from that index |
| Unsupervised analysis | The passages returned for this question | Groups, keywords, coordinates and two edge lists |
| Optional text generation | Up to ten excerpts from one concept | A cached explanation |
| Optional supervised training | Labeled example prompts | A fitted two-class intent classifier |

Uploading material changes the searchable collection. The pretrained encoder's weights stay fixed. PCA and clustering fit on a small result set for each question. The only supplied training routine fits a separate logistic regression to example search intents. It runs independently of uploads. [Encoder](../Project/core/models.py) · [Optional trainer](../Project/core/train_classifier.py)

## From files to retrievable evidence

The file endpoint accepts PDF, Markdown and ZIP. Pasted text has a separate endpoint. The ZIP reader visits supported members in sorted relative-path order, skips generated and dependency material, and reads members directly from the archive. A chunk retains its text, type, source and per-source index. Code also carries a file name and PDF text carries a one-based page number. Two files called `utils.py` in different ZIP directories retain distinct source paths. [Ingestion routes](../Project/routers/upload.py) · [Chunkers](../Project/core/chunker.py)

| Source | How text becomes chunks | Coverage limit |
| --- | --- | --- |
| Python inside ZIP | Walk the AST. Emit function and async-function bodies, including nested definitions, plus class preambles. | Syntax errors and very short blocks can yield no passages. Ordinary top-level statements are outside the extractor's main units. |
| JS, JSX, TS, TSX inside ZIP | Recognize selected declaration patterns, then scan balanced braces while tracking strings. | Some valid syntax falls outside the patterns. |
| Java, C++, assembly inside ZIP | Buffer lines using declaration hints and brace balance. | The 200-character minimum and language-neutral rules can lose small blocks. |
| Markdown | Render to HTML and take text from the first three heading levels and paragraphs. | Lists and code blocks without a selected enclosing element may be omitted. |
| PDF, plain text | Extract text by PDF page where applicable. Split into paragraphs, then sentence groups targeting roughly 75 words. | Scanned images need external OCR. The first pass can preserve one very long sentence. |

A ZIP can also supply Markdown and plain-text members. PDF files follow the standalone PDF route. The HTTP upload defaults include 25 MiB for a file request and 1,500 retained chunks per upload. Above the chunk cap, round-robin selection visits each source in turn, then restores the selected chunks' original order. If the number of contributing sources exceeds the cap, some sources receive no slot. A new upload appends to the existing index, so the cap limits one upload's work. [Input and selection rules](../Project/core/chunker.py) · [Upload limits](../Project/routers/upload.py)

### The 512-token boundary

A code identifier may break into several model tokens. A word count cannot tell whether the encoder will see the end of a method. Every public chunker therefore passes its output through `enforce_token_budget`. It counts with the embedding model's tokenizer without enabling truncation. A 500-token chunk already fits and passes through. A 600-token chunk enters the splitter. The default 480-token target applies during subdivision. The hard ceiling is 512. [Budget implementation](../Project/core/token_budget.py)

The splitter reserves space for roughly 32 tokens of preceding context. It tries blank lines, newlines, sentence boundaries and spaces in that order, retaining the separators. A character-prefix search handles a segment without a usable boundary. It measures the pieces again after adding overlap because the seam can change tokenization. With zero overlap, concatenating the split pieces reproduces the input chunk exactly. The default overlap deliberately repeats context. The final pass renumbers chunks per source in emission order, preserving the source and page metadata. A missing tokenizer makes the upload fail explicitly. [Budget regression examples](../Project/tests/test_token_budget.py)

## Embeddings and the exact index

`OnnxEmbedder` runs the int8-quantized ONNX export of BGE-small-en-v1.5 on the CPU. The code requests a named model repository and filename, tries the local model cache first, and attempts a download on a cache miss. The runtime takes the final hidden state at the first token, the BGE classification token, as one representation for the sequence. Dividing each nonzero row by its Euclidean length produces a unit vector. The output is a 384-dimensional float32 array. The quantized model weights and float32 stored vectors are distinct representations. [Model loading and pooling](../Project/core/models.py)

The encoder sorts texts by token length, pads each batch to its longest sequence and restores each vector to the input's original position. A proposed batch must fit the padded cost `number of rows × longest sequence length`. Three rows of lengths 50, 60 and 70 use 210 padded positions. Adding a 500-token row would raise the cost to 2,000. A 1,024-token batch budget would start a new batch here. This policy controls per-call workload and padding. The chunk budget separately controls how much of each passage can be represented. [Batch planner](../Project/core/models.py)

The background worker embeds slices of up to 256 chunks. Under a per-user file lock, the writer appends normalized vectors to a FAISS `IndexFlatIP` and corresponding records to a list. Row `i` in one must describe record `i` in the other. Temporary files are read back, then promoted to the live `index.faiss` and `meta.pkl` paths, with backups when a previous pair exists. The swap consists of two file operations. Readers check for missing files, unreadable contents and a row count different from the metadata length. Count checks cannot detect two equal-length lists whose order differs. [Index persistence](../Project/core/embedding.py) · [Reader checks](../Project/core/retriever.py)

For nonzero query and passage vectors, cosine similarity is `dot(q, p) / (length(q) × length(p))`. Normalizing both gives `cosine(q, p) = dot(q, p)`. FAISS can therefore rank by decreasing inner product. For N indexed rows of dimension d, a flat scan does work proportional to N × d. At d = 384, raw float32 rows alone occupy 1,536 bytes each. Metadata, caches and temporary files add to that footprint. Flat search avoids approximate-neighbor tuning and allows a result's vector to be reconstructed directly by index row. [Similarity search](../Project/core/retriever.py)

## How intent changes the answer

For a search, the encoder receives the BGE passage-retrieval instruction followed by the question. The instruction is added only on the retrieval query side. The user can select a direction explicitly or request `auto`. For the latter, an available trained classifier predicts the direction from the raw prompt embedding. With no fitted model, keyword phrases select a direction, with implementation-seeking hints considered first. Unrecognized phrasing defaults to `code_to_doc`. [Intent classifier](../Project/core/classifier.py) · [Query encoder](../Project/core/retriever.py)

The route requests 15 results. The retriever asks FAISS for 30 neighbors, skips invalid row IDs, discards raw similarities below 0.2, multiplies the remaining scores by a type-specific weight and keeps up to 15. The weight changes the ranking only within the candidate set. A relevant document outside the original 30 cannot be recovered by boosting. [Query limits](../Project/routers/query.py) · [Ranking implementation](../Project/core/retriever.py)

| Intent | Code | README | Text or PDF |
| --- | --- | --- | --- |
| `code_to_doc` | 1.0 | 1.5 | 2.0 |
| `doc_to_code` | 2.0 | 1.0 | 1.0 |

**Worked example.** Suppose a method scores 0.74 and a README paragraph scores 0.60 against the same question. In `code_to_doc` the paragraph's score becomes 0.90 and it outranks the method. In `doc_to_code` the method scores 1.48 and the paragraph stays at 0.60. A raw score of 0.18 is removed in either mode before weighting. These are illustrative scores. The engine's weighted scores are ranking values, so a result greater than one is meaningful without being a probability. [Weights and cutoff](../Project/core/retriever.py)

## Turning neighbors into concepts

1. **Recover vectors.** The normal retrieval path attaches the exact stored vector for each selected row with `index.reconstruct`. The clustering stage removes that array from the chunk data sent to the browser. It encodes missing vectors only when another caller supplies chunks without embeddings.
2. **Handle a tiny result set.** Zero hits return zero concepts. One or two hits under the route's default form one concept with a frequency-based label.
3. **Find dense groups.** With more hits, PCA centers the vectors and projects onto directions of greatest variance. For these 384-dimensional inputs it retains between two and five components, never more than the number of hits minus one. Scikit-learn HDBSCAN groups in the reduced Euclidean space with minimum cluster size 2 and minimum samples 1. Its density hierarchy allows irregular groups and a noise label.
4. **Check the partition.** A single distinct label, or more than half the hits labeled as noise, triggers average-linkage agglomerative clustering on the original vectors. Starting from singletons, this method compares average cosine distance between groups and merges up to a distance threshold of 0.5. This threshold applies to group linkage. Some pairs within a resulting group may be farther apart. Residual HDBSCAN noise, when that partition is retained, is collected under “Miscellaneous.”
5. **Name each group.** Code-token cleanup separates identifiers, preserves recognizable comment text and removes common syntax terms. Each real concept becomes one document for a joint TF-IDF computation across the query's concepts. English stop words are filtered, single words and adjacent pairs compete, and sublinear term frequency reduces the effect of repetition. Up to three positive-weight terms label a group. A lone group or empty vocabulary falls back to frequent cleaned tokens, then to “Untitled Snippet” if needed.

The algorithm groups only the search results. A concept ID like `concept_0` can refer to a different set of passages on the next query. Keywords also depend on the other groups against which term rarity is measured. A new query can legitimately change both a file's neighbors and the label above it. [Grouping and naming](../Project/core/clustering.py)

## Reading the map

For each concept, the backend averages its members' original vectors. A second PCA projects the original chunk vectors and their centroids together into two display coordinates. This fit has a different input set and purpose from the PCA used for clustering. If the projection fails or has too few points, chunks use evenly spaced circular positions and a centroid takes its group's mean display position. One chunk is placed at the origin. The browser uses the coordinates to draw an interactive SVG. [Graph geometry](../Project/core/graph_builder.py) · [Map rendering](../Project/frontend_app/src/components/ConceptMap.tsx)

**Semantic links** compare centroids in the original embedding space. The mean across all distinct centroid pairs is the graph's local similarity threshold. Each concept keeps its strongest neighbor, then may add more pairs meeting the mean. Duplicate undirected pairs are suppressed. The default limit of three controls new edges added during one concept's pass. A popular neighbor can still have more than three incident edges, and two tightly knit groups can still occupy separate graph components.

**Reading-order arrows** compare concepts that share a source. The code compares their earliest chunk positions in that source, using `page × 1000 + index` for PDF records. The arrow points from the earlier position to the later one. Its weight is the position difference. Equal positions give no direction. Where two concepts share several files, the first qualifying shared source encountered supplies the arrow. The indices reflect extractor emission order and provide a reading hint. Establishing an actual function call or import requires checking the source. [Edge construction](../Project/core/graph_builder.py)

## Optional explanations and their scope

When a graph is ready, the dashboard sequentially prefetches concept summaries. Selecting a node also requests its summary. On a cache miss with a configured OpenRouter key, the server sends a prompt containing the first ten supplied chunk texts for that concept, or all of them for smaller groups. Use material suitable for that service whenever the integration is enabled. Graph construction itself uses local embeddings, clustering and keywords. [Dashboard requests](../Project/frontend_app/src/app/dashboard/page.tsx) · [Explanation service](../Project/core/explainer.py)

The server hashes those ordered input texts with SHA-256. It uses the digest for an in-memory lookup backed by `vectorstore/explanations.json`. An adequate cached answer can be returned without a key. On a miss, the implementation tries its configured models in sequence, accepts a stripped response of at least 120 characters and persists a successful answer. Failure produces a 503 on the summary endpoint. The length rule filters fragments. Factual accuracy still needs verification against the excerpts. The key omits model version and prompt version, so a change to either may leave an older cached explanation in use. [Cache and failure behavior](../Project/core/explainer.py) · [Regression examples](../Project/tests/test_explainer.py)

## The optional supervised experiment

The supplied JSONL contains 748 labeled rows, split between 382 `code_to_doc` and 366 `doc_to_code`. There are 698 distinct prompt strings. Repeated wording matters when designing a later evaluation. The trainer encodes each prompt with the pretrained encoder and fits scikit-learn `LogisticRegression(max_iter=1000, random_state=42)`. For two classes, a learned weight vector and intercept turn the features into a scalar of the form `w · x + b`. The logistic function turns that scalar into a class probability. The serving path uses the predictor's class label. [Example prompts](../Project/data/dataset.jsonl) · [Training routine](../Project/core/train_classifier.py)

The routine fits on the full file and writes the classifier to `intent_classifier.pkl` for a subsequent process to load. It has no held-out evaluation stage. To evaluate a future change, group duplicates and close paraphrases before splitting examples. Compare predictions against the keyword baseline and report the confusion matrix and per-class precision and recall. These measurements would assess intent prediction. Retrieval quality needs separate judged questions, passages and rank metrics. [Runtime selection](../Project/core/classifier.py)

## Ways to evaluate a future change

- **Retrieval quality.** Pick a small public or synthetic corpus, hand-label useful passages for each question, and compare modes on identical data. For recall@k, divide the number of relevant passages retrieved in the first k by the total number of known relevant passages in the corpus for that question. Reciprocal rank is the inverse rank of the first relevant passage, with zero assigned when none appears. Record both retrieval coverage and whether the best evidence appears early.
- **Ranking alternatives.** An exact identifier may be scarce in a semantic neighborhood. Combine a lexical index with dense retrieval and compare questions about named symbols separately from paraphrased behaviors. A cross-encoder could rerank the shortlist with joint question-passage input at greater compute cost.
- **Index growth.** Measure query latency, index size, append time and memory as the number of rows grows. An approximate index such as HNSW trades search work for index-building complexity, memory and possible missed neighbors. Compare it against the exact flat index on the same queries.
- **Graph usefulness.** Have readers locate a supporting passage and explain an edge. Record unsupported labels, missing source coverage and misleading arrows alongside retrieval scores. A technically correct nearest-neighbor ranking can still yield a hard-to-read map.

These are proposed experiments. The source implements the flat index, weighted shortlist and query-scoped map described above. [Retrieval](../Project/core/retriever.py) · [Clustering](../Project/core/clustering.py) · [Graph](../Project/core/graph_builder.py)
