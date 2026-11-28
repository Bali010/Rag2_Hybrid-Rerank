# RAG Approach 2 — Hybrid RAG (BM25 + Dense + RRF Fusion + Cross-Encoder Re-ranking)

An **advanced Retrieval-Augmented Generation** system that combines **sparse keyword search (BM25)** with
**dense semantic search**, merges the two rankings with **Reciprocal Rank Fusion**, and then **re-ranks** the
candidates with a **cross-encoder** before generating an answer with numbered source citations.

> This is Repository 2 of 2 for the "Practical Implementation – RAG Systems" task.
> Repository 1 implements a different approach: **Dense Vector RAG (embeddings + FAISS)**.

---

## 1. Approach

```
                      ┌──────────────── BM25 (sparse, keyword) ───────────┐
 Documents ─▶ Chunks ─┤                                                   ├─▶ RRF fusion ─▶ Cross-encoder ─▶ top-k ─▶ LLM ─▶ cited answer
 (.txt/.md/.pdf)      └──────────────── Dense (MiniLM, cosine) ───────────┘   (rank-based)    re-ranking       chunks
```

| Stage | What happens | File |
|---|---|---|
| **Document processing** | Loads `.txt`, `.md`, `.pdf` from `data/documents/` | `src/loader.py` |
| **Chunking** | Sentence-aware sliding window, ~100 words, 25-word overlap | `src/chunker.py` |
| **Sparse index** | **BM25 (Okapi) implemented from scratch**: TF, IDF and length normalisation | `src/bm25.py` |
| **Dense index** | `all-MiniLM-L6-v2` embeddings (384-d, normalised) kept in a NumPy matrix; cosine search | `src/dense.py` |
| **Fusion** | **Reciprocal Rank Fusion** `score = Σ 1/(60 + rank)` merges the two ranked lists | `src/fusion.py` |
| **Re-ranking** | `cross-encoder/ms-marco-MiniLM-L-6-v2` reads *(query, chunk)* together and re-scores the fused candidates | `src/reranker.py` |
| **Generation** | Top-k chunks are numbered `[1]`, `[2]`… in the prompt; the model answers and cites them | `src/generator.py` |
| **Evaluation** | Ablation: BM25 only vs Dense only vs Hybrid vs Hybrid + Re-rank (Hit@k, MRR) | `src/evaluate.py` |

### Why hybrid?
| Retriever | Strength | Weakness |
|---|---|---|
| **BM25** (sparse) | exact terms, rare names, IDs, acronyms (e.g. "HNSW", "GDPR", "L6-v2") | no understanding of synonyms/paraphrase |
| **Dense** (embeddings) | meaning, paraphrase, synonyms | can miss exact keywords |
| **Hybrid + RRF** | catches both kinds of match | needs a way to merge incompatible scores → RRF uses ranks only |
| **+ Cross-encoder** | much more precise relevance judgement | slow, so applied only to ~8 candidates |

Every `ask` prints a **trace** of what each stage returned, so you can see how the ranking changes from BM25 →
dense → fused → re-ranked.

### Document collection
`data/documents/` has 6 short articles on AI topics. `data/eval_questions.json` holds 8 questions, each with the
document that should answer it. Add your own `.txt` / `.md` / `.pdf` files and re-run `ingest` to use another corpus.

### Generator back-ends
| `--backend` | Model | Needs |
|---|---|---|
| `hf` *(default)* | `google/flan-t5-base` locally | nothing (≈1 GB download first time) |
| `anthropic` | Claude (default `claude-haiku-5-5`, override via `ANTHROPIC_MODEL`) | `ANTHROPIC_API_KEY` |
| `extractive` | none — returns best passage | nothing (used by `evaluate`) |

---

## 2. Setup

Requires **Python 3.9+**.

```bash
git clone https://github.com/Bali010/rag-hybrid-rerank.git
cd rag-hybrid-rerank

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`): `sentence-transformers` (embeddings + cross-encoder), `transformers`, `torch`,
`numpy`, `sentencepiece`; optional `anthropic` and `pypdf`. BM25 and RRF are written in plain Python — no extra library.

Optional, for the Claude back-end:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."      # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

---

## 3. How to run

```bash
# Step 1 - load, chunk and index documents (BM25 stats + embeddings). Run once.
python main.py ingest

# Step 2 - ask a question; prints the retrieval trace, the chunks used and the answer
python main.py ask "Which algorithm builds a multi-layer graph for nearest neighbour search?"

# Use Claude as the generator
python main.py ask "What is the EU AI Act?" --backend anthropic

# Interactive chat
python main.py chat

# Compare BM25 / Dense / Hybrid / Hybrid+Re-rank on the 8 sample questions
python main.py evaluate

# Full demo over all sample questions
python main.py demo
```

### Example output (format)
```
Q: Which algorithm builds a multi-layer graph for nearest neighbour search?
----------------------------------------------------------------------
  BM25 top     : [('05_embeddings_and_vector_search.txt::1', ...), ...]
  Dense top    : [('05_embeddings_and_vector_search.txt::1', ...), ...]
  ------------------------------------------
  [1] 05_embeddings_and_vector_search.txt::1 (rerank=...)  ...
----------------------------------------------------------------------
A: HNSW ... [1]
```

`python main.py evaluate` prints a table of this form (values depend on your machine's models and corpus):
```
Strategy              Hit@3     MRR
------------------------------------
BM25 only              ...      ...
Dense only             ...      ...
Hybrid (RRF)           ...      ...
Hybrid + Re-rank       ...      ...
```

---

## 4. Project structure
```
rag-hybrid-rerank/
├── main.py                  # CLI: ingest | ask | chat | evaluate | demo
├── requirements.txt
├── data/
│   ├── documents/           # document collection (6 .txt files)
│   └── eval_questions.json  # sample questions + expected source document
├── src/
│   ├── loader.py            # load documents
│   ├── chunker.py           # sentence-window chunking with overlap
│   ├── bm25.py              # BM25 from scratch (sparse retrieval)
│   ├── dense.py             # embeddings + cosine search (dense retrieval)
│   ├── fusion.py            # Reciprocal Rank Fusion
│   ├── reranker.py          # cross-encoder re-ranking
│   ├── generator.py         # prompt with numbered citations + LLM answer
│   ├── evaluate.py          # retrieval ablation (Hit@k, MRR)
│   └── pipeline.py          # ingest() and HybridRAG class
└── index/                   # generated: embeddings.npy + chunks.json (git-ignored)
```

## 5. Tunable parameters
| Parameter | Where | Default | Effect |
|---|---|---|---|
| `--chunk-size`, `--overlap` | `ingest` | 100 / 25 words | chunk granularity |
| `--k` | `ask/chat/demo/evaluate` | 3 | final chunks passed to the LLM |
| `candidates` | `HybridRAG.retrieve_hybrid_rerank` | 10 | depth taken from each retriever |
| `fused_pool` | same | 8 | candidates sent to the cross-encoder |
| BM25 `k1`, `b` | `src/bm25.py` | 1.5, 0.75 | term-frequency saturation / length normalisation |
| RRF `k` | `src/fusion.py` | 60 | smoothing constant |

## 6. Limitations
* The sample corpus is small, so all strategies may score high on it; the differences show up on larger, noisier collections.
* Dense vectors are in a NumPy matrix (exact search) — for very large corpora use FAISS/HNSW (see Repository 1).
* The cross-encoder adds latency per query; keep `fused_pool` small.
* `flan-t5-base` gives short answers and has a 512-token input limit; use the Claude back-end or a larger model for better text.
