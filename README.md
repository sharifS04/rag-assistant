# ragkit: RAG Assistant with an Evaluation Harness

Ask questions over your own documents and get answers with cited sources. The part most RAG demos skip is here: **a retrieval evaluation harness** (hit@k and MRR) so you can measure whether a change actually helps.

**Stack:** Python, scikit-learn (TF-IDF), optional sentence-transformers embeddings, optional Claude for generation, FastAPI, Docker, pytest, GitHub Actions

## How it works

```
docs/*.md|txt|pdf ─► loader ─► chunking (paragraph-aware, overlapping)
                                    │
                                    ▼
                  retriever: TF-IDF (default)  |  dense embeddings (optional)
                                    │ top-k chunks + scores
                                    ▼
                  generator: LLM with citations (if ANTHROPIC_API_KEY set)
                             └─ else extractive fallback (no key needed)
                                    │
                                    ▼
                        FastAPI  /ask  /ingest  /health
```

The demo corpus (`docs/`) is a fictional bike shop's policies, and `eval/qa.json` holds 14 labelled questions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src

python -m ragkit.evaluate                 # retrieval metrics on the demo corpus
uvicorn ragkit.api:app --reload           # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long do refunds take?", "k": 3}'
```

To use your own documents: put `.md`/`.txt` files in a folder and run with `DOCS_DIR=path/to/folder`, or POST them to `/ingest`.

### Optional upgrades

```bash
pip install sentence-transformers && RETRIEVER=embeddings uvicorn ragkit.api:app
python -m ragkit.evaluate --retriever embeddings      # compare against TF-IDF
pip install anthropic && export ANTHROPIC_API_KEY=... # LLM-written, cited answers
```

## Evaluation

`python -m ragkit.evaluate` reports:

- **hit@k**: fraction of questions where the correct passage (right file *and* containing the key fact) is in the top k
- **mrr**: mean reciprocal rank (higher means the right passage ranks nearer the top)
- the list of missed questions, so you can debug them

### Results (fill in with your own runs)

| Retriever | hit@3 | MRR | Notes |
|---|---|---|---|
| TF-IDF | _run it_ | _run it_ | baseline, no downloads |
| Embeddings (MiniLM) | _run it_ | _run it_ | try on your own, larger corpus |

TF-IDF scores well on this small, keyword-rich corpus. The interesting comparison appears on a larger, messier corpus with paraphrased questions, so try your own documents and write up what you find.

## What I'd improve next

- Swap the in-memory index for a vector database (pgvector or Chroma) with persistence
- Hybrid retrieval (BM25 + embeddings) and a re-ranker
- Answer-level evaluation (faithfulness / groundedness), not just retrieval
- Streaming responses and a small web UI

## Tests & CI

```bash
pytest -q
```

Covers chunking behaviour, retrieval quality floor (fails CI if hit@3 regresses), unanswerable questions, and the API.
