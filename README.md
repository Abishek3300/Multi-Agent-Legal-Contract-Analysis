# Legal Contract Multi-Agent RAG — Skeleton

This is a **simplified, runnable skeleton** matching the architecture in `legal_contract_rag_architecture_summary.md`.
It is built to be wired up and extended in Antigravity, tested **one component at a time**, not run end-to-end blind.

## What this is / is not

- IS: real, importable code for every layer — ingestion, storage, retrieval, 4 agents, supervisor, grounding.
- IS: using Strands Agents + Gemini 2.5 Flash, matching your stack decision.
- IS NOT: a finished, battle-tested system. Simplifications are marked `# SIMPLIFIED:` in comments.
- IS NOT: guaranteed bug-free without you running the test files in `tests/` against your own API key and DB.

## Setup order (matches our agreed step-by-step plan)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Start Postgres + Qdrant locally (see docker-compose.yml)
docker compose up -d

cp config/.env.example config/.env
# Edit config/.env: add your GEMINI_API_KEY
```

## Build/test order — do these in sequence, do not skip

1. `tests/test_step1_docling.py` — parse one sample PDF, inspect output
2. `tests/test_step2_paragraphs.py` — extract paragraphs, verify offsets against source text
3. `tests/test_step3_parent_chunks.py` — build parent chunks, check token counts
4. `tests/test_step4_child_chunks.py` — build child chunks via spaCy, check no mid-sentence cuts
5. `tests/test_step5_embedding.py` — embed sample text, check vector shapes + similarity sanity check
6. `tests/test_step6_postgres.py` — write/read chunks, verify parent-child join works
7. `tests/test_step7_qdrant.py` — store vectors, run a manual similarity search
8. `tests/test_step8_end_to_end_ingestion.py` — full ingestion on 2-3 real contracts
9. `tests/test_step9_router.py` — test the router agent in isolation with sample queries
10. `tests/test_step10_agents.py` — test each of the 4 agents individually
11. `tests/test_step11_full_query.py` — full query pipeline, supervisor + agents + grounding + synthesis

## Folder structure

```
ingestion/      - Docling parsing, chunking, embedding
storage/        - PostgreSQL + Qdrant clients and schema
agents/         - 4 specialist agents + router + supervisor + grounding checker
query/          - Query pipeline orchestration (retrieval + rerank)
config/         - Settings, .env
tests/          - One test file per build step (see order above)
```

## Known simplifications (search `# SIMPLIFIED:` in code)

- Cross-encoder reranking uses a placeholder scoring function — swap in a real `BGE-reranker-large` call.
- ColBERT vector fusion is stubbed — BGE-M3's dense+sparse hybrid is implemented; ColBERT rescoring is a TODO.
- Bounded concurrency pool uses a basic `asyncio.Semaphore` — no exponential backoff retry yet, just a TODO marker.
- Amendment/supersession (`supersedes_document_id`) field exists in schema but no detection logic — manual tagging only.
- Two-layer grounding checker: layer 1 (deterministic) is implemented; layer 2 (LLM entailment) is a working but minimal prompt — tune it against real outputs.