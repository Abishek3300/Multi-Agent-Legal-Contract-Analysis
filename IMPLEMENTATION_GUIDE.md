# Multi-Contract Legal Analysis System — Architecture Summary

## Problem

Legal teams need to query across 200+ contracts and get accurate, evidence-backed answers — not just text search. The system must handle four query types that simple search can't answer reliably:

- **Absence** — "Does this contract include a force majeure clause?"
- **Comparative** — "Which contract has the riskiest liability clause?"
- **Aggregation** — "Which contracts contain auto-renewal clauses?"
- **Timeline** — "What are all the payment deadlines?"

**Constraint:** reasoning runs on a free-tier LLM API (e.g. Groq/OpenRouter), not a paid frontier tier — this shapes the concurrency design in Section 4.

---

## One-line summary

Every contract is split into small searchable pieces (child chunks) and larger readable pieces (parent chunks) sharing an ID. A question retrieves the right small pieces fast, fetches their matching larger pieces for context, has a specialist agent reason on them, and verifies every claim against real text before answering — always citing the exact contract, page, and characters.

---

## 1. Ingestion (once per contract, runs in parallel)

```
Docling → Paragraph extraction → Parent chunks (800–1200 tok) → Child chunks (250–350 tok) → Embed → Dual store
```

| Step | What happens | Why |
|---|---|---|
| Docling | Parses PDF/DOCX, extracts tables, OCR fallback | Deterministic, no LLM cost |
| Paragraph extraction | Every paragraph kept with **original-document** offsets | Citations must point at real source text, never a recalculated position |
| Parent chunks | Paragraphs concatenated in order until 800–1200 tokens | No similarity threshold to tune — avoids the failure mode where two opposite legal clauses score as "similar" |
| Child chunks | Parent split via spaCy sentence segmenter | Character splitters cut clauses mid-sentence (e.g. splitting an obligation from its condition); spaCy keeps sentences grammatically whole |
| Embedding | Only child chunks embedded, via **BGE-M3** (self-hosted, free) | One model gives dense + sparse + ColBERT vectors; no contract text leaves infrastructure |
| Storage | PostgreSQL = raw text + all metadata. Qdrant = vectors only | Vectors are an index, never the source of truth — agents always reason on real text |

**Note on paragraph filtering:** boilerplate-length paragraphs (signature blocks, page artifacts) are still stored for citation integrity, but excluded from embedding so they don't pollute search results.

**Amendments:** the schema tracks `supersedes_document_id` so an amendment overriding a base clause is surfaced at query time ("Clause X, as amended") rather than silently citing outdated text. Automatic precedence detection is hard; the system surfaces both versions and leaves judgment to a human where uncertain.

**Calibration, not guessing:** chunk size, the absence-agent threshold (below), and retrieval recall targets are all set by running 20 test queries against 50 sample contracts and measuring Recall@10 / Precision@10 — not assumed upfront.

---

## 2. Why four agents, and what each one does

A single retrieval-and-answer pattern doesn't fit every question type — each query type fails differently if handled generically, so each gets a dedicated agent:

### Absence agent
**Problem it solves:** a low similarity score doesn't prove a clause is missing — it might just use unusual wording.
**How:** retrieves candidates, flags "likely absent" only if all scores are below a calibrated threshold, then runs a mandatory LLM verification pass that reads the actual text and confirms — including checking for functionally equivalent clauses under a different name.

### Comparative agent
**Problem it solves:** "riskiest" only means something relative to the specific question — a pre-computed score would be stale.
**How:** scores risk at query time. Runs one global search across all contracts (cheaper than checking each individually), then groups results by contract. A safety net flags any contract with zero matches and gives it one fallback search, so an unusually-worded risky clause is never silently missed.

### Aggregation agent
**Problem it solves:** a global top-K search would surface only the most obvious matches and silently miss contracts where the clause exists but ranks lower.
**How:** must check every contract individually — fans out one retrieval + classification per contract, returning present/absent/uncertain. Uncertain cases get the same verification pass the absence agent uses. Wording variants ("auto-renewal" = "evergreen clause") are treated as equivalent.

### Timeline agent
**Problem it solves:** missing a single deadline is worse than missing a risk comparison — this query type cannot tolerate any recall loss.
**How:** fans out per contract like aggregation. Never extracts a date without its obligation. Resolves relative dates ("30 days after delivery") against the contract's actual execution date, normalizes to ISO 8601, and explicitly flags any date it cannot resolve rather than guessing.

**Shared rule across all four:** every agent reads raw parent-chunk text from PostgreSQL, never reasons from a vector score alone, and every output carries a citation.

---

## 3. Query pipeline (per question)

```
Router → Retrieval (hybrid + rerank) → Specialist agent(s) → Grounding check → Synthesis
```

- **Router** — one LLM call producing a structured execution plan (which agent(s), what sub-query, parallel or sequential). A compound question ("which contracts lack X AND have risky Y") activates two agents at once.
- **Supervisor** — owns execution: runs agents through a bounded concurrency pool (free-tier rate limits make unlimited parallel calls unrealistic), retries failures, merges results (e.g. intersection for "AND" queries), logs everything.
- **Retrieval** — hybrid dense+sparse search (BGE-M3) narrows to top-40, ColBERT rescoring narrows further, a cross-encoder reranker picks the final top-10. Retrieval strategy differs by query type: absence is scoped to one document; comparative uses global search with a safety net; aggregation and timeline use mandatory per-contract fan-out since they can't tolerate missed results.
- **Grounding check, two layers:**
  1. Deterministic — does the cited chunk exist, and does it contain the claimed entities/numbers, with matching negation (catches "Party A is liable" claimed against text that says they are *not*).
  2. LLM entailment — does the source text actually support the claim's full meaning, including conditions and exceptions. Catches subtler misrepresentation the deterministic layer can't.
- **Synthesis** — merges all agent outputs into one answer, every claim tagged with contract, page, character range, and a verbatim excerpt. Disagreements between agents are surfaced, never silently resolved.

---

## 4. Scale and cost design (free-tier constraint)

- No per-chunk LLM calls anywhere in ingestion — BGE-M3 and the reranker run locally, free.
- At query time, aggregation/timeline fan-out (one call per contract) runs through a **bounded concurrency pool** (e.g. 5–15 calls in flight) with a queue, exponential backoff on rate limits, and a retry cap — not unlimited parallel calls.
- **Worst case:** a compound query triggering both aggregation and timeline against 200 contracts means up to ~400 LLM calls, queued through the pool. Wall-clock time is `(calls / pool size) × latency` and should be measured against the actual free-tier provider, not assumed instant.
- One call per contract (not batched) was chosen over batching multiple contracts per call — batching risks the LLM cross-contaminating findings between contracts in one response, which breaks citation integrity. Batching (3–5 contracts per call max) is the fallback only if the free tier's limits make full fan-out impractically slow.

---

## 5. Tech stack

| Layer | Tool | Why |
|---|---|---|
| Parsing | Docling | Deterministic, free, handles tables/scans |
| Chunking | Paragraph fill + spaCy sentence split | No threshold tuning; grammar-aware |
| Embedding | BGE-M3 (self-hosted) | Dense+sparse+ColBERT in one model, free, data stays in-house |
| Raw store | PostgreSQL | Source of truth for citations and amendment links |
| Vector store | Qdrant (self-hosted) | Native hybrid search, free, no data leaves infrastructure |
| Reranking | BGE-reranker-large | Precision pass after ANN narrows candidates |
| Orchestration | LangGraph (Supervisor pattern) | Bounded concurrency, clear control flow, auditable |
| Reasoning | Free-tier LLM API | No-cost reasoning layer; requires schema validation + retries |
| Grounding | Deterministic matcher + LLM entailment | Catches both fabricated and subtly misrepresented claims |
| Output | Structured JSON + Markdown/PDF | Machine and human readable |

---

## 6. What makes this defensible

- Every claim traces to an exact contract, page, and character range — verified to point at the right text.
- Nothing is guessed where it can be measured: chunk size, absence threshold, and recall targets are all calibrated empirically.
- Retrieval strategy matches each query type's actual tolerance for missed results, not a one-size-fits-all approach.
- The grounding checker catches both fabricated citations and claims that quietly misrepresent what the source says.
- Fully self-hosted and free — no contract data leaves the organization's infrastructure, and the design accounts honestly for free-tier rate limits instead of assuming unlimited capacity.

##schema
ChildChunk:
    child_chunk_id: str
    parent_chunk_id: str
    document_id: str
    source_file: str
    raw_text: str
    page_start: int
    char_start: int
    char_end: int
    paragraph_id: int  # the paragraph this child chunk started in
    token_count: int = 0
  