"""
Steps 3 and 4 of ingestion: Parent chunks and Child chunks.

Parent chunks: paragraphs concatenated IN ORDER until the token window fills.
No similarity scoring — this was a deliberate simplification (see architecture
doc Section 4.3) to avoid the failure mode where two opposite legal clauses
score as "similar" under embedding-based grouping.

Child chunks: each parent split via spaCy's sentence segmenter, never a
character splitter, so legal sentences with embedded conditions
("shall, subject to Clause 7.3, indemnify...") are never cut mid-clause.

Test this in isolation: tests/test_step3_parent_chunks.py and test_step4_child_chunks.py
"""
import uuid
from dataclasses import dataclass, field

import spacy

from config.settings import settings
from ingestion.paragraph_extractor import Paragraph, estimate_tokens

# Loaded once at module level — loading spaCy per-call is slow.
# Run: python -m spacy download en_core_web_sm   (see README)
_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


@dataclass
class ParentChunk:
    parent_chunk_id: str
    document_id: str
    source_file: str
    raw_text: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    paragraph_ids: list[int] = field(default_factory=list)
    token_count: int = 0


@dataclass
class ChildChunk:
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
    embed_eligible: bool = True  # False for boilerplate-length text — see note below


def build_parent_chunks(
    paragraphs: list[Paragraph],
    min_tokens: int | None = None,
    max_tokens: int | None = None,
) -> list[ParentChunk]:
    """
    Sequential fill: walk paragraphs in document order, accumulate into the
    current parent chunk until max_tokens would be exceeded, then start a new one.
    """
    min_tokens = min_tokens or settings.parent_chunk_min_tokens
    max_tokens = max_tokens or settings.parent_chunk_max_tokens

    if not paragraphs:
        return []

    parents: list[ParentChunk] = []
    current: list[Paragraph] = []
    current_tokens = 0

    def flush():
        if not current:
            return
        parents.append(
            ParentChunk(
                parent_chunk_id=str(uuid.uuid4()),
                document_id=current[0].document_id,
                source_file=current[0].source_file,
                raw_text="\n\n".join(p.text for p in current),
                page_start=current[0].page_no,
                page_end=current[-1].page_no,
                char_start=current[0].char_start,
                char_end=current[-1].char_end,
                paragraph_ids=[p.paragraph_id for p in current],
                token_count=current_tokens,
            )
        )

    for p in paragraphs:
        # Hard cap: if adding this paragraph would exceed max_tokens AND we
        # already have at least min_tokens worth, close out the current parent.
        if current and current_tokens + p.token_count > max_tokens and current_tokens >= min_tokens:
            flush()
            current = []
            current_tokens = 0

        current.append(p)
        current_tokens += p.token_count

    flush()  # last group
    return parents


def build_child_chunks(
    parent: ParentChunk,
    min_tokens: int | None = None,
    max_tokens: int | None = None,
    embed_min_tokens: int = 30,
) -> list[ChildChunk]:
    """
    Splits one parent chunk into child chunks using spaCy sentence boundaries.
    Groups consecutive sentences until the target token window is reached.

    embed_min_tokens: children below this size are still created and stored
    (for citation integrity) but marked embed_eligible=False so they don't
    get embedded and pollute the vector index — see architecture doc fix
    on paragraph filtering moved to embedding-only.
    """
    min_tokens = min_tokens or settings.child_chunk_min_tokens
    max_tokens = max_tokens or settings.child_chunk_max_tokens

    nlp = get_nlp()
    doc = nlp(parent.raw_text)
    # Keep the spaCy sentence spans
    sentences = [sent for sent in doc.sents if sent.text.strip()]

    if not sentences:
        return []

    children: list[ChildChunk] = []
    current_sents: list = []
    current_tokens = 0

    def flush():
        if not current_sents:
            return
        start_char = current_sents[0].start_char
        end_char = current_sents[-1].end_char
        text = parent.raw_text[start_char:end_char]
        
        children.append(
            ChildChunk(
                child_chunk_id=str(uuid.uuid4()),
                parent_chunk_id=parent.parent_chunk_id,
                document_id=parent.document_id,
                source_file=parent.source_file,
                raw_text=text,
                page_start=parent.page_start,
                char_start=parent.char_start + start_char,
                char_end=parent.char_start + end_char,
                paragraph_id=parent.paragraph_ids[0] if parent.paragraph_ids else -1,
                token_count=current_tokens,
                embed_eligible=current_tokens >= embed_min_tokens,
            )
        )

    for sent in sentences:
        sent_tokens = estimate_tokens(sent.text.strip())

        if current_sents and current_tokens + sent_tokens > max_tokens:
            flush()
            current_sents = []
            current_tokens = 0

        current_sents.append(sent)
        current_tokens += sent_tokens

    flush()
    return children