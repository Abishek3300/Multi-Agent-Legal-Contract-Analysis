"""
Step 2 of ingestion: Paragraph extraction.

Takes raw Docling paragraphs and attaches the identifiers every later
citation depends on: paragraph_id, document_id, source_file.

Per the architecture doc fix: NO minimum-length filter is applied here —
all paragraphs are kept so citation integrity is never broken. The length
filter is applied later, only at embedding time (see chunker.py), so short
paragraphs (signature blocks etc.) are still stored and citeable but don't
get their own polluting vector.

Test this in isolation: tests/test_step2_paragraphs.py
The offset-verification test there is the most important test in this
whole pipeline — it confirms char_start/char_end actually slice out the
correct text from the source document.
"""
import uuid
from dataclasses import dataclass, field

from ingestion.docling_parser import RawParagraph


@dataclass
class Paragraph:
    paragraph_id: int
    document_id: str
    source_file: str
    text: str
    page_no: int
    char_start: int
    char_end: int
    token_count: int = field(default=0)


def estimate_tokens(text: str) -> int:
    """
    SIMPLIFIED: rough token estimate (chars / 4), good enough for chunk-size
    decisions. Swap for a real tokenizer (tiktoken) if you need precision —
    see ingestion/tokenizer_utils.py.
    """
    return max(1, len(text) // 4)


def extract_paragraphs(
    full_text: str,
    raw_paragraphs: list[RawParagraph],
    source_file: str,
    document_id: str | None = None,
) -> list[Paragraph]:
    """
    Converts RawParagraph (Docling output) into Paragraph (with stable IDs).
    full_text is passed in so callers can run the offset-verification check:
        full_text[p.char_start:p.char_end] == p.text
    """
    document_id = document_id or str(uuid.uuid4())
    paragraphs: list[Paragraph] = []

    for idx, raw in enumerate(raw_paragraphs):
        paragraphs.append(
            Paragraph(
                paragraph_id=idx,
                document_id=document_id,
                source_file=source_file,
                text=raw.text,
                page_no=raw.page_no,
                char_start=raw.char_start,
                char_end=raw.char_end,
                token_count=estimate_tokens(raw.text),
            )
        )

    return paragraphs


def verify_offsets(full_text: str, paragraphs: list[Paragraph]) -> list[str]:
    """
    Returns a list of error messages for any paragraph whose stored offsets
    do NOT slice out its own text from full_text. Empty list = all good.

    Run this in tests/test_step2_paragraphs.py against every sample contract
    before trusting the pipeline any further — see README build order.
    """
    errors = []
    for p in paragraphs:
        sliced = full_text[p.char_start:p.char_end]
        if sliced != p.text:
            errors.append(
                f"paragraph_id={p.paragraph_id}: offset mismatch.\n"
                f"  expected: {p.text[:80]!r}\n"
                f"  got:      {sliced[:80]!r}"
            )
    return errors