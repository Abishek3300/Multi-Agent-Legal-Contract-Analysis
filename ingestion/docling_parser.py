"""
Step 1 of ingestion: Docling parsing.

Converts a PDF/DOCX into clean text with page numbers and character offsets
preserved against the ORIGINAL document text (not recalculated later).

Test this in isolation first: tests/test_step1_docling.py
"""
from dataclasses import dataclass
from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat


@dataclass
class RawParagraph:
    """One paragraph as extracted directly from Docling, before any chunking."""
    text: str
    page_no: int
    char_start: int   # offset into the FULL document text, not per-page
    char_end: int


def parse_document(file_path: str) -> tuple[str, list[RawParagraph]]:
    """
    Parses a PDF/DOCX with Docling and returns:
      - full_text: the complete concatenated document text (this is the
        offset reference frame — char_start/char_end below index into THIS string)
      - paragraphs: list of RawParagraph with page numbers and char offsets

    IMPORTANT: char_start/char_end must always be computed against full_text
    as actually returned here, never recalculated downstream. This is what
    makes citations trustworthy later (see architecture doc Section 4.2 note
    on "original-document offsets").
    """
    # Configure pipeline options for high accuracy with low memory footprint
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.do_picture_classification = False
    
    # Restrict batch sizes to 1 to process page-by-page and prevent std::bad_alloc OOM crashes
    pipeline_options.layout_batch_size = 1
    pipeline_options.table_batch_size = 1
    pipeline_options.ocr_batch_size = 1

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    result = converter.convert(file_path)
    doc = result.document

    full_text_parts: list[str] = []
    paragraphs: list[RawParagraph] = []
    cursor = 0

    # SIMPLIFIED: Docling's real API exposes richer structure (doc.texts, doc.tables,
    # page provenance per text item). This iterates text items and tracks a running
    # cursor to compute offsets. Inspect `result.document` in test_step1 and adjust
    # this loop to match the actual Docling version you have installed —
    # the API has changed across Docling releases.
    for item in doc.texts:
        text = item.text.strip()
        if not text:
            continue

        page_no = 1
        if hasattr(item, "prov") and item.prov:
            page_no = item.prov[0].page_no

        char_start = cursor
        char_end = cursor + len(text)

        paragraphs.append(
            RawParagraph(text=text, page_no=page_no, char_start=char_start, char_end=char_end)
        )

        full_text_parts.append(text)
        cursor = char_end + 2  # account for the "\n\n" joiner added below

    full_text = "\n\n".join(full_text_parts)
    return full_text, paragraphs


def parse_document_from_disk(file_path: str) -> tuple[str, list[RawParagraph]]:
    """Convenience wrapper that validates the path exists first."""
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Contract file not found: {file_path}")
    return parse_document(str(p))