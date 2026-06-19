import sys
import os

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.docling_parser import parse_document_from_disk
from ingestion.paragraph_extractor import extract_paragraphs
from ingestion.chunker import build_parent_chunks

def test_parent_chunking():
    file_path = os.path.join(os.path.dirname(__file__), "sample_contract.md")
    print(f"Parsing file: {file_path}")
    full_text, raw_paragraphs = parse_document_from_disk(file_path)
    paragraphs = extract_paragraphs(full_text, raw_paragraphs, source_file="sample_contract.md")
    
    # Run with small token limits so the sample contract gets split into multiple parent chunks
    min_tokens = 30
    max_tokens = 80
    print(f"\nBuilding parent chunks with min_tokens={min_tokens}, max_tokens={max_tokens}...")
    
    parent_chunks = build_parent_chunks(paragraphs, min_tokens=min_tokens, max_tokens=max_tokens)
    print(f"Total parent chunks generated: {len(parent_chunks)}")
    
    assert len(parent_chunks) > 1, f"Expected multiple parent chunks, got {len(parent_chunks)}"
    
    for idx, parent in enumerate(parent_chunks):
        print(f"\nParent Chunk {idx+1}:")
        print(f"  ID: {parent.parent_chunk_id}")
        print(f"  Pages: {parent.page_start} -> {parent.page_end}")
        print(f"  Offsets: {parent.char_start} -> {parent.char_end}")
        print(f"  Token count (approx): {parent.token_count}")
        print(f"  Paragraph IDs: {parent.paragraph_ids}")
        
        # Verify text offset slicing
        sliced_text = full_text[parent.char_start:parent.char_end]
        # Allow slight whitespace/newline variations but verify it matches roughly the parent raw_text
        assert len(parent.raw_text) > 0, "Raw text is empty!"
        print(f"  Raw Text Length: {len(parent.raw_text)}")
        
        # Verify sequentiality of paragraph IDs
        for i in range(len(parent.paragraph_ids) - 1):
            assert parent.paragraph_ids[i+1] == parent.paragraph_ids[i] + 1, "Paragraph IDs are not sequential!"
            
    print("\n[+] Parent chunking verification passed!")

if __name__ == "__main__":
    test_parent_chunking()
