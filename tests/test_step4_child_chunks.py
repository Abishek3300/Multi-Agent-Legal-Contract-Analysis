import sys
import os

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.docling_parser import parse_document_from_disk
from ingestion.paragraph_extractor import extract_paragraphs
from ingestion.chunker import build_parent_chunks, build_child_chunks

def test_child_chunking():
    file_path = os.path.join(os.path.dirname(__file__), "sample_contract.md")
    print(f"Parsing file: {file_path}")
    full_text, raw_paragraphs = parse_document_from_disk(file_path)
    paragraphs = extract_paragraphs(full_text, raw_paragraphs, source_file="sample_contract.md")
    
    # 1. Build parents
    parent_chunks = build_parent_chunks(paragraphs, min_tokens=30, max_tokens=80)
    print(f"Generated {len(parent_chunks)} parent chunks.")
    
    # 2. Build children
    all_child_chunks = []
    for parent in parent_chunks:
        # Use small limits so sentences get grouped into child chunks
        children = build_child_chunks(parent, min_tokens=10, max_tokens=30, embed_min_tokens=10)
        all_child_chunks.extend(children)
        print(f"  Parent ({parent.parent_chunk_id[:8]}) split into {len(children)} child chunks.")
        
    print(f"\nTotal child chunks generated: {len(all_child_chunks)}")
    
    # 3. Verify character offsets and text match exactly
    errors = []
    for idx, child in enumerate(all_child_chunks):
        sliced_text = full_text[child.char_start:child.char_end]
        if sliced_text != child.raw_text:
            errors.append(
                f"Child {idx+1} Offset mismatch:\n"
                f"  Stored raw_text: {repr(child.raw_text)}\n"
                f"  Sliced from doc: {repr(sliced_text)}"
            )
        else:
            if idx < 5:
                print(f"\nVerified Child Chunk {idx+1}:")
                print(f"  Page: {child.page_start}")
                print(f"  Offsets: {child.char_start} -> {child.char_end}")
                print(f"  Text: {repr(child.raw_text)}")
                print(f"  Embed eligible: {child.embed_eligible}")
                
    if errors:
        print(f"\n[!] Offset verification failed with {len(errors)} errors:")
        for err in errors[:5]:
            print(err)
        raise AssertionError("Child chunk offset verification failed!")
        
    print("\n[+] Child chunking offset verification passed! All child slices match the source document exactly.")

if __name__ == "__main__":
    test_child_chunking()
