import sys
import os
# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.docling_parser import parse_document_from_disk

def test_docling_parser():
    file_path = os.path.join(os.path.dirname(__file__), "sample_contract.md")
    print(f"Parsing file: {file_path}")
    full_text, paragraphs = parse_document_from_disk(file_path)
    
    print("\n--- Parsed Full Text ---")
    print(full_text[:500] + "...")
    print(f"Total Paragraphs extracted: {len(paragraphs)}")
    
    assert len(paragraphs) > 0, "No paragraphs extracted!"
    for idx, p in enumerate(paragraphs[:5]):
        print(f"\nParagraph {idx+1}:")
        print(f"  Page: {p.page_no}")
        print(f"  Offsets: {p.char_start} -> {p.char_end}")
        print(f"  Text: {repr(p.text)}")
        
if __name__ == "__main__":
    test_docling_parser()
