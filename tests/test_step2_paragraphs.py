import sys
import os
# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.docling_parser import parse_document_from_disk
from ingestion.paragraph_extractor import extract_paragraphs, verify_offsets

def test_paragraph_offsets():
    file_path = os.path.join(os.path.dirname(__file__), "sample_contract.md")
    print(f"Parsing file: {file_path}")
    full_text, raw_paragraphs = parse_document_from_disk(file_path)
    
    # Extract stable Paragraph objects
    paragraphs = extract_paragraphs(full_text, raw_paragraphs, source_file="sample_contract.md")
    print(f"Extracted {len(paragraphs)} paragraphs.")
    
    # Verify offsets
    errors = verify_offsets(full_text, paragraphs)
    if errors:
        print("\n[!] Offset verification failed with errors:")
        for err in errors:
            print(err)
        raise AssertionError("Offset verification failed!")
    else:
        print("\n[+] Offset verification passed! All character slices match exactly.")

if __name__ == "__main__":
    test_paragraph_offsets()
