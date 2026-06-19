import sys
import os

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from storage.postgres_client import PostgresClient

def test_postgres():
    print("Connecting to PostgreSQL...")
    client = PostgresClient()
    
    print("Initializing Database tables...")
    client.init_db()
    
    print("Clearing existing data...")
    client.clear_db()
    
    doc_id = "doc-test-123"
    source_file = "test_contract.pdf"
    
    print(f"Inserting document {doc_id}...")
    client.insert_document(doc_id, source_file)
    
    # Verify doc metadata
    meta = client.get_document_metadata(doc_id)
    assert meta is not None, "Document metadata not found!"
    assert meta['document_id'] == doc_id
    assert meta['source_file'] == source_file
    assert meta['supersedes_document_id'] is None
    
    parent_id = "parent-test-456"
    parent_data = {
        'parent_chunk_id': parent_id,
        'document_id': doc_id,
        'source_file': source_file,
        'raw_text': "This is some parent contract text. Section 1: Indemnification.",
        'page_start': 1,
        'page_end': 1,
        'char_start': 0,
        'char_end': 61,
        'paragraph_ids': [0, 1],
        'token_count': 15
    }
    
    print(f"Inserting parent chunk {parent_id}...")
    client.insert_parent_chunks([parent_data])
    
    child_id = "child-test-789"
    child_data = {
        'child_chunk_id': child_id,
        'parent_chunk_id': parent_id,
        'document_id': doc_id,
        'source_file': source_file,
        'raw_text': "This is some parent contract text.",
        'page_start': 1,
        'char_start': 0,
        'char_end': 34,
        'paragraph_id': 0,
        'token_count': 8,
        'embed_eligible': True
    }
    
    print(f"Inserting child chunk {child_id}...")
    client.insert_child_chunks([child_data])
    
    # Query back parent chunk
    print("Retrieving parent chunk by ID...")
    fetched_parent = client.get_parent_chunk(parent_id)
    assert fetched_parent is not None
    assert fetched_parent['raw_text'] == parent_data['raw_text']
    assert fetched_parent['token_count'] == parent_data['token_count']
    assert fetched_parent['paragraph_ids'] == parent_data['paragraph_ids']
    
    print("Retrieving parent chunks by document ID...")
    docs_parents = client.get_parent_chunks_by_document(doc_id)
    assert len(docs_parents) == 1
    assert docs_parents[0]['parent_chunk_id'] == parent_id
    
    # Test amendment link
    amended_doc_id = "doc-test-amendment-999"
    print(f"Inserting amended document {amended_doc_id} superseding {doc_id}...")
    client.insert_document(amended_doc_id, "amendment_1.pdf", supersedes_document_id=doc_id)
    
    meta_amend = client.get_document_metadata(amended_doc_id)
    assert meta_amend is not None
    assert meta_amend['supersedes_document_id'] == doc_id
    
    print("\n[+] PostgreSQL storage verification passed successfully!")

if __name__ == "__main__":
    test_postgres()
