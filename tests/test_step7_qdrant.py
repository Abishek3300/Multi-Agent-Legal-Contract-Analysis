import sys
import os
import uuid
import random

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from storage.qdrant_client import QdrantClientWrapper

def generate_random_vector(dim=1024):
    vec = [random.uniform(-0.1, 0.1) for _ in range(dim)]
    # Normalize
    norm = sum(x*x for x in vec) ** 0.5
    return [x/norm for x in vec]

def test_qdrant():
    print("Connecting to Qdrant...")
    client = QdrantClientWrapper()
    
    print("Initializing Qdrant Collection...")
    client.init_collection()
    
    doc_id_1 = "doc-qdrant-1"
    doc_id_2 = "doc-qdrant-2"
    
    # Let's mock 3 child chunks
    # Chunk 1 (Payment term - semantically matched and lexically matched)
    dense_1 = generate_random_vector()
    # Add a strong direction
    dense_1[0] = 0.9 
    norm = sum(x*x for x in dense_1) ** 0.5
    dense_1 = [x/norm for x in dense_1]
    
    # Chunk 2 (Unrelated - semantically and lexically different)
    dense_2 = generate_random_vector()
    dense_2[0] = -0.9
    norm = sum(x*x for x in dense_2) ** 0.5
    dense_2 = [x/norm for x in dense_2]
    
    # Chunk 3 (Another Payment term under doc_id_2)
    dense_3 = [x for x in dense_1] # copy dense_1 to make it semantically identical
    
    # Sparse vectors: mapping token IDs to weights
    sparse_1 = {1001: 0.8, 1002: 0.5, 9999: 0.1}
    sparse_2 = {2001: 0.9, 2002: 0.4}
    sparse_3 = {1001: 0.7, 3001: 0.6}
    
    chunks = [
        {
            'child_chunk_id': str(uuid.uuid4()),
            'parent_chunk_id': 'parent-q-1',
            'document_id': doc_id_1,
            'source_file': 'contract_1.pdf',
            'raw_text': "Customer shall pay all fees within 30 days.",
            'page_start': 1,
            'char_start': 0,
            'char_end': 43,
            'dense': dense_1,
            'sparse': sparse_1
        },
        {
            'child_chunk_id': str(uuid.uuid4()),
            'parent_chunk_id': 'parent-q-2',
            'document_id': doc_id_1,
            'source_file': 'contract_1.pdf',
            'raw_text': "Neither party is liable for force majeure.",
            'page_start': 2,
            'char_start': 100,
            'char_end': 141,
            'dense': dense_2,
            'sparse': sparse_2
        },
        {
            'child_chunk_id': str(uuid.uuid4()),
            'parent_chunk_id': 'parent-q-3',
            'document_id': doc_id_2,
            'source_file': 'contract_2.pdf',
            'raw_text': "Fees are due 30 days after invoice.",
            'page_start': 1,
            'char_start': 0,
            'char_end': 35,
            'dense': dense_3,
            'sparse': sparse_3
        }
    ]
    
    print("Upserting test points...")
    client.upsert_child_chunks(chunks)
    
    # Query with something semantically close to dense_1 and lexically matching sparse_1
    query_dense = [x for x in dense_1]
    query_sparse = {1001: 0.9, 8888: 0.3}
    
    print("\nRunning global hybrid search...")
    hits = client.hybrid_search(query_dense, query_sparse, top_k=5)
    
    print(f"Retrieved {len(hits)} hits.")
    for idx, hit in enumerate(hits):
        print(f"  Hit {idx+1}: id={hit['child_chunk_id']}, score={hit['score']:.4f}")
        print(f"    Dense Score: {hit['dense_score']}, Sparse Score: {hit['sparse_score']}")
        print(f"    Text: {hit['payload']['raw_text']}")
        
    assert len(hits) >= 2, "Expected at least 2 hits!"
    # The first hit should be Chunk 1 or Chunk 3 since they match the dense query
    assert hits[0]['payload']['document_id'] in [doc_id_1, doc_id_2]
    
    # Test document filter
    print(f"\nRunning filtered hybrid search (doc={doc_id_2})...")
    filtered_hits = client.hybrid_search(query_dense, query_sparse, top_k=5, document_id=doc_id_2)
    
    print(f"Retrieved {len(filtered_hits)} filtered hits.")
    for hit in filtered_hits:
        print(f"  Hit: doc={hit['payload']['document_id']}, Text: {hit['payload']['raw_text']}")
        assert hit['payload']['document_id'] == doc_id_2, "Filtered search leaked documents!"
        
    assert len(filtered_hits) == 1, f"Expected exactly 1 hit for {doc_id_2}, got {len(filtered_hits)}"
    assert filtered_hits[0]['payload']['parent_chunk_id'] == 'parent-q-3'

    print("\n[+] Qdrant storage hybrid search and filtering passed successfully!")

if __name__ == "__main__":
    test_qdrant()
