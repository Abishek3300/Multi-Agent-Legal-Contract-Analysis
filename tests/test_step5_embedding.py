import sys
import os
import math

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.embedding import get_embedder

def cosine_similarity(v1, v2):
    dot_product = sum(x * y for x, y in zip(v1, v2))
    mag1 = math.sqrt(sum(x * x for x in v1))
    mag2 = math.sqrt(sum(y * y for y in v2))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot_product / (mag1 * mag2)

def test_embeddings():
    print("Loading embedder...")
    embedder = get_embedder()
    
    doc1 = "Customer shall pay all fees within thirty (30) days after delivery of invoice."
    doc2 = "The client is obligated to pay all service fees within 30 days from the invoice date."
    doc3 = "Neither party shall be liable for delays caused by fires, floods, earthquakes, or acts of God."
    
    print("\nEncoding documents...")
    results = embedder.embed_texts([doc1, doc2, doc3])
    
    assert len(results) == 3, f"Expected 3 results, got {len(results)}"
    
    for idx, res in enumerate(results):
        dense = res['dense']
        sparse = res['sparse']
        colbert = res['colbert']
        
        print(f"\nDocument {idx+1} representation check:")
        print(f"  Dense shape: {len(dense)}")
        print(f"  Sparse token weights count: {len(sparse)}")
        print(f"  ColBERT tokens count: {len(colbert)}")
        
        assert len(dense) == 1024, f"Expected 1024 dense dimensions, got {len(dense)}"
        assert isinstance(sparse, dict), "Sparse vector should be a dict"
        assert len(sparse) > 0, "Sparse vector should not be empty"
        assert all(isinstance(k, int) for k in sparse.keys()), "Sparse keys must be integers"
        assert all(isinstance(v, float) for v in sparse.values()), "Sparse values must be floats"
        
    # Similarity check
    sim_similar = cosine_similarity(results[0]['dense'], results[1]['dense'])
    sim_dissimilar = cosine_similarity(results[0]['dense'], results[2]['dense'])
    
    print(f"\nSimilarity analysis:")
    print(f"  Cosine Similarity (doc1 <-> doc2, both payment terms): {sim_similar:.4f}")
    print(f"  Cosine Similarity (doc1 <-> doc3, payment vs force majeure): {sim_dissimilar:.4f}")
    
    assert sim_similar > sim_dissimilar, f"Semantic similarity check failed! Similar ({sim_similar}) should be greater than dissimilar ({sim_dissimilar})"
    
    # Print sample sparse representation
    print("\nSample sparse vector weights (first doc, top 5 tokens):")
    sorted_sparse = sorted(results[0]['sparse'].items(), key=lambda x: x[1], reverse=True)
    for token_id, weight in sorted_sparse[:5]:
        print(f"  Token ID: {token_id} -> Weight: {weight:.4f}")
        
    print("\n[+] Embedding verification passed successfully!")

if __name__ == "__main__":
    test_embeddings()
