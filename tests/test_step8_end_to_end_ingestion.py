import sys
import os

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.pipeline import ingest_document
from storage.postgres_client import PostgresClient
from storage.qdrant_client import QdrantClientWrapper
from ingestion.embedding import get_embedder

def test_end_to_end_ingestion():
    file_path = os.path.join(os.path.dirname(__file__), "sample_contract.md")
    doc_id = "sample-contract-e2e"
    
    print("Clearing DBs for fresh ingestion test...")
    pg_client = PostgresClient()
    pg_client.init_db()
    pg_client.clear_db()
    
    qdrant_client = QdrantClientWrapper()
    qdrant_client.init_collection()
    
    print(f"\nRunning ingestion for {file_path} with ID: {doc_id}...")
    ingest_document(file_path, document_id=doc_id)
    
    # 1. Verify PostgreSQL
    print("\nVerifying PostgreSQL records...")
    meta = pg_client.get_document_metadata(doc_id)
    assert meta is not None
    assert meta['source_file'] == "sample_contract.md"
    
    parents = pg_client.get_parent_chunks_by_document(doc_id)
    print(f"  Found {len(parents)} parent chunks in Postgres.")
    assert len(parents) > 0, "No parent chunks stored in Postgres!"
    
    # Check offsets of first parent
    first_parent = parents[0]
    print(f"  First parent text: {repr(first_parent['raw_text'][:100])}...")
    
    # 2. Verify Qdrant search
    print("\nVerifying Qdrant search index...")
    embedder = get_embedder()
    query_text = "What is the limitation of liability?"
    emb = embedder.embed_query(query_text)
    
    # Run filtered search in Qdrant
    hits = qdrant_client.hybrid_search(
        dense_query=emb['dense'],
        sparse_query=emb['sparse'],
        top_k=3,
        document_id=doc_id
    )
    
    print(f"  Found {len(hits)} hits in Qdrant search.")
    assert len(hits) > 0, "No vector hits returned from Qdrant search!"
    
    # Inspect top hit
    top_hit = hits[0]
    print(f"  Top hit score: {top_hit['score']:.4f}")
    print(f"  Top hit text: {repr(top_hit['payload']['raw_text'])}")
    
    # Verify it refers to the liability clause or Acme Corp
    assert "liability" in top_hit['payload']['raw_text'].lower() or "limit" in top_hit['payload']['raw_text'].lower(), "Top search result did not match context!"
    
    print("\n[+] End-to-end Ingestion verification passed successfully!")

if __name__ == "__main__":
    test_end_to_end_ingestion()
