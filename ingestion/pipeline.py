import os
import uuid
from typing import Optional, List, Dict, Any

from ingestion.docling_parser import parse_document_from_disk
from ingestion.paragraph_extractor import extract_paragraphs, verify_offsets
from ingestion.chunker import build_parent_chunks, build_child_chunks
from ingestion.embedding import get_embedder
from storage.postgres_client import PostgresClient
from storage.qdrant_client import QdrantClientWrapper

def ingest_document(
    file_path: str,
    document_id: Optional[str] = None,
    supersedes_document_id: Optional[str] = None
) -> str:
    """
    Orchestrates the entire document ingestion pipeline:
      1. Docling parse -> Paragraphs
      2. Parent/Child Chunking
      3. Embedding eligible child chunks
      4. Storing raw data in PostgreSQL
      5. Indexing vectors in Qdrant
    
    Returns the document_id.
    """
    source_file = os.path.basename(file_path)
    document_id = document_id or str(uuid.uuid4())
    
    # 1. Parse and extract paragraphs
    print(f"[{document_id}] Parsing document: {file_path}")
    full_text, raw_paragraphs = parse_document_from_disk(file_path)
    paragraphs = extract_paragraphs(full_text, raw_paragraphs, source_file, document_id)
    
    # Verify offsets
    errors = verify_offsets(full_text, paragraphs)
    if errors:
        raise ValueError(f"Offset verification failed for paragraphs: {errors[0]}")
        
    # 2. Build parent chunks
    parents = build_parent_chunks(paragraphs)
    print(f"[{document_id}] Generated {len(parents)} parent chunks.")
    
    # 3. Build child chunks
    all_children = []
    for parent in parents:
        children = build_child_chunks(parent)
        all_children.extend(children)
    print(f"[{document_id}] Generated {len(all_children)} child chunks.")
    
    # 4. Generate embeddings for eligible child chunks
    eligible_children = [c for c in all_children if c.embed_eligible]
    print(f"[{document_id}] Embedding {len(eligible_children)} eligible child chunks...")
    
    if eligible_children:
        embedder = get_embedder()
        texts_to_embed = [c.raw_text for c in eligible_children]
        embeddings = embedder.embed_texts(texts_to_embed)
        
        # Attach vectors to the chunk structures
        for chunk, emb in zip(eligible_children, embeddings):
            chunk.dense = emb['dense']
            chunk.sparse = emb['sparse']
            
    # 5. DB Ingestion
    print(f"[{document_id}] Writing raw text and metadata to PostgreSQL...")
    pg_client = PostgresClient()
    # Ensure tables are created
    pg_client.init_db()
    
    pg_client.insert_document(document_id, source_file, supersedes_document_id)
    
    # Convert parents to dicts for insert
    parent_records = [
        {
            'parent_chunk_id': p.parent_chunk_id,
            'document_id': p.document_id,
            'source_file': p.source_file,
            'raw_text': p.raw_text,
            'page_start': p.page_start,
            'page_end': p.page_end,
            'char_start': p.char_start,
            'char_end': p.char_end,
            'paragraph_ids': p.paragraph_ids,
            'token_count': p.token_count
        }
        for p in parents
    ]
    pg_client.insert_parent_chunks(parent_records)
    
    # Convert children to dicts for insert
    child_records = [
        {
            'child_chunk_id': c.child_chunk_id,
            'parent_chunk_id': c.parent_chunk_id,
            'document_id': c.document_id,
            'source_file': c.source_file,
            'raw_text': c.raw_text,
            'page_start': c.page_start,
            'char_start': c.char_start,
            'char_end': c.char_end,
            'paragraph_id': c.paragraph_id,
            'token_count': c.token_count,
            'embed_eligible': c.embed_eligible
        }
        for c in all_children
    ]
    pg_client.insert_child_chunks(child_records)
    
    # 6. Index in Qdrant
    if eligible_children:
        print(f"[{document_id}] Indexing vectors in Qdrant...")
        qdrant_client = QdrantClientWrapper()
        # Ensure collection is created
        qdrant_client.init_collection()
        
        qdrant_records = [
            {
                'child_chunk_id': c.child_chunk_id,
                'parent_chunk_id': c.parent_chunk_id,
                'document_id': c.document_id,
                'source_file': c.source_file,
                'raw_text': c.raw_text,
                'page_start': c.page_start,
                'char_start': c.char_start,
                'char_end': c.char_end,
                'dense': c.dense,
                'sparse': c.sparse
            }
            for c in eligible_children
        ]
        qdrant_client.upsert_child_chunks(qdrant_records)
        
    print(f"[{document_id}] Ingestion complete!")
    return document_id
