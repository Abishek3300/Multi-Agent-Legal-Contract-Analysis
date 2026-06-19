import psycopg2
from psycopg2.extras import execute_values
from typing import List, Dict, Any, Optional
from config.settings import settings

class PostgresClient:
    """
    Client wrapper for PostgreSQL. Handles schema creation, metadata storage,
    and raw text lookup by ID (which agents use for grounding and context).
    """
    def __init__(self):
        self.dsn = settings.postgres_dsn

    def get_connection(self):
        return psycopg2.connect(self.dsn)

    def init_db(self) -> None:
        """
        Creates the tables for documents, parent_chunks, and child_chunks.
        """
        schema_queries = [
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id VARCHAR(255) PRIMARY KEY,
                source_file VARCHAR(512) NOT NULL,
                supersedes_document_id VARCHAR(255) REFERENCES documents(document_id) ON DELETE SET NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS parent_chunks (
                parent_chunk_id VARCHAR(255) PRIMARY KEY,
                document_id VARCHAR(255) REFERENCES documents(document_id) ON DELETE CASCADE,
                source_file VARCHAR(512) NOT NULL,
                raw_text TEXT NOT NULL,
                page_start INT NOT NULL,
                page_end INT NOT NULL,
                char_start INT NOT NULL,
                char_end INT NOT NULL,
                paragraph_ids INT[] NOT NULL,
                token_count INT NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS child_chunks (
                child_chunk_id VARCHAR(255) PRIMARY KEY,
                parent_chunk_id VARCHAR(255) REFERENCES parent_chunks(parent_chunk_id) ON DELETE CASCADE,
                document_id VARCHAR(255) REFERENCES documents(document_id) ON DELETE CASCADE,
                source_file VARCHAR(512) NOT NULL,
                raw_text TEXT NOT NULL,
                page_start INT NOT NULL,
                char_start INT NOT NULL,
                char_end INT NOT NULL,
                paragraph_id INT NOT NULL,
                token_count INT NOT NULL,
                embed_eligible BOOLEAN DEFAULT TRUE
            );
            """
        ]

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                for q in schema_queries:
                    cur.execute(q)
            conn.commit()

    def clear_db(self) -> None:
        """
        Clears all tables (useful for tests).
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE child_chunks, parent_chunks, documents CASCADE;")
            conn.commit()

    def insert_document(self, document_id: str, source_file: str, supersedes_document_id: Optional[str] = None) -> None:
        """
        Inserts a contract document metadata.
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (document_id, source_file, supersedes_document_id)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (document_id) DO UPDATE 
                    SET source_file = EXCLUDED.source_file,
                        supersedes_document_id = EXCLUDED.supersedes_document_id;
                    """,
                    (document_id, source_file, supersedes_document_id)
                )
            conn.commit()

    def insert_parent_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Bulk inserts parent chunks.
        """
        query = """
            INSERT INTO parent_chunks (
                parent_chunk_id, document_id, source_file, raw_text, 
                page_start, page_end, char_start, char_end, paragraph_ids, token_count
            ) VALUES %s
            ON CONFLICT (parent_chunk_id) DO NOTHING;
        """
        values = [
            (
                c['parent_chunk_id'], c['document_id'], c['source_file'], c['raw_text'],
                c['page_start'], c['page_end'], c['char_start'], c['char_end'],
                c['paragraph_ids'], c['token_count']
            )
            for c in chunks
        ]
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(cur, query, values)
            conn.commit()

    def insert_child_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Bulk inserts child chunks.
        """
        query = """
            INSERT INTO child_chunks (
                child_chunk_id, parent_chunk_id, document_id, source_file, raw_text,
                page_start, char_start, char_end, paragraph_id, token_count, embed_eligible
            ) VALUES %s
            ON CONFLICT (child_chunk_id) DO NOTHING;
        """
        values = [
            (
                c['child_chunk_id'], c['parent_chunk_id'], c['document_id'], c['source_file'], c['raw_text'],
                c['page_start'], c['char_start'], c['char_end'], c['paragraph_id'],
                c['token_count'], c.get('embed_eligible', True)
            )
            for c in chunks
        ]
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(cur, query, values)
            conn.commit()

    def get_parent_chunk(self, parent_chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single parent chunk by ID. Used to fetch full context for grounding checks.
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT parent_chunk_id, document_id, source_file, raw_text, 
                           page_start, page_end, char_start, char_end, paragraph_ids, token_count
                    FROM parent_chunks
                    WHERE parent_chunk_id = %s;
                    """,
                    (parent_chunk_id,)
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    'parent_chunk_id': row[0],
                    'document_id': row[1],
                    'source_file': row[2],
                    'raw_text': row[3],
                    'page_start': row[4],
                    'page_end': row[5],
                    'char_start': row[6],
                    'char_end': row[7],
                    'paragraph_ids': row[8],
                    'token_count': row[9]
                }

    def get_parent_chunks_by_document(self, document_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves all parent chunks for a document. Used by Timeline/Aggregation agents.
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT parent_chunk_id, document_id, source_file, raw_text, 
                           page_start, page_end, char_start, char_end, paragraph_ids, token_count
                    FROM parent_chunks
                    WHERE document_id = %s
                    ORDER BY char_start;
                    """,
                    (document_id,)
                )
                rows = cur.fetchall()
                return [
                    {
                        'parent_chunk_id': r[0],
                        'document_id': r[1],
                        'source_file': r[2],
                        'raw_text': r[3],
                        'page_start': r[4],
                        'page_end': r[5],
                        'char_start': r[6],
                        'char_end': r[7],
                        'paragraph_ids': r[8],
                        'token_count': r[9]
                    }
                    for r in rows
                ]

    def get_document_metadata(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Gets document metadata including any amendment/supersession link.
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT document_id, source_file, supersedes_document_id FROM documents WHERE document_id = %s;",
                    (document_id,)
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    'document_id': row[0],
                    'source_file': row[1],
                    'supersedes_document_id': row[2]
                }
