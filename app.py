import os
import sys
import time
import shutil
import logging
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Add workspace root to system path to ensure proper module imports
WORKSPACE_DIR = Path(__file__).parent.resolve()
sys.path.append(str(WORKSPACE_DIR))

from ingestion.pipeline import ingest_document
from query.pipeline import QueryPipeline
from storage.postgres_client import PostgresClient
from storage.qdrant_client import QdrantClientWrapper

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RAG2.0-Backend")

app = FastAPI(title="RAG 2.0 Contract Analysis UI Backend")

# Define uploads directory relative to workspace
UPLOAD_DIR = WORKSPACE_DIR / "uploaded_docs"
UPLOAD_DIR.mkdir(exist_ok=True)

# Mount static folder
static_dir = WORKSPACE_DIR / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

class QueryRequest(BaseModel):
    query: str

@app.get("/")
def read_root():
    """Serves the main dashboard application."""
    index_file = static_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found in static folder.")
    return FileResponse(str(index_file))

@app.get("/documents")
def get_documents():
    """Retrieves all ingested documents metadata from Postgres database."""
    try:
        pg = PostgresClient()
        # Initialize tables just in case they don't exist yet
        pg.init_db()
        
        with pg.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT document_id, source_file, created_at FROM documents ORDER BY created_at DESC;"
                )
                rows = cur.fetchall()
                docs = [
                    {
                        "document_id": row[0],
                        "source_file": row[1],
                        "created_at": row[2].isoformat() if row[2] else None
                    }
                    for row in rows
                ]
                return {"documents": docs}
    except Exception as e:
        logger.error(f"Error fetching documents: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
def upload_document(file: UploadFile = File(...)):
    """
    Accepts PDF upload, saves it, performs duplicate check,
    and runs the ingestion pipeline.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    filename = file.filename
    dest_path = UPLOAD_DIR / filename
    
    try:
        # Save file to local uploaded_docs directory
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Duplicate Ingestion Check: query database by filename
        pg = PostgresClient()
        pg.init_db()
        
        with pg.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT document_id FROM documents WHERE source_file = %s;", (filename,))
                row = cur.fetchone()
                if row:
                    logger.info(f"Document '{filename}' already ingested with ID: {row[0]}. Skipping pipeline.")
                    return {
                        "status": "success",
                        "message": "Already ingested",
                        "document_id": row[0],
                        "source_file": filename
                    }
        
        # Run ingestion pipeline
        logger.info(f"Ingesting new document: {dest_path}")
        document_id = ingest_document(str(dest_path))
        
        return {
            "status": "success",
            "message": "Ingested successfully",
            "document_id": document_id,
            "source_file": filename
        }
    except Exception as e:
        logger.error(f"Error in upload/ingestion: {e}", exc_info=True)
        # Remove partial file if upload failed
        if dest_path.exists():
            try:
                dest_path.unlink()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def execute_query(req: QueryRequest):
    """
    Executes a multi-agent RAG query asynchronously using QueryPipeline,
    and returns synthesized results alongside processing time.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    start_time = time.time()
    try:
        logger.info(f"Executing query: {repr(req.query)}")
        pipeline = QueryPipeline()
        answer = await pipeline.execute_query(req.query)
        processing_time = time.time() - start_time
        logger.info(f"Query executed in {processing_time:.2f}s")
        return {"answer": answer, "processing_time": processing_time}
    except Exception as e:
        logger.error(f"Error executing query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset")
def reset_database():
    """Wipes PostgreSQL tables and recreate Qdrant collection."""
    try:
        logger.info("Wiping PostgreSQL tables...")
        pg = PostgresClient()
        pg.clear_db()
        
        logger.info("Recreating Qdrant collection...")
        qdrant = QdrantClientWrapper()
        qdrant.clear_collection()
        
        return {"status": "success", "message": "Postgres and Qdrant databases reset successfully."}
    except Exception as e:
        logger.error(f"Error resetting database: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Enable UTF-8 mode on Windows for proper console rendering
    os.environ["PYTHONUTF8"] = "1"
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
