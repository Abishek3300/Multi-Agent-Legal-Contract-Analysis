import sys
from ingestion.pipeline import ingest_document
from query.pipeline import QueryPipeline

# 1. List the paths to your 3 real documents (PDFs, DOCX, or MD)
documents = [
    r"C:/MyEDrive/Abi/projects/Rag/uploaded_docs/contract_001.pdf"
# r"C:/MyEDrive/Abi/projects/Rag/uploaded_docs/contract_002.pdf",


]


print("--- Step 1: Ingesting 3 Real Documents ---")
for idx, doc_path in enumerate(documents):
    try:
        doc_id = f"real-doc-{idx+1}"
        ingest_document(doc_path, document_id=doc_id)
        print(f"Ingested: {doc_path} -> ID: {doc_id}")
    except Exception as e:
        print(f"Error ingesting {doc_path}: {e}")

print("/n--- Step 2: Querying the System ---")
try:
    pipeline = QueryPipeline()
    query = "Which contracts grant audit rights, and what remedies are available if an audit reveals underpayment?"
    answer = pipeline.execute_query(query)
    
    print("/n--- Synthesized Answer ---")
    print(answer)
except Exception as e:
    print(f"Query Error: {e}")
