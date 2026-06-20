from qdrant_client import QdrantClient, models
from typing import List, Dict, Any, Optional
from config.settings import settings

class QdrantClientWrapper:
    """
    Client wrapper for Qdrant. Handles collection initialization, vector upserting,
    and hybrid (dense + sparse) retrieval with Reciprocal Rank Fusion (RRF).
    """
    def __init__(self):
        self.client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
        self.collection_name = settings.qdrant_collection

    def init_collection(self) -> None:
        """
        Creates the Qdrant collection if it does not exist.
        """
        if not self.client.collection_exists(self.collection_name):
            self._create_collection()

    def _create_collection(self) -> None:
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=1024,
                    distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(
                        on_disk=False
                    )
                )
            }
        )

    def clear_collection(self) -> None:
        """
        Clears all points in the collection by recreating it.
        """
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self._create_collection()

    def upsert_child_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Upserts child chunks with both dense and sparse vectors.
        Each chunk dict should contain:
          - 'child_chunk_id'
          - 'parent_chunk_id'
          - 'document_id'
          - 'source_file'
          - 'raw_text'
          - 'page_start'
          - 'char_start'
          - 'char_end'
          - 'dense': List[float] (1024 dimensions)
          - 'sparse': Dict[int, float] (indices mapping to values)
        """
        points = []
        for c in chunks:
            # Format sparse vector
            sparse_indices = list(c['sparse'].keys())
            sparse_values = [float(v) for v in c['sparse'].values()]

            points.append(
                models.PointStruct(
                    id=c['child_chunk_id'],
                    vector={
                        "dense": c['dense'],
                        "sparse": models.SparseVector(
                            indices=sparse_indices,
                            values=sparse_values
                        )
                    },
                    payload={
                        "parent_chunk_id": c['parent_chunk_id'],
                        "document_id": c['document_id'],
                        "source_file": c['source_file'],
                        "raw_text": c['raw_text'],
                        "page_start": c['page_start'],
                        "char_start": c['char_start'],
                        "char_end": c['char_end']
                    }
                )
            )

        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )

    def hybrid_search(
        self,
        dense_query: List[float],
        sparse_query: Dict[int, float],
        top_k: int = 10,
        document_id: Optional[str] = None,
        rrf_constant: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Executes a hybrid search:
          1. Dense search (top-40 candidates)
          2. Sparse search (top-40 candidates)
          3. Reciprocal Rank Fusion (RRF) to combine results
          4. Returns top_k sorted hits
        """
        # Create filter if document_id is supplied
        query_filter = None
        if document_id:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id)
                    )
                ]
            )

        # 1. Dense Search
        dense_results = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_query,
            using="dense",
            query_filter=query_filter,
            limit=40,
            with_payload=True
        ).points

        # 2. Sparse Search
        sparse_indices = list(sparse_query.keys())
        sparse_values = [float(v) for v in sparse_query.values()]
        
        sparse_results = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=sparse_indices,
                values=sparse_values
            ),
            using="sparse",
            query_filter=query_filter,
            limit=40,
            with_payload=True
        ).points

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        payloads: Dict[str, Dict[str, Any]] = {}
        original_scores: Dict[str, Dict[str, float]] = {}

        # Process dense ranks
        for rank, hit in enumerate(dense_results):
            hit_id = str(hit.id)
            payloads[hit_id] = hit.payload
            original_scores.setdefault(hit_id, {})["dense"] = hit.score
            rrf_scores[hit_id] = rrf_scores.get(hit_id, 0.0) + (1.0 / (rrf_constant + rank + 1))

        # Process sparse ranks
        for rank, hit in enumerate(sparse_results):
            hit_id = str(hit.id)
            payloads[hit_id] = hit.payload
            original_scores.setdefault(hit_id, {})["sparse"] = hit.score
            rrf_scores[hit_id] = rrf_scores.get(hit_id, 0.0) + (1.0 / (rrf_constant + rank + 1))

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        # Assemble results
        results = []
        for hit_id in sorted_ids[:top_k]:
            results.append({
                "child_chunk_id": hit_id,
                "score": rrf_scores[hit_id],
                "payload": payloads[hit_id],
                "dense_score": original_scores[hit_id].get("dense", None),
                "sparse_score": original_scores[hit_id].get("sparse", None),
            })

        return results
