import os
import time
from typing import Dict, Any, List

# Set offline mode environment variables before importing FlagEmbedding to prevent Hugging Face from attempting downloads
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Default cached local path on your Windows system
DEFAULT_LOCAL_PATH = r"C:\Users\Abishek\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181"
MODEL_PATH = os.getenv("BGE_M3_LOCAL_PATH", DEFAULT_LOCAL_PATH)

_embedder_instance = None

class Bgem3Embedder:
    """
    Wrapper around BGEM3FlagModel to provide dense, sparse, and ColBERT embeddings offline.
    """
    def __init__(self, model_path: str = MODEL_PATH):
        from FlagEmbedding import BGEM3FlagModel
        print(f"Initializing Bgem3Embedder with model from: {model_path}")
        start_time = time.time()
        # use_fp16=True is faster and fits on CPU/GPU efficiently
        self.model = BGEM3FlagModel(model_path, use_fp16=True)
        print(f"Bgem3Embedder initialized in {time.time() - start_time:.2f}s")

    def embed_query(self, query: str) -> Dict[str, Any]:
        """
        Embeds a single query string.
        """
        res = self.embed_texts([query])
        return res[0]

    def embed_texts(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Embeds a list of text strings and returns a list of dictionaries containing:
          - 'dense': List[float] (1024 dimensions)
          - 'sparse': Dict[int, float] (mapping token ID integers to float weights)
          - 'colbert': List[List[float]] (token-level embeddings)
        """
        if not texts:
            return []

        out = self.model.encode(
            texts,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=True
        )

        results = []
        for idx in range(len(texts)):
            # Extract dense
            dense_arr = out['dense_vecs'][idx]
            dense_list = dense_arr.tolist()

            # Extract and convert sparse keys to integers
            sparse_dict = out['lexical_weights'][idx]
            sparse_converted = {int(k): float(v) for k, v in sparse_dict.items()}

            # Extract ColBERT vectors
            colbert_arr = out['colbert_vecs'][idx]
            colbert_list = colbert_arr.tolist()

            results.append({
                'dense': dense_list,
                'sparse': sparse_converted,
                'colbert': colbert_list
            })

        return results

def get_embedder() -> Bgem3Embedder:
    """
    Singleton getter for the Bgem3Embedder to avoid re-loading weights.
    """
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = Bgem3Embedder()
    return _embedder_instance
