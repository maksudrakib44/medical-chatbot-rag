from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
from app.config import Config
import logging

logger = logging.getLogger(__name__)

class EmbeddingsService:
    def __init__(self):
        logger.info(f"Loading embedding model: {Config.EMBEDDING_MODEL}")
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.dimension = Config.EMBEDDING_DIM
        logger.info(f"Successfully loaded embedding model. Dimension: {self.dimension}")
    
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        
        # Encode and ensure proper format
        embeddings = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        
        # Ensure float32 type
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:
        embedding = self.encode(query)
        # Return 1D array
        if len(embedding.shape) > 1:
            return embedding[0]
        return embedding
    
    def get_embedding_dimension(self) -> int:
        return self.dimension