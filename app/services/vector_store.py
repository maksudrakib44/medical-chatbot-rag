import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
import uuid
from app.config import Config
import logging
import numpy as np

logger = logging.getLogger(__name__)

class VectorStoreService:
    def __init__(self, embeddings_service):
        self.embeddings_service = embeddings_service
        logger.info(f"Initializing ChromaDB at: {Config.CHROMA_DIR}")
        
        # Ensure directory exists
        Config.CHROMA_DIR.mkdir(exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=str(Config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Delete existing collection to start fresh
        try:
            self.client.delete_collection(Config.COLLECTION_NAME)
            logger.info("Deleted existing collection")
        except:
            pass
        
        # Create new collection
        self.collection = self.client.create_collection(
            name=Config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"Created new ChromaDB collection: {Config.COLLECTION_NAME}")
    
    def add_documents(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            logger.warning("No chunks to add")
            return
        
        logger.info(f"Adding {len(chunks)} chunks to vector store")
        
        # Process in small batches
        batch_size = 20
        
        for batch_start in range(0, len(chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]
            
            ids = []
            documents = []
            metadatas = []
            embeddings = []
            
            for idx, chunk in enumerate(batch_chunks):
                try:
                    chunk_id = str(uuid.uuid4())
                    ids.append(chunk_id)
                    documents.append(chunk.page_content)
                    
                    # Simple metadata only
                    simple_metadata = {
                        "source": str(chunk.metadata.get("source", "unknown")),
                        "page": int(chunk.metadata.get("page", 0)),
                        "chunk_id": int(chunk.metadata.get("chunk_id", idx))
                    }
                    metadatas.append(simple_metadata)
                    
                    # Get embedding as simple list of floats
                    embedding_array = self.embeddings_service.encode(chunk.page_content)
                    
                    # Convert to flat list of floats
                    if isinstance(embedding_array, np.ndarray):
                        embedding_list = embedding_array.flatten().tolist()
                    elif isinstance(embedding_array, list):
                        embedding_list = embedding_array
                    else:
                        embedding_list = list(embedding_array)
                    
                    # Ensure all values are floats
                    embedding_list = [float(x) for x in embedding_list]
                    embeddings.append(embedding_list)
                    
                except Exception as e:
                    logger.error(f"Error processing chunk: {e}")
                    continue
            
            if ids:
                self.collection.add(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                    embeddings=embeddings
                )
                logger.info(f"Added batch {batch_start//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")
        
        logger.info(f"Successfully added {len(chunks)} chunks")
    
    def similarity_search(self, query: str, k: int = Config.TOP_K_RESULTS) -> List[Dict[str, Any]]:
        logger.info(f"Searching for: '{query[:50]}...' with k={k}")
        
        try:
            # Encode query
            query_embedding = self.embeddings_service.encode_query(query)
            
            # Convert to proper format
            if isinstance(query_embedding, np.ndarray):
                query_embedding = query_embedding.flatten().tolist()
            elif isinstance(query_embedding, list):
                query_embedding = [float(x) for x in query_embedding]
            else:
                query_embedding = [float(query_embedding)]
            
            # Ensure it's a list of floats
            query_embedding = [float(x) for x in query_embedding]
            
            # Search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            if results['documents'] and len(results['documents'][0]) > 0:
                for i in range(len(results['documents'][0])):
                    formatted_results.append({
                        'text': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'score': float(1 - results['distances'][0][i])
                    })
            
            logger.info(f"Retrieved {len(formatted_results)} relevant chunks")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            return {
                'name': self.collection.name,
                'count': self.collection.count(),
                'metadata': self.collection.metadata
            }
        except:
            return {'name': Config.COLLECTION_NAME, 'count': 0, 'metadata': {}}