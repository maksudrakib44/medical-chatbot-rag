from app.services.document_processor import DocumentProcessor
from app.services.embeddings_service import EmbeddingsService
from app.services.vector_store import VectorStoreService
from app.services.llm_service import GroqLLMService
from app.models.schemas import RAGResponse, DocumentChunk
from typing import List, Dict, Any
import time
import logging

logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self):
        logger.info("Initializing RAG Pipeline")
        self.document_processor = DocumentProcessor()
        self.embeddings_service = EmbeddingsService()
        self.vector_store = None
        self.llm_service = None
        self.initialized = False
        
    def initialize_vector_store(self):
        """Initialize vector store with embeddings service"""
        logger.info("Initializing vector store")
        self.vector_store = VectorStoreService(self.embeddings_service)
        
    def initialize_llm(self):
        """Initialize Groq LLM"""
        logger.info("Initializing LLM service")
        self.llm_service = GroqLLMService()
        
    def load_documents_to_store(self, pdf_path: str):
        """Complete pipeline: process PDF and store in vector DB"""
        if not self.vector_store:
            self.initialize_vector_store()
        
        logger.info(f"Loading documents from: {pdf_path}")
        
        # Process PDF
        chunks = self.document_processor.process_pdf(pdf_path)
        
        # Store in vector database
        self.vector_store.add_documents(chunks)
        
        self.initialized = True
        logger.info(f"Successfully loaded {len(chunks)} chunks from {pdf_path}")
        
    def get_relevant_context(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Retrieve relevant context from vector store"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call initialize_vector_store() first")
        
        results = self.vector_store.similarity_search(query, k=top_k)
        return results
    
    def get_response(self, query: str, top_k: int = 4) -> RAGResponse:
        """Complete RAG pipeline"""
        start_time = time.time()
        logger.info(f"Processing query: {query[:100]}...")
        
        # 1. Retrieve relevant context
        relevant_chunks = self.get_relevant_context(query, top_k)
        
        if not relevant_chunks:
            logger.warning("No relevant chunks found")
            return RAGResponse(
                answer="I cannot find relevant information in the medical documents to answer your question.",
                sources=[],
                context_used=[],
                processing_time=time.time() - start_time
            )
        
        # 2. Generate response using LLM
        answer = self.llm_service.generate_response(query, relevant_chunks)
        
        # 3. Prepare sources
        sources = [
            DocumentChunk(
                id=f"chunk_{i}",
                text=chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text'],
                metadata=chunk['metadata'],
                score=chunk['score']
            )
            for i, chunk in enumerate(relevant_chunks)
        ]
        
        # 4. Prepare context text
        context_text = [chunk['text'][:200] + "..." for chunk in relevant_chunks]
        
        processing_time = time.time() - start_time
        
        logger.info(f"Query processed in {processing_time:.2f} seconds")
        
        return RAGResponse(
            answer=answer,
            sources=sources,
            context_used=context_text,
            processing_time=processing_time
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        if not self.vector_store:
            return {"initialized": False}
        
        stats = self.vector_store.get_collection_stats()
        return {
            "initialized": self.initialized,
            "vector_store_stats": stats,
            "embedding_model": "all-MiniLM-L6-v2",
            "llm_model": Config.GROQ_MODEL,
            "chunk_size": Config.CHUNK_SIZE,
            "chunk_overlap": Config.CHUNK_OVERLAP
        }