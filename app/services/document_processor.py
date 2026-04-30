#  Load and split medical PDFs into chunks

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any
from app.config import Config
import logging

logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=Config.CHUNK_SEPARATORS,
            length_function=len,
        )
        logger.info(f"DocumentProcessor initialized with chunk_size={Config.CHUNK_SIZE}, overlap={Config.CHUNK_OVERLAP}")
    
    def load_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        try:
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from {pdf_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading PDF {pdf_path}: {e}")
            raise
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks = self.text_splitter.split_documents(documents)
        
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_size"] = len(chunk.page_content)
            
        logger.info(f"Created {len(chunks)} chunks from documents")
        return chunks
    
    def process_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        logger.info(f"Processing PDF: {pdf_path}")
        documents = self.load_pdf(pdf_path)
        chunks = self.chunk_documents(documents)
        return chunks