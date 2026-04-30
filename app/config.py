# Centralized configuration for the entire application

import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv()

class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    CHROMA_DIR = BASE_DIR / "chroma_db"
    LOGS_DIR = BASE_DIR / "logs"
    
    # Document Processing
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    CHUNK_SEPARATORS = ["\n\n", "\n", " ", ""]
    
    # Embeddings
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384
    
    # Vector Store
    VECTOR_STORE_TYPE = "chromadb"
    COLLECTION_NAME = "medical_knowledge"
    
    # Retrieval
    TOP_K_RESULTS = 4
    SIMILARITY_THRESHOLD = 0.7
    
    # LLM (Groq) - Updated to active models
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    # Active Groq models as of 2026:
    # - llama-3.3-70b-versatile (recommended)
    # - llama-3.1-8b-instant (faster)
    # - gemma2-9b-it (good alternative)
    GROQ_MODEL = "llama-3.3-70b-versatile"  # Changed from deprecated mixtral
    TEMPERATURE = 0.3
    MAX_TOKENS = 1000
    
    # API Settings
    API_TITLE = "Medical Chatbot RAG API"
    API_VERSION = "1.0.0"
    HOST = "0.0.0.0"
    PORT = 8000
    
    # Create directories
    @classmethod
    def ensure_directories(cls):
        cls.DATA_DIR.mkdir(exist_ok=True)
        cls.CHROMA_DIR.mkdir(exist_ok=True)
        cls.LOGS_DIR.mkdir(exist_ok=True)

# Create directories when config is loaded
Config.ensure_directories()