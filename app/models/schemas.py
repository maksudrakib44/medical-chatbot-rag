# Define data structures for API requests/responses

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class MedicalQuery(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="Medical question to ask")
    top_k: Optional[int] = Field(4, description="Number of relevant chunks to retrieve")
    include_sources: Optional[bool] = Field(True, description="Include source documents in response")
    
class DocumentChunk(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any]
    score: Optional[float] = None

class RAGResponse(BaseModel):
    answer: str
    sources: List[DocumentChunk]
    context_used: List[str]
    processing_time: float
    disclaimer: str = " This information is for educational purposes only. Consult a healthcare professional for medical advice."
    
class ConversationHistory(BaseModel):
    session_id: str
    messages: List[Dict[str, str]]
    timestamp: datetime

class HealthResponse(BaseModel):
    status: str
    vector_store_loaded: bool
    documents_loaded: int
    version: str