from fastapi import APIRouter

router = APIRouter()

@router.get("/ping")
async def ping():
    """Health check endpoint for API routes"""
    return {"pong": True, "status": "alive"}

@router.get("/info")
async def api_info():
    """Get API information"""
    return {
        "name": "Medical Chatbot RAG API",
        "version": "1.0.0",
        "description": "Medical chatbot using RAG with all-MiniLM and Groq"
    }