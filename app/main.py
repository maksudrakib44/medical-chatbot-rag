from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import shutil
from pathlib import Path
import logging
from app.config import Config
from app.api.routes import router
from app.services.rag_pipeline import RAGPipeline
from app.models.schemas import MedicalQuery, RAGResponse, HealthResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOGS_DIR / "app.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Global RAG pipeline instance
rag_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global rag_pipeline
    
    # Startup
    logger.info("=" * 50)
    logger.info("Starting Medical Chatbot RAG API")
    logger.info("=" * 50)
    
    try:
        rag_pipeline = RAGPipeline()
        rag_pipeline.initialize_vector_store()
        rag_pipeline.initialize_llm()
        
        # Check if we have existing documents
        stats = rag_pipeline.vector_store.get_collection_stats()
        if stats['count'] > 0:
            logger.info(f" Loaded existing vector store with {stats['count']} documents")
            rag_pipeline.initialized = True
        else:
            logger.info(" Vector store is empty. Please upload medical PDFs via /upload-pdf endpoint")
        
        logger.info(" API startup complete")
    except Exception as e:
        logger.error(f" Startup error: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Medical Chatbot API...")

# Create FastAPI app
app = FastAPI(
    title=Config.API_TITLE,
    version=Config.API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    description="Medical Chatbot using RAG with all-MiniLM embeddings and Groq LLM"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api/v1")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Medical Chatbot RAG API",
        "version": Config.API_VERSION,
        "docs": "/docs",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "upload": "/upload-pdf",
            "query": "/query",
            "stats": "/stats"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global rag_pipeline
    
    if rag_pipeline and rag_pipeline.vector_store:
        stats = rag_pipeline.vector_store.get_collection_stats()
        return HealthResponse(
            status="healthy",
            vector_store_loaded=stats['count'] > 0,
            documents_loaded=stats['count'],
            version=Config.API_VERSION
        )
    else:
        return HealthResponse(
            status="initializing",
            vector_store_loaded=False,
            documents_loaded=0,
            version=Config.API_VERSION
        )

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and process medical PDF"""
    global rag_pipeline
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    # Save uploaded file
    pdf_path = Config.DATA_DIR / file.filename
    with open(pdf_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # Process and load into vector store
        rag_pipeline.load_documents_to_store(str(pdf_path))
        
        return JSONResponse(
            content={
                "message": "PDF processed successfully",
                "filename": file.filename,
                "status": "loaded",
                "chunks_created": rag_pipeline.vector_store.get_collection_stats()['count']
            }
        )
    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        # Clean up the uploaded file if processing fails
        if pdf_path.exists():
            pdf_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=RAGResponse)
async def query_medical(query: MedicalQuery):
    """Query the medical chatbot"""
    global rag_pipeline
    
    if not rag_pipeline or not rag_pipeline.initialized:
        raise HTTPException(
            status_code=400, 
            detail="RAG pipeline not initialized. Please upload a medical PDF first using /upload-pdf endpoint."
        )
    
    try:
        response = rag_pipeline.get_response(
            query.question, 
            top_k=query.top_k
        )
        return response
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_stats():
    """Get pipeline statistics"""
    global rag_pipeline
    
    if rag_pipeline:
        return rag_pipeline.get_stats()
    else:
        return {"initialized": False, "message": "RAG pipeline not initialized"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=True,
        log_level="info"
    )