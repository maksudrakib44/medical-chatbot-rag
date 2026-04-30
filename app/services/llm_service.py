from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import List, Dict, Any
from app.config import Config
import logging

logger = logging.getLogger(__name__)

class GroqLLMService:
    def __init__(self):
        if not Config.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not found in environment variables. Please add it to .env file")
        
        logger.info(f"Initializing Groq LLM with model: {Config.GROQ_MODEL}")
        
        self.llm = ChatGroq(
            temperature=Config.TEMPERATURE,
            groq_api_key=Config.GROQ_API_KEY,
            model_name=Config.GROQ_MODEL,
            max_tokens=Config.MAX_TOKENS
        )
        
        # Medical-specific prompt template with metadata
        self.prompt_template = """You are a medical assistant AI. Answer based ONLY on the provided context.

CONTEXT METADATA:
- Source: Medical PDF document
- Chunks: {num_chunks} relevant sections
- Confidence: Based on semantic similarity

CONTEXT:
{context}

USER QUESTION: {question}

INSTRUCTIONS:
1. Answer using ONLY the context above
2. If context lacks information, say: "I cannot find this information in the provided medical documents"
3. Include relevant medical terminology with brief explanations
4. Be concise but informative (max 150 words)
5. End with: "⚠️ Consult a healthcare professional for medical advice"

ANSWER:"""
        
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question", "num_chunks"]
        )
        
        # Create chain
        self.chain = self.prompt | self.llm | StrOutputParser()
        
        logger.info("Groq LLM service initialized successfully")
    
    def generate_response(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Generate response using retrieved context chunks"""
        logger.info(f"Generating response for question: {question[:50]}...")
        
        # Prepare context with metadata and similarity scores
        context_text = "\n\n---\n".join([
            f"[Source {i+1} - Similarity: {chunk['score']:.2f}]\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        # Generate response using the chain
        try:
            response = self.chain.invoke({
                "context": context_text,
                "question": question,
                "num_chunks": len(context_chunks)
            })
            logger.info("Response generated successfully")
            return response
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise