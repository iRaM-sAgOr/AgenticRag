"""
FastAPI Server
REST API for the Agentic RAG system
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import uvicorn

from src.agent import AgenticRAG


# Request/Response Models
class QueryRequest(BaseModel):
    query: str = Field(..., description="User question")
    use_reflection: bool = Field(True, description="Enable self-reflection")
    max_revisions: int = Field(1, description="Maximum number of revisions", ge=0, le=3)


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list
    retrieved_count: int
    was_revised: bool
    metadata: Optional[Dict[str, Any]] = None


# Initialize FastAPI app
app = FastAPI(
    title="Agentic RAG API",
    description="Domain Knowledge QA System with Retrieval-Augmented Generation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instance
agent: Optional[AgenticRAG] = None


@app.on_event("startup")
async def startup_event():
    """Initialize the agent on startup."""
    global agent
    try:
        print("🚀 Initializing Agentic RAG system...")
        agent = AgenticRAG()
        print("✅ System ready!")
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        print("Please run 'python main.py index' first to index documents.")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Agentic RAG API",
        "status": "running",
        "endpoints": {
            "POST /chat": "Simple chat endpoint",
            "POST /query": "Full query with metadata",
            "GET /health": "Health check",
            "GET /stats": "System statistics"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if agent is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return {
        "status": "healthy",
        "vector_store_loaded": agent.vector_store.index is not None
    }


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    if agent is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return {
        "total_documents": agent.vector_store.index.ntotal if agent.vector_store.index else 0,
        "embedding_dimension": agent.vector_store.dimension,
        "total_chunks": len(agent.vector_store.chunks)
    }


@app.post("/chat")
async def chat(request: QueryRequest) -> Dict[str, str]:
    """
    Simple chat endpoint.
    
    Returns only the answer string.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = agent.query(
            question=request.query,
            use_reflection=request.use_reflection,
            max_revisions=request.max_revisions
        )
        
        return {
            "answer": result["answer"],
            "sources": ", ".join(result["sources"]) if result["sources"] else "None"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Full query endpoint with detailed response.
    
    Returns complete result with metadata.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = agent.query(
            question=request.query,
            use_reflection=request.use_reflection,
            max_revisions=request.max_revisions
        )
        
        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            retrieved_count=result["retrieved_count"],
            was_revised=result["was_revised"],
            metadata={
                "initial_answer": result["initial_answer"],
                "revision_count": result["revision_count"],
                "critique": result["critique"]["critique"] if result["critique"] else None
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the FastAPI server."""
    print(f"🌐 Starting API server at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
