"""
Retriever Module
Wrapper for retrieval operations
"""

from typing import List, Dict, Any
from src.vector_store import FAISSVectorStore
from src.config import TOP_K_RETRIEVAL, SIMILARITY_THRESHOLD


class Retriever:
    """Document retriever with filtering and formatting."""
    
    def __init__(self, vector_store: FAISSVectorStore):
        self.vector_store = vector_store
        
    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_RETRIEVAL,
        min_score: float = SIMILARITY_THRESHOLD
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Maximum number of results
            min_score: Minimum similarity score threshold
            
        Returns:
            List of relevant document chunks
        """
        # Get results from vector store
        results = self.vector_store.search(query, top_k=top_k)
        
        # Filter by minimum score
        filtered_results = [
            r for r in results 
            if r["similarity_score"] >= min_score
        ]
        
        return filtered_results
    
    def format_context(self, results: List[Dict[str, Any]]) -> str:
        """
        Format retrieved results into context string.
        
        Args:
            results: List of retrieved chunks
            
        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant information found in the knowledge base."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source = result["metadata"].get("source", "Unknown")
            content = result["content"]
            score = result["similarity_score"]
            
            context_parts.append(
                f"[Document {i}] (Source: {source}, Relevance: {score:.2f})\n{content}"
            )
        
        return "\n\n---\n\n".join(context_parts)
    
    def get_sources(self, results: List[Dict[str, Any]]) -> List[str]:
        """
        Extract unique sources from results.
        
        Args:
            results: List of retrieved chunks
            
        Returns:
            List of unique source names
        """
        sources = set()
        for result in results:
            source = result["metadata"].get("source", "Unknown")
            sources.add(source)
        return sorted(list(sources))
