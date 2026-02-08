"""
FAISS Vector Store Module
Handles vector storage and similarity search
"""

import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from openai import AzureOpenAI

from src.config import (
    VECTOR_STORE_DIR, TOP_K_RETRIEVAL,
    AZURE_API_KEY, AZURE_ENDPOINT,
    AZURE_EMBEDDING_DEPLOYMENT, AZURE_EMBEDDING_API_VERSION
)


class FAISSVectorStore:
    """FAISS-based vector store for document embeddings."""
    
    def __init__(self):
        # Initialize Azure OpenAI client for query embeddings
        self.azure_client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            azure_endpoint=AZURE_ENDPOINT,
            api_version=AZURE_EMBEDDING_API_VERSION
        )
            
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict[str, Any]] = []
        self.dimension: Optional[int] = None
        
    def create_index(self, embeddings: np.ndarray, chunks: List[Dict[str, Any]]):
        """
        Create FAISS index from embeddings.
        
        Args:
            embeddings: Numpy array of embeddings
            chunks: List of chunk dictionaries
        """
        self.chunks = chunks
        self.dimension = embeddings.shape[1]
        
        print(f"🏗️  Creating FAISS index with {len(embeddings)} vectors...")
        
        # Ensure embeddings are float32 and contiguous
        embeddings = np.ascontiguousarray(embeddings.astype('float32'))
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create index (using IndexFlatIP for inner product/cosine similarity)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        
        print(f"✅ FAISS index created with {self.index.ntotal} vectors")
        
    def search(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of retrieved chunks with similarity scores
        """
        if self.index is None or not self.chunks:
            raise ValueError("Index not loaded. Please load or create an index first.")
        
        # Generate query embedding using Azure OpenAI
        response = self.azure_client.embeddings.create(
            input=[query],
            model=AZURE_EMBEDDING_DEPLOYMENT
        )
        query_embedding = np.array([response.data[0].embedding], dtype='float32')
            
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Prepare results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append({
                    "content": self.chunks[idx]["content"],
                    "metadata": self.chunks[idx]["metadata"],
                    "similarity_score": float(score)
                })
        
        return results
    
    def save(self, path: Path = VECTOR_STORE_DIR):
        """
        Save index and chunks to disk.
        
        Args:
            path: Directory to save index
        """
        if self.index is None:
            raise ValueError("No index to save")
        
        path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = path / "faiss_index.bin"
        faiss.write_index(self.index, str(index_path))
        
        # Save chunks metadata
        chunks_path = path / "chunks.pkl"
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        print(f"💾 Vector store saved to {path}")
        
    def load(self, path: Path = VECTOR_STORE_DIR):
        """
        Load index and chunks from disk.
        
        Args:
            path: Directory to load index from
        """
        index_path = path / "faiss_index.bin"
        chunks_path = path / "chunks.pkl"
        
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Vector store not found at {path}. "
                "Please run indexing first with 'python main.py index'"
            )
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        
        # Load chunks metadata
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        self.dimension = self.index.d
        
        print(f"📚 Loaded vector store with {self.index.ntotal} vectors")
        
    def is_indexed(self) -> bool:
        """Check if vector store is indexed."""
        index_path = VECTOR_STORE_DIR / "faiss_index.bin"
        chunks_path = VECTOR_STORE_DIR / "chunks.pkl"
        return index_path.exists() and chunks_path.exists()
