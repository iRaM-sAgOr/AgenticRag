"""
Document Processing Module
Handles document loading, chunking, and embedding generation
"""

import os
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from openai import AzureOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)
from tqdm import tqdm

from src.config import (
    DOCUMENTS_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    AZURE_API_KEY,
    AZURE_ENDPOINT,
    AZURE_EMBEDDING_DEPLOYMENT,
    AZURE_EMBEDDING_API_VERSION
)


class DocumentProcessor:
    """Processes documents: loading, chunking, and embedding."""
    
    def __init__(self):
        # Initialize Azure OpenAI client for embeddings
        self.azure_client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            azure_endpoint=AZURE_ENDPOINT,
            api_version=AZURE_EMBEDDING_API_VERSION
        )
        print(f"🔷 Using Azure OpenAI Embeddings: {AZURE_EMBEDDING_DEPLOYMENT}")
            
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
    def load_documents(self, directory: Path = DOCUMENTS_DIR) -> List[Dict[str, Any]]:
        """
        Load documents from directory.
        
        Args:
            directory: Path to documents directory
            
        Returns:
            List of document dictionaries with content and metadata
        """
        documents = []
        supported_extensions = {'.pdf', '.docx', '.txt'}
        
        files = [f for f in directory.iterdir() 
                if f.is_file() and f.suffix.lower() in supported_extensions]
        
        if not files:
            print(f"⚠️  No documents found in {directory}")
            return documents
        
        print(f"📂 Loading {len(files)} documents...")
        
        for file_path in tqdm(files, desc="Loading documents"):
            try:
                loader = self._get_loader(file_path)
                loaded_docs = loader.load()
                
                for doc in loaded_docs:
                    documents.append({
                        "content": doc.page_content,
                        "metadata": {
                            "source": str(file_path.name),
                            "path": str(file_path),
                            **doc.metadata
                        }
                    })
            except Exception as e:
                print(f"❌ Error loading {file_path.name}: {e}")
                
        print(f"✅ Loaded {len(documents)} document(s)")
        return documents
    
    def _get_loader(self, file_path: Path):
        """Get appropriate document loader based on file extension."""
        extension = file_path.suffix.lower()
        
        if extension == '.pdf':
            return PyPDFLoader(str(file_path))
        elif extension == '.docx':
            return Docx2txtLoader(str(file_path))
        elif extension == '.txt':
            return TextLoader(str(file_path))
        else:
            raise ValueError(f"Unsupported file type: {extension}")
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of chunk dictionaries with content and metadata
        """
        chunks = []
        
        print(f"✂️  Chunking documents...")
        
        for doc in tqdm(documents, desc="Chunking"):
            text_chunks = self.text_splitter.split_text(doc["content"])
            
            for i, chunk in enumerate(text_chunks):
                chunks.append({
                    "content": chunk,
                    "metadata": {
                        **doc["metadata"],
                        "chunk_id": i,
                        "total_chunks": len(text_chunks)
                    }
                })
        
        print(f"✅ Created {len(chunks)} chunks")
        return chunks
    
    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> np.ndarray:
        """
        Generate embeddings for document chunks.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Numpy array of embeddings
        """
        print(f"🔢 Generating embeddings...")
        
        texts = [chunk["content"] for chunk in chunks]
        
        # Use Azure OpenAI Embeddings
        embeddings_list = []
        batch_size = 16  # Azure has limits on batch size
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch = texts[i:i + batch_size]
            response = self.azure_client.embeddings.create(
                input=batch,
                model=AZURE_EMBEDDING_DEPLOYMENT
            )
            batch_embeddings = [data.embedding for data in response.data]
            embeddings_list.extend(batch_embeddings)
        
        embeddings = np.array(embeddings_list, dtype='float32')
        
        print(f"✅ Generated {len(embeddings)} embeddings")
        return embeddings
    
    def process_documents(self) -> tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Complete document processing pipeline.
        
        Returns:
            Tuple of (chunks, embeddings)
        """
        # Load documents
        documents = self.load_documents()
        
        if not documents:
            raise ValueError("No documents to process. Add documents to the documents/ folder.")
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Generate embeddings
        embeddings = self.generate_embeddings(chunks)
        
        return chunks, embeddings
