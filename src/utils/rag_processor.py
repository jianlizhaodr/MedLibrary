"""
RAG (Retrieval Augmented Generation) utilities for efficient context retrieval.
"""
import json
import numpy as np
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer
import nltk
from typing import List, Dict, Tuple
import os

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class RAGProcessor:
    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.index_path = self.cache_dir / "faiss_index.idx"
        self.chunks_path = self.cache_dir / "text_chunks.json"
        
        # Initialize device
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize model with proper device handling
        try:
            self.model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        except RuntimeError:
            # Fallback to CPU if GPU initialization fails
            self.device = "cpu"
            self.model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        
        # Initialize FAISS index
        self.embedding_size = 384  # Size for all-MiniLM-L6-v2
        self.index = faiss.IndexFlatL2(self.embedding_size)
        self.chunks = []
        
    def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """Split text into chunks using NLTK's sentence tokenizer."""
        sentences = nltk.sent_tokenize(text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0
            current_chunk.append(sentence)
            current_length += sentence_length
            
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks

    def process_documents(self, documents: Dict[str, str]):
        """Process documents and create FAISS index."""
        try:
            print("Starting document processing...")
            all_chunks = []
            embeddings = []
            
            # Process each document
            total_chunks = 0
            for doc_name, content in documents.items():
                print(f"Processing {doc_name}...")
                chunks = self.chunk_text(content)
                total_chunks += len(chunks)
                print(f"Generated {len(chunks)} chunks from {doc_name}")
                
                # Store chunk metadata and compute embeddings
                for chunk in chunks:
                    all_chunks.append({
                        "text": chunk,
                        "source": doc_name
                    })
                    # Get embedding for chunk
                    embedding = self.model.encode([chunk])[0]
                    embeddings.append(embedding)
            
            print(f"Total chunks processed: {total_chunks}")
            
            # Convert embeddings to numpy array
            print("Converting embeddings to numpy array...")
            embeddings_array = np.array(embeddings).astype('float32')
            
            # Add to FAISS index
            print("Creating FAISS index...")
            self.index = faiss.IndexFlatL2(self.embedding_size)
            self.index.add(embeddings_array)
            self.chunks = all_chunks
            
            # Save index and chunks
            print("Saving index and chunks...")
            faiss.write_index(self.index, str(self.index_path))
            with open(self.chunks_path, 'w', encoding='utf-8') as f:
                json.dump(all_chunks, f, ensure_ascii=False, indent=2)
            
            print("Document processing complete!")
            return True
            
        except Exception as e:
            print(f"Error in process_documents: {str(e)}")
            return False

    def load_index(self) -> bool:
        """Load pre-built index and chunks."""
        try:
            if self.index_path.exists() and self.chunks_path.exists():
                self.index = faiss.read_index(str(self.index_path))
                with open(self.chunks_path, 'r', encoding='utf-8') as f:
                    self.chunks = json.load(f)
                return True
            return False
        except Exception as e:
            print(f"Error loading index: {str(e)}")
            return False

    def get_relevant_chunks(self, query: str, k: int = 5) -> List[Dict[str, str]]:
        """Retrieve k most relevant chunks for a query."""
        # Get query embedding
        query_embedding = self.model.encode([query])[0].astype('float32').reshape(1, -1)
        
        # Search index
        distances, indices = self.index.search(query_embedding, k)
        
        # Get relevant chunks with metadata
        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self.chunks):
                results.append(self.chunks[idx])
        
        return results

    def get_context_for_query(self, query: str, max_chunks: int = 3) -> Tuple[str, List[str]]:
        """Get relevant context and sources for a query."""
        chunks = self.get_relevant_chunks(query, k=max_chunks)
        context = "\n\n".join(chunk["text"] for chunk in chunks)
        sources = list(set(chunk["source"] for chunk in chunks))
        return context, sources