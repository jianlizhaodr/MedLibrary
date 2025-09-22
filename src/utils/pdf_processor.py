"""
PDF processing utility for medical knowledge base.
"""
import PyPDF2
from pathlib import Path
from typing import List, Dict
import json
import hashlib
import os

class PDFProcessor:
    def __init__(self, pdf_dir: str):
        self.pdf_dir = Path(pdf_dir)
        self.knowledge_base = {}
        self.cache_dir = self.pdf_dir / '.cache'
        
    def _get_cache_files(self) -> dict:
        """Get all valid cache files and their corresponding PDF information."""
        cache_files = {}
        if not self.cache_dir.exists():
            return cache_files
            
        for cache_file in self.cache_dir.glob("*.json"):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    pdf_path = self.pdf_dir / data['filename']
                    
                    # Verify if the cache is still valid
                    if pdf_path.exists() and os.path.getmtime(pdf_path) == data['mtime']:
                        cache_files[data['filename']] = {
                            'cache_path': cache_file,
                            'data': data
                        }
            except:
                continue
        return cache_files

    def _process_pdf(self, pdf_path: Path) -> str:
        """Process a PDF file and return its text content."""
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            chunk_size = 10
            for i in range(0, len(reader.pages), chunk_size):
                chunk = reader.pages[i:i + chunk_size]
                text += "\n".join(page.extract_text() for page in chunk)
            return text

    def load_pdfs(self, callback=None) -> Dict[str, str]:
        """
        Load PDFs from cache or process them if needed.
        Returns a dictionary mapping file names to their text content.
        """
        try:
            # Load all cache files at once
            cache_files = self._get_cache_files()
            
            # Load cached content into knowledge base
            for pdf_name, cache_info in cache_files.items():
                self.knowledge_base[pdf_name] = cache_info['data']['text']
            
            return self.knowledge_base
            
        except Exception as e:
            print(f"Error loading cache: {str(e)}")
            return {}

    def get_context_window(self, query: str, window_size: int = 3000) -> str:
        """
        Get relevant context from the knowledge base for a given query.
        Uses a simple sliding window approach.
        """
        all_text = " ".join(self.knowledge_base.values())
        # In a production environment, we would implement more sophisticated
        # context retrieval using embeddings and semantic search
        # For now, we'll return a fixed window of text
        return all_text[:window_size]