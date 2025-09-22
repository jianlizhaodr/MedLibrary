"""
Preprocess PDFs and store their content in cache.
Run this script before starting the Streamlit app to ensure fast startup.
"""
import json
import hashlib
import os
from pathlib import Path
from tqdm import tqdm
import PyPDF2
from utils.rag_processor import RAGProcessor

def validate_pdf(pdf_path):
    """Validate a PDF file before processing."""
    try:
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            if len(reader.pages) == 0:
                return False, "PDF file contains no pages"
            return True, None
    except Exception as e:
        return False, f"Invalid PDF file: {str(e)}"

def process_single_pdf(pdf_file, cache_dir):
    """Process a single PDF file and cache its contents."""
    try:
        # Generate cache key based on file name and modification time
        mtime = os.path.getmtime(pdf_file)
        cache_key = f"{pdf_file.name}_{mtime}"
        hash_key = hashlib.md5(cache_key.encode()).hexdigest()
        cache_path = cache_dir / f"{hash_key}.json"
        
        # Skip if already in cache and up to date
        if cache_path.exists():
            print(f"\n-> {pdf_file.name} is already cached and up to date.")
            return True
        
        # Process the PDF
        with open(pdf_file, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            # Initialize cache data structure
            cache_data = {
                'filename': pdf_file.name,
                'mtime': mtime,
                'hash': hash_key,
                'text': '',
                'pages': [],
                'num_pages': len(reader.pages)
            }
            
            # Process pages in chunks for better performance
            chunk_size = 10
            for i in range(0, len(reader.pages), chunk_size):
                chunk = reader.pages[i:i + chunk_size]
                pages_text = [page.extract_text() for page in chunk]
                # Add page data
                for j, page_text in enumerate(pages_text):
                    page_num = i + j + 1
                    cache_data['pages'].append({
                        'number': page_num,
                        'text': page_text
                    })
                    cache_data['text'] += page_text + "\n"
            
            # Save to cache
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
            
            print(f"\n[OK] Successfully processed and cached: {pdf_file.name}")
            print(f"  Pages: {len(reader.pages)}")
            return True
            
    except Exception as e:
        print(f"\n[ERROR] Error processing {pdf_file.name}: {str(e)}")
        return False

def build_rag_index(cache_dir, processed_files):
    """Build the RAG index from cached documents."""
    try:
        rag_processor = RAGProcessor(cache_dir)
        all_texts = {}
        
        # Load cached documents
        for cache_file in cache_dir.glob("*.json"):
            # Skip text_chunks.json and faiss_index as they're output files
            if cache_file.name in ['text_chunks.json', 'faiss_index.idx']:
                continue
                
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if data.get('filename') and data.get('text'):
                        all_texts[data['filename']] = data['text']
            except Exception as e:
                print(f"\n[ERROR] Error loading cache file {cache_file.name}: {str(e)}")
                continue
        
        if all_texts:
            # Process documents and create index
            print(f"\n[INFO] Creating RAG index with {len(all_texts)} documents...")
            rag_processor.process_documents(all_texts)
            print("\n[SUCCESS] Preprocessing and RAG indexing complete! The Streamlit app will now start much faster.")
            print("\n[INFO] Successfully processed files:")
            for filename in processed_files:
                print(f"  - {filename}")
            return True
        else:
            print("\n[ERROR] No documents were successfully processed. Please check the errors above.")
            return False
            
    except Exception as e:
        print(f"\n[ERROR] Error during RAG indexing: {str(e)}")
        return False

def preprocess_pdfs():
    """Main function to preprocess PDFs and build the RAG index."""
    try:
        # Get the absolute path of the script's directory and go up one level
        base_dir = Path(__file__).parent.parent.absolute()
        cache_dir = base_dir / 'cache'
        cache_dir.mkdir(exist_ok=True)
        
        print(f"Working directory: {base_dir}")
        print(f"Cache directory: {cache_dir}")
        
        # Find all PDFs in the current directory
        pdf_files = list(base_dir.glob("*.pdf"))
        
        if not pdf_files:
            print("[ERROR] No PDF files found in the directory!")
            return
        
        print(f"\n[INFO] Found {len(pdf_files)} PDF files to process:")
        validated_pdfs = []
        for pdf_file in pdf_files:
            # Validate PDF before processing
            is_valid, error = validate_pdf(pdf_file)
            if is_valid:
                print(f"[OK] {pdf_file.name}")
                validated_pdfs.append(pdf_file)
            else:
                print(f"[FAIL] {pdf_file.name} - {error}")
        
        if not validated_pdfs:
            print("\n[ERROR] No valid PDF files found!")
            return
            
        print(f"\n[INFO] Processing {len(validated_pdfs)} valid PDFs...")
        processed_files = []
        
        # Process each valid PDF
        for pdf_file in tqdm(validated_pdfs, desc="Processing PDFs"):
            if process_single_pdf(pdf_file, cache_dir):
                processed_files.append(pdf_file.name)
        
        if not processed_files:
            print("\n[ERROR] No files were successfully processed!")
            return
        
        print("\n[INFO] Building RAG index for efficient retrieval...")
        build_rag_index(cache_dir, processed_files)
            
    except Exception as e:
        print(f"\n[ERROR] Error during preprocessing: {str(e)}")

if __name__ == "__main__":
    preprocess_pdfs()