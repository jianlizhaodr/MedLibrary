"""
Medical Knowledge Base QA System
A Streamlit application for interactive Q&A with medical textbooks
"""

import streamlit as st
from pathlib import Path
from utils.gemini_qa import GeminiQA
from utils.rag_processor import RAGProcessor

# Page configuration
st.set_page_config(
    page_title="Medical Knowledge Base QA",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS for medical-themed styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #28a745 !important;
        color: white !important;
        border-radius: 10px !important;
        padding: 0.5rem 2rem !important;
        font-size: 1.1rem !important;
    }
    .stTextArea>div>div>textarea {
        border-color: #28a745 !important;
        border-radius: 10px !important;
    }
    h1 {
        color: #155724 !important;
        font-size: 2.5rem !important;
        margin-bottom: 2rem !important;
    }
    .answer-box {
        background-color: #e8f4ea;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #28a745;
        margin: 20px 0;
    }
    .source-box {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin-top: 15px;
    }
    </style>
""", unsafe_allow_html=True)

def display_sidebar():
    """Display sidebar with API key input and indexed resources"""
    with st.sidebar:
        st.header("🔑 API Configuration")
        st.text_input(
            "Enter your Google API Key:",
            type="password",
            help="Get your API key from [Google AI Studio](https://aistudio.google.com/app/apikey).",
            key="api_key_input"
        )

        if st.button("Submit API Key"):
            if st.session_state.api_key_input:
                st.session_state.api_key_submitted = st.session_state.api_key_input
                # If a new key is submitted, remove the old QA system to force re-initialization
                if 'qa_system' in st.session_state:
                    del st.session_state['qa_system']
                # Clear any previous error messages
                if 'error_message' in st.session_state:
                    del st.session_state['error_message']
                # Force a rerun to trigger QA system initialization
                st.rerun()
            else:
                st.warning("Please enter an API key.")

        if 'error_message' in st.session_state:
            st.error(st.session_state.error_message)

        st.markdown("---")
        st.header("📚 Knowledge Base")
        if "rag_processor" in st.session_state and hasattr(st.session_state.rag_processor, 'chunks'):
            st.markdown("### Indexed Resources:")
            total_chunks = len(st.session_state.rag_processor.chunks)
            st.markdown(f"**Total Knowledge Chunks:** {total_chunks}")
            st.markdown("**Available Resources:**")
            
            available_pdfs = set(chunk['source'] for chunk in st.session_state.rag_processor.chunks)
            for pdf_name in sorted(list(available_pdfs)):
                source_chunks = len([
                    chunk for chunk in st.session_state.rag_processor.chunks 
                    if chunk["source"] == pdf_name
                ])
                st.markdown(f"- 📖 {pdf_name}")
                st.caption(f"   ({source_chunks} chunks indexed)")
        else:
            st.warning("Knowledge base not loaded. Please run preprocessing.")

# Initialize RAG processor
if "rag_processor" not in st.session_state:
    try:
        with st.spinner("🔄 Initializing knowledge base..."):
            root_dir = Path(__file__).parent.parent.absolute()
            cache_dir = root_dir / "cache"
            st.session_state.rag_processor = RAGProcessor(cache_dir)
            st.session_state.rag_processor.load_index()
            st.success("✅ Knowledge base loaded!")
    except Exception as e:
        st.error(f"❌ Error loading knowledge base: {str(e)}")
        st.info("💡 Run preprocess_pdfs.py if you haven't.")
        st.stop()

# Initialize QA system once a submitted API key is available
if "api_key_submitted" in st.session_state and "qa_system" not in st.session_state:
    try:
        with st.spinner("🔑 Initializing QA system..."):
            st.session_state.qa_system = GeminiQA(api_key=st.session_state.api_key_submitted)
            st.success("✅ QA system initialized!")
            if 'error_message' in st.session_state:
                 del st.session_state['error_message']
    except Exception as e:
        st.session_state.error_message = f"❌ Invalid API Key or other error: Please check your key and try again. ({str(e)})"
        # Remove the submitted key to allow for a new attempt
        del st.session_state.api_key_submitted 
        # Remove the qa_system if it was partially initialized
        if 'qa_system' in st.session_state:
            del st.session_state['qa_system']
        st.rerun()

# Display sidebar with knowledge base info
display_sidebar()

# Main content
st.title("🏥 Medical Knowledge Base QA")

st.markdown("""
Welcome to the Medical Knowledge Base QA System! This AI-powered tool helps you find answers to your medical questions using:
- First Aid for the USMLE Step 1 2024
- First Aid for the USMLE Step 1 2025
""")

# Main QA interface (conditionally displayed)
if "qa_system" in st.session_state:
    question = st.text_area(
        "💭 Enter your medical question:",
        height=100,
        placeholder="E.g., What are the symptoms of acute appendicitis?"
    )

    if st.button("🔍 Ask Question", type="primary"):
        if question:
            with st.spinner("🔄 Finding relevant medical information..."):
                context, sources = st.session_state.rag_processor.get_context_for_query(question)
                answer = st.session_state.qa_system.get_answer(question, context)
                
                # Display answer and sources
                st.markdown("### 💡 Answer:")
                st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
                
                if sources:
                    st.markdown("#### 📚 Sources:")
                    source_html = "".join([f"- {s}<br>" for s in sources])
                    st.markdown(f'<div class="source-box">{source_html}</div>', unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please enter a question first.")
else:
    st.info("👋 Welcome! Please enter your Google API Key in the sidebar to activate the QA system.")