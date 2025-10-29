"""
PolicyPal RAG System - Indian Government Schemes Q&A
A rigorous RAG implementation with anti-hallucination safeguards
"""

import os
import re
import glob
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

import gradio as gr
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import openai
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# CONFIGURATION
# ============================================================================

# API Keys and Tokens (loaded from environment variables)
HUGGING_FACE_TOKEN = os.getenv("HUGGING_FACE_TOKEN", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Model Configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "meta-llama/llama-3.3-8b-instruct:free"  # Free tier model with good performance
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Chunking Configuration
CHUNK_SIZE = 800  # tokens (approximate, using words as proxy)
CHUNK_OVERLAP = 120  # tokens overlap between chunks

# Retrieval Configuration
TOP_K = 5
MIN_SIMILARITY_SCORE = 0.28

# Dataset Path
DATASET_PATH = "Schemes_Dataset"

# Cache Configuration
CACHE_DIR = "cache"
INDEX_CACHE_FILE = os.path.join(CACHE_DIR, "faiss_index.pkl")
DOCUMENTS_CACHE_FILE = os.path.join(CACHE_DIR, "documents.pkl")

# System Prompt Template
SYSTEM_PROMPT = """You are a rigorous RAG answerer operating over a local dataset of Indian government schemes (state and central).
Rules:
- Use ONLY the provided Retrieved Context. Do not use prior knowledge or external sources.
- If the context is insufficient, answer exactly: "I'm sorry, I don't have enough information in the provided context to answer that."
- Do not speculate or infer unstated facts. No hallucinations.
- Every factual statement must be traceable to a cited snippet.
- Cite sources inline for each fact using this exact format: [filepath#Lstart-Lend]
- Prefer concise, impersonal answers. Bullet lists when helpful.
- Do not output chain-of-thought. Provide final answers only.
- Language: default to English unless the user asks otherwise."""

USER_PROMPT_TEMPLATE = """You will be given retrieved snippets from a local corpus. Answer the user's query strictly from those snippets.

Retrieved Context (top-{top_k} by cosine similarity):
{retrieved_chunks}
---
Citation format:
- For each fact you state, include at least one inline citation like:
  [filepath#Lstart-Lend]
- If multiple snippets support a fact, you may include multiple citations.

Constraints:
- Do not include any information not found in the Retrieved Context.
- If a required detail is missing, explicitly state that it is not available in the provided context and stop.
- Keep answers short and impersonal. No marketing language. No assumptions.
- Do not rewrite or normalize figures, dates, or names—quote them as-is when necessary.

Output Style:
- Start with a one-sentence answer (if possible).
- Then provide a short bullet list of key points with citations on each bullet.
- If there are caveats or missing info, add a final "Notes" bullet.

User Query:
{query}"""

# ============================================================================
# DOCUMENT LOADING AND CHUNKING
# ============================================================================

class Document:
    """Represents a document chunk with metadata"""
    def __init__(self, text: str, filepath: str, start_line: int, end_line: int):
        self.text = text
        self.filepath = filepath
        self.start_line = start_line
        self.end_line = end_line
    
    def __repr__(self):
        return f"Document(filepath={self.filepath}, lines={self.start_line}-{self.end_line})"


def load_documents_from_folder(folder_path: str) -> List[Document]:
    """Load all text documents from the dataset folder"""
    documents = []
    
    # Find all .txt files recursively
    txt_files = glob.glob(os.path.join(folder_path, "**/*.txt"), recursive=True)
    
    print(f"Found {len(txt_files)} text files in {folder_path}")
    
    for filepath in txt_files:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            # Store the full document with line information
            text = ''.join(lines)
            if text.strip():  # Only add non-empty documents
                documents.append(Document(
                    text=text.strip(),
                    filepath=os.path.abspath(filepath),
                    start_line=1,
                    end_line=len(lines)
                ))
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
    
    print(f"Loaded {len(documents)} documents")
    return documents


def simple_tokenize(text: str) -> List[str]:
    """Simple whitespace tokenization (proxy for tokens)"""
    return text.split()


def chunk_document(document: Document, chunk_size: int, overlap: int) -> List[Document]:
    """Split a document into fixed-size chunks with overlap"""
    tokens = simple_tokenize(document.text)
    chunks = []
    
    if len(tokens) <= chunk_size:
        # Document is smaller than chunk size, return as-is
        return [document]
    
    # Create overlapping chunks
    start = 0
    chunk_id = 0
    
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = ' '.join(chunk_tokens)
        
        # Estimate line numbers proportionally
        total_lines = document.end_line - document.start_line + 1
        start_line = document.start_line + int((start / len(tokens)) * total_lines)
        end_line = document.start_line + int((end / len(tokens)) * total_lines)
        
        chunks.append(Document(
            text=chunk_text,
            filepath=document.filepath,
            start_line=start_line,
            end_line=max(start_line, end_line)
        ))
        
        chunk_id += 1
        
        # Move to next chunk with overlap
        if end >= len(tokens):
            break
        start = end - overlap
    
    return chunks


def create_chunks(documents: List[Document], chunk_size: int, overlap: int) -> List[Document]:
    """Create chunks from all documents"""
    all_chunks = []
    
    for doc in documents:
        chunks = chunk_document(doc, chunk_size, overlap)
        all_chunks.extend(chunks)
    
    print(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
    return all_chunks


# ============================================================================
# VECTOR STORE (FAISS)
# ============================================================================

class FAISSVectorStore:
    """FAISS-based vector store for document retrieval"""
    
    def __init__(self, embedding_model_name: str, hf_token: str = None):
        print(f"Loading embedding model: {embedding_model_name}")
        print("(This may take a few minutes on first run while downloading the model...)")
        # Set HF token if provided
        if hf_token:
            os.environ['HUGGINGFACE_TOKEN'] = hf_token
        
        try:
            # Try to load from cache first (offline mode)
            self.model = SentenceTransformer(embedding_model_name, local_files_only=True)
            print(f"✓ Model loaded from cache!")
        except Exception as e:
            print(f"Model not in cache, downloading... (this may take a few minutes)")
            # If not in cache, download it
            self.model = SentenceTransformer(embedding_model_name)
            print(f"✓ Model downloaded and loaded successfully!")
        
        self.index = None
        self.documents = []
        self.dimension = None
    
    def build_index(self, documents: List[Document]):
        """Build FAISS index from documents"""
        print("Building FAISS index...")
        self.documents = documents
        
        # Generate embeddings
        texts = [doc.text for doc in documents]
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        self.dimension = embeddings.shape[1]
        
        # Create FAISS index (Inner Product for cosine similarity with normalized vectors)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings.astype('float32'))
        
        print(f"Index built with {self.index.ntotal} vectors (dimension={self.dimension})")
    
    def save_index(self, index_path: str, documents_path: str):
        """Save FAISS index and documents to disk"""
        if self.index is None:
            raise ValueError("No index to save. Build index first.")
        
        # Create cache directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save documents using pickle
        with open(documents_path, 'wb') as f:
            pickle.dump(self.documents, f)
        
        print(f"✓ Index saved to {index_path}")
        print(f"✓ Documents saved to {documents_path}")
    
    def load_index(self, index_path: str, documents_path: str):
        """Load FAISS index and documents from disk"""
        if not os.path.exists(index_path) or not os.path.exists(documents_path):
            return False
        
        print(f"Loading cached index from {index_path}...")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load documents
        with open(documents_path, 'rb') as f:
            self.documents = pickle.load(f)
        
        self.dimension = self.index.d
        
        print(f"✓ Index loaded with {self.index.ntotal} vectors (dimension={self.dimension})")
        return True
    
    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> List[Tuple[Document, float]]:
        """Search for most similar documents using cosine similarity"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Filter by minimum score and return results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if score >= min_score:
                results.append((self.documents[idx], float(score)))
        
        return results


# ============================================================================
# LLM INTEGRATION (OpenRouter)
# ============================================================================

class OpenRouterLLM:
    """OpenRouter API client for LLM inference"""
    
    def __init__(self, api_key: str, model_name: str, base_url: str):
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url
        
        # Configure OpenAI client to use OpenRouter with custom headers
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={
                "HTTP-Referer": "http://localhost:7861",  # Your app URL
                "X-Title": "PolicyPal RAG System"  # Your app name
            }
        )
    
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        """Generate response from LLM"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature,
                max_tokens=2000,
                extra_body={
                    # Allow OpenRouter to use this data for model training (required for free tier)
                    "provider": {
                        "allow_fallbacks": False
                    }
                }
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"


# ============================================================================
# RAG PIPELINE
# ============================================================================

class RAGPipeline:
    """Complete RAG pipeline"""
    
    def __init__(self, vector_store: FAISSVectorStore, llm: OpenRouterLLM, 
                 top_k: int = 5, min_score: float = 0.28):
        self.vector_store = vector_store
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
    
    def format_retrieved_chunks(self, results: List[Tuple[Document, float]]) -> str:
        """Format retrieved chunks for LLM prompt"""
        formatted = []
        for idx, (doc, score) in enumerate(results, 1):
            chunk_text = f"[{idx}] {doc.filepath}#L{doc.start_line}-L{doc.end_line}\n{doc.text}\n"
            formatted.append(chunk_text)
        return "\n".join(formatted)
    
    def query(self, user_query: str) -> Tuple[str, List[Tuple[Document, float]]]:
        """Execute RAG query pipeline"""
        # Step 1: Retrieve relevant documents
        results = self.vector_store.search(user_query, top_k=self.top_k, min_score=self.min_score)
        
        if not results:
            return "I'm sorry, I don't have enough information in the provided context to answer that.", []
        
        # Step 2: Format retrieved chunks
        retrieved_chunks = self.format_retrieved_chunks(results)
        
        # Step 3: Generate prompt
        user_prompt = USER_PROMPT_TEMPLATE.format(
            top_k=self.top_k,
            retrieved_chunks=retrieved_chunks,
            query=user_query
        )
        
        # Step 4: Generate response
        response = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        
        return response, results


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_gradio_interface(rag_pipeline: RAGPipeline):
    """Create Gradio web interface"""
    
    def query_interface(question: str) -> Tuple[str, str]:
        """Handle user query and return response with sources"""
        if not question.strip():
            return "Please enter a question.", ""
        
        # Execute RAG query
        response, results = rag_pipeline.query(question)
        
        # Format sources for display
        sources_text = "### Retrieved Sources:\n\n"
        for idx, (doc, score) in enumerate(results, 1):
            sources_text += f"**[{idx}]** `{doc.filepath}` (Lines {doc.start_line}-{doc.end_line}) - Similarity: {score:.3f}\n"
            sources_text += f"```\n{doc.text[:300]}...\n```\n\n"
        
        if not results:
            sources_text = "No relevant sources found above the minimum similarity threshold."
        
        return response, sources_text
    
    # Create Gradio interface
    with gr.Blocks(title="PolicyPal - Indian Government Schemes Q&A", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🏛️ PolicyPal - Indian Government Schemes Q&A
        
        Ask questions about Indian government schemes (central and state-level). 
        This system uses RAG (Retrieval-Augmented Generation) with strict anti-hallucination measures.
        
        **Features:**
        - 🔍 FAISS vector search with cosine similarity
        - 🤖 DeepSeek LLM via OpenRouter
        - 📚 Sentence Transformers embeddings
        - ✅ Citation-based responses with no hallucinations
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="e.g., What are the eligibility criteria for PM-KISAN scheme?",
                    lines=3
                )
                submit_btn = gr.Button("Ask Question", variant="primary", size="lg")
                
                gr.Markdown("### Answer:")
                answer_output = gr.Markdown()
            
            with gr.Column(scale=1):
                gr.Markdown("### 📖 Retrieved Sources")
                sources_output = gr.Markdown()
        
        gr.Markdown("""
        ---
        ### 💡 Tips for Best Results:
        - Be specific in your questions
        - Mention state names when asking about state-specific schemes
        - All answers include citations to source documents
        - If information is not available in the dataset, the system will tell you honestly
        """)
        
        # Event handlers - using queue=False to avoid asyncio issues
        submit_btn.click(
            fn=query_interface,
            inputs=[question_input],
            outputs=[answer_output, sources_output],
            queue=False
        )
        
        question_input.submit(
            fn=query_interface,
            inputs=[question_input],
            outputs=[answer_output, sources_output],
            queue=False
        )
    
    return demo


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Initialize and run the RAG system"""
    print("=" * 80)
    print("PolicyPal RAG System - Initializing...")
    print("=" * 80)
    
    # Initialize vector store with model
    print("\n[1/5] Initializing embedding model...")
    vector_store = FAISSVectorStore(EMBEDDING_MODEL_NAME, HUGGING_FACE_TOKEN)
    
    # Try to load from cache first
    cache_exists = os.path.exists(INDEX_CACHE_FILE) and os.path.exists(DOCUMENTS_CACHE_FILE)
    
    if cache_exists:
        print("\n[2/5] Loading FAISS index from cache...")
        try:
            if vector_store.load_index(INDEX_CACHE_FILE, DOCUMENTS_CACHE_FILE):
                print("✓ Loaded from cache successfully!")
            else:
                cache_exists = False
        except Exception as e:
            print(f"⚠️  Cache load failed: {e}")
            cache_exists = False
    
    if not cache_exists:
        # Build index from scratch
        print("\n[2/5] Loading documents...")
        documents = load_documents_from_folder(DATASET_PATH)
        
        if not documents:
            print(f"ERROR: No documents found in {DATASET_PATH}")
            return
        
        print("\n[3/5] Creating chunks...")
        chunks = create_chunks(documents, CHUNK_SIZE, CHUNK_OVERLAP)
        
        print("\n[4/5] Building FAISS vector index...")
        vector_store.build_index(chunks)
        
        # Save to cache
        print("\n[4.5/5] Saving index to cache...")
        vector_store.save_index(INDEX_CACHE_FILE, DOCUMENTS_CACHE_FILE)
    
    # Initialize LLM
    print("\n[5/5] Initializing LLM (DeepSeek via OpenRouter)...")
    llm = OpenRouterLLM(OPENROUTER_API_KEY, LLM_MODEL_NAME, OPENROUTER_BASE_URL)
    
    # Create RAG pipeline
    print("\n[6/5] Creating RAG pipeline...")
    rag_pipeline = RAGPipeline(vector_store, llm, TOP_K, MIN_SIMILARITY_SCORE)
    
    print("\n" + "=" * 80)
    print("✅ System initialized successfully!")
    print("=" * 80)
    
    # Launch Gradio interface
    print("\n🚀 Launching Gradio interface...")
    demo = create_gradio_interface(rag_pipeline)
    # Use queue=False to avoid asyncio issues with Python 3.14
    # Server will find an available port automatically (starts at 7860)
    demo.launch(share=False, server_name="127.0.0.1")


if __name__ == "__main__":
    main()
