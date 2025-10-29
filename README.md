# 🏛️ PolicyPal - Indian Government Schemes RAG System

A **Retrieval-Augmented Generation (RAG)** system for querying Indian government schemes (central and state-level) with **strict anti-hallucination safeguards**.

## 🎯 Features

- **🔍 FAISS Vector Database**: Fast cosine similarity search for document retrieval
- **🤖 DeepSeek LLM**: Free, powerful language model via OpenRouter API
- **📚 Sentence Transformers**: High-quality embeddings using `all-MiniLM-L6-v2`
- **✅ Citation-Based Responses**: Every answer includes source citations
- **🚫 No Hallucinations**: Strict prompt engineering to prevent made-up information
- **🎨 Gradio Interface**: User-friendly web UI
- **📦 Fixed-Size Chunking**: 800-token chunks with 120-token overlap

## 📋 Requirements

- Python 3.8+
- Windows/Linux/macOS
- 2GB+ RAM (for embedding model)
- Internet connection (for first-time model download)

## 🚀 Quick Start

### 1. Install Dependencies

```powershell
# Create virtual environment (recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install packages
pip install -r requirements.txt
```

### 2. Verify Dataset Structure

Ensure your `Schemes_Dataset` folder is structured as:

```
Schemes_Dataset/
├── andhra-pradesh/
│   ├── state_andhra-pradesh_doc_1.txt
│   ├── state_andhra-pradesh_doc_2.txt
│   └── ...
├── central/
│   └── ...
├── maharashtra/
│   └── ...
└── [other states]/
```

### 3. Run the Application

```powershell
python app.py
```

The application will:
1. Load all documents from `Schemes_Dataset/` (should take 10-30 seconds)
2. Create fixed-size chunks (800 tokens, 120 overlap)
3. Build FAISS vector index with embeddings
4. Launch Gradio interface at `http://127.0.0.1:7860`

### 4. Use the Interface

Open your browser to `http://127.0.0.1:7860` and ask questions like:

- "What are the eligibility criteria for PM-KISAN scheme?"
- "Tell me about employment schemes in Karnataka"
- "What is the application process for Ayushman Bharat?"

## 🔑 Configuration

### API Keys & Tokens

The application requires API keys to function. Set them up using a `.env` file:

```powershell
# Copy example file
copy .env.example .env

# Edit .env with your credentials
notepad .env
```

Add your credentials to the `.env` file:

```
HUGGING_FACE_TOKEN=your_hugging_face_token_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Then update `app.py` to load from environment:

```python
from dotenv import load_dotenv
load_dotenv()

HUGGING_FACE_TOKEN = os.getenv("HUGGING_FACE_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
```

### Retrieval Parameters

Edit `app.py` to adjust:

```python
# Chunking
CHUNK_SIZE = 800          # Tokens per chunk
CHUNK_OVERLAP = 120       # Overlap between chunks

# Retrieval
TOP_K = 5                 # Number of chunks to retrieve
MIN_SIMILARITY_SCORE = 0.28  # Minimum cosine similarity (0-1)
```

### Model Configuration

```python
# Embedding Model (Hugging Face)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# LLM Model (OpenRouter)
LLM_MODEL_NAME = "deepseek/deepseek-chat-v3.1:free"
```

## 📊 System Architecture

```
┌─────────────┐
│  User Query │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│ Sentence Transformer│
│   (Embedding)       │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  FAISS Vector Store │
│  (Cosine Similarity)│
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Top-K Retrieval    │
│  (min_score filter) │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Prompt Construction│
│  + Retrieved Chunks │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  DeepSeek LLM       │
│  (OpenRouter API)   │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Cited Response     │
└─────────────────────┘
```

## 🎯 Anti-Hallucination Measures

### 1. Strict System Prompt
```
- Use ONLY the provided Retrieved Context
- No prior knowledge or external sources
- If insufficient context: "I'm sorry, I don't have enough information..."
- No speculation or unstated facts
```

### 2. Citation Requirements
Every factual statement must include inline citation:
```
[filepath#Lstart-Lend]
```

### 3. Minimum Similarity Threshold
Chunks below `0.28` cosine similarity are excluded.

### 4. Low Temperature
LLM temperature set to `0.1` for deterministic outputs.

### 5. Explicit Refusal Message
Model trained to refuse when context is insufficient.

## 🧪 Example Queries

### Query 1: Specific Scheme Details
**Question**: "What is the pension amount under the Widow Pension Scheme in Uttar Pradesh?"

**Expected Response**:
```
The pension amount is Rs. 500 per month [c:\...\uttar-pradesh\state_uttar-pradesh_doc_15.txt#L45-L52].

- Monthly pension: Rs. 500 [c:\...\uttar-pradesh\state_uttar-pradesh_doc_15.txt#L45-L52]
- Eligibility: Widows aged 18+ with annual income below poverty line [c:\...\uttar-pradesh\state_uttar-pradesh_doc_15.txt#L53-L58]
```

### Query 2: Cross-State Comparison
**Question**: "Compare agricultural loan schemes in Punjab and Haryana"

**Expected Response**: Retrieved context from both states with citations.

### Query 3: Insufficient Context
**Question**: "What is the budget allocation for 2025?"

**Expected Response**:
```
I'm sorry, I don't have enough information in the provided context to answer that.
```

## 📁 Project Structure

```
PolicyPal/
├── app.py                 # Main RAG application
├── requirements.txt       # Python dependencies
├── config.yaml           # Configuration & prompt templates
├── .env.example          # Environment variables template
├── README.md             # This file
└── Schemes_Dataset/      # Dataset folder
    ├── andhra-pradesh/
    ├── central/
    ├── maharashtra/
    └── ...
```

## 🔧 Troubleshooting

### Issue: "No documents found in Schemes_Dataset"
**Solution**: Ensure `Schemes_Dataset/` exists in the same directory as `app.py`.

### Issue: "Error loading embedding model"
**Solution**: Check internet connection for first-time model download. Model will be cached locally (~100MB).

### Issue: "OpenRouter API error"
**Solution**: Verify API key is valid. Check OpenRouter dashboard for rate limits.

### Issue: FAISS build is slow
**Solution**: Normal for large datasets. First run takes 2-5 minutes for ~5000 documents.

### Issue: Low-quality responses
**Solution**: 
- Increase `TOP_K` to retrieve more context
- Decrease `MIN_SIMILARITY_SCORE` to include more chunks
- Verify source documents are well-formatted

## 🎨 Customization

### Change Gradio Theme
Edit `app.py`:
```python
with gr.Blocks(theme=gr.themes.Base()) as demo:  # or Soft(), Glass(), etc.
```

### Add State/Central Filter
Add dropdown in Gradio interface and filter documents by state folder.

### Export Citations to PDF
Integrate `reportlab` to generate PDF reports with citations.

## 📝 Configuration Reference

See `config.yaml` for complete configuration structure including:
- Prompt templates
- Chunking parameters
- Model configurations
- Validation checklist
- Example queries

## 🤝 Contributing

To extend this system:

1. **Add new data sources**: Place `.txt` files in `Schemes_Dataset/[state]/`
2. **Improve chunking**: Implement semantic chunking in `chunk_document()`
3. **Add filters**: Extend Gradio UI with state/category filters
4. **Better embeddings**: Try `sentence-transformers/all-mpnet-base-v2`
5. **Local LLM**: Replace OpenRouter with Ollama/LlamaCPP

## 📄 License

This project is provided as-is for educational purposes.

## 🙏 Acknowledgments

- **Hugging Face**: Sentence Transformers library
- **OpenRouter**: Free LLM API access
- **DeepSeek**: High-quality open model
- **Meta AI**: FAISS vector database
- **Gradio**: Easy-to-use UI framework

---

**Built with ❤️ for accurate, citation-based government scheme information.**
