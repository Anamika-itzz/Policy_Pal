"""
Test script to verify setup and download models
"""
import os
from dotenv import load_dotenv

load_dotenv()
HUGGINGFACE_TOKEN = os.getenv('HUGGINGFACE_TOKEN', '')
if HUGGINGFACE_TOKEN:
    os.environ['HUGGINGFACE_TOKEN'] = HUGGINGFACE_TOKEN

print("Testing imports...")
import gradio as gr
print("✓ Gradio imported")

import numpy as np
print("✓ NumPy imported")

import faiss
print("✓ FAISS imported")

print("\nDownloading SentenceTransformer model (this may take a few minutes)...")
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("✓ SentenceTransformer model loaded")

print("\nTesting embedding...")
embeddings = model.encode(["This is a test sentence"], show_progress_bar=False)
print(f"✓ Embedding created with shape: {embeddings.shape}")

print("\nTesting OpenAI client...")
import openai
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY', '')
client = openai.OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)
print("✓ OpenAI client initialized")

print("\n" + "="*60)
print("✅ All setup tests passed!")
print("="*60)
