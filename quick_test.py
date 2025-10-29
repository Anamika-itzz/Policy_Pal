"""Quick model download test"""
import os
from dotenv import load_dotenv

load_dotenv()
HUGGINGFACE_TOKEN = os.getenv('HUGGINGFACE_TOKEN', '')
if HUGGINGFACE_TOKEN:
    os.environ['HUGGINGFACE_TOKEN'] = HUGGINGFACE_TOKEN

print("Downloading/loading model...")
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("Model loaded!")
print("Testing...")
emb = model.encode(["Hello world"])
print(f"Success! Embedding shape: {emb.shape}")
