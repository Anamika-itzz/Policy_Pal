"""
Script to pre-download the embedding model
This ensures the model is cached locally before running the main app
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv()
HUGGINGFACE_TOKEN = os.getenv('HUGGINGFACE_TOKEN', '')
if HUGGINGFACE_TOKEN:
    os.environ['HUGGINGFACE_TOKEN'] = HUGGINGFACE_TOKEN

print("="*70)
print("Downloading Embedding Model")
print("="*70)
print("\nModel: sentence-transformers/all-MiniLM-L6-v2")
print("This may take 2-5 minutes depending on your internet connection...")
print("\n" + "="*70)

try:
    from sentence_transformers import SentenceTransformer
    
    # Download the model
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=False)
    
    print("\n✅ Model downloaded successfully!")
    print("\nTesting the model...")
    
    # Test encoding
    test_embeddings = model.encode(["This is a test sentence"], show_progress_bar=False)
    print(f"✓ Test encoding successful! Shape: {test_embeddings.shape}")
    
    print("\n" + "="*70)
    print("✅ Setup complete! You can now run: python app.py")
    print("="*70)
    
except KeyboardInterrupt:
    print("\n\n⚠️  Download interrupted by user.")
    print("Please run this script again to complete the download.")
    sys.exit(1)
    
except Exception as e:
    print(f"\n\n❌ Error: {e}")
    print("\nPlease check your internet connection and try again.")
    sys.exit(1)
