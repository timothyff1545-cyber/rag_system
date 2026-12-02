
import os
from dotenv import load_dotenv

load_dotenv()

GENAI_API_KEY = os.getenv("GENAI_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHROMA_PATH = "./chroma_db"

COLLECTION_NAME = "pdf_documents"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

TOP_K = 4
