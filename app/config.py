import os
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Load project env files from the repo root or DATA directory.
for dotenv_path in (
    os.path.join(BASE_DIR, '.env'),
    os.path.join(BASE_DIR, 'DATA', '.env'),
):
    load_dotenv(dotenv_path, override=False)

class Settings:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")
    GROQ_MODEL = "llama-3.3-70b-versatile"
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_CLUSTER_ENDPOINT = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_URL = os.getenv("QDRANT_URL") or QDRANT_CLUSTER_ENDPOINT
    QDRANT_PREFIX = os.getenv("QDRANT_PREFIX") or os.getenv("QDRANT_API_PREFIX")
    QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION") or QDRANT_COLLECTION_NAME or "enterprise_rag"
    DISABLE_LOGFIRE = os.getenv("DISABLE_LOGFIRE", "0").lower() in ("1", "true", "yes")

settings = Settings()