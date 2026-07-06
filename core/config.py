import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    LLM_MODEL = os.getenv("LLM_MODEL", "models/gemini-2.5-flash")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
    MAX_HISTORY = int(os.getenv("MAX_HISTORY", "15"))
    MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    MONGO_DB = os.environ.get("MONGO_DB", "dial_ai-dev")
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
    QDRANT_URI = os.environ.get("QDRANT_URI", "http://localhost:6333")
    QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
    QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "knowledge_collection")
    PRODUCT_QDRANT_COLLECTION = os.environ.get("PRODUCT_QDRANT_COLLECTION", "products_hybrid")
    OTEL_EXPORTER_OTLP_HEADERS = os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", "")
    OTEL_PROJECT_NAME = os.environ.get("OTEL_PROJECT_NAME", "velaro")
    OTEL_SPACE_ID = os.environ.get("ARIZE_SPACE_ID", "")
    OTEL_API_KEY = os.environ.get("ARIZE_API_KEY", "")
    # Rate Limiting Configuration
    RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))  # number of requests allowed
    RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))      # window size in seconds (e.g. 60s)
