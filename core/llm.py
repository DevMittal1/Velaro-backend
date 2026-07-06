from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from core.config import Config
from schemas.supervisor import ShopifySupervisorRouter
from schemas.chat import AgentProductResponse

class LLM_UTILS:
    _embeddings = None
    _qdrant = None
    _llm = None
    _sales_llm_router = None
    _shopify_supervisor_router = None

    @classmethod
    def get_embeddings(cls):
        if cls._embeddings is None:
            cls._embeddings = GoogleGenerativeAIEmbeddings(
                model=Config.EMBED_MODEL,
                google_api_key=Config.GOOGLE_API_KEY,
            )
        return cls._embeddings

    @classmethod
    def get_qdrant(cls):
        if cls._qdrant is None:
            cls._qdrant = QdrantClient(
                url=Config.QDRANT_URI,
                api_key=Config.QDRANT_API_KEY or None
            )
        return cls._qdrant

    @classmethod
    def get_llm(cls):
        if cls._llm is None:
            cls._llm = ChatGoogleGenerativeAI(
                model=Config.LLM_MODEL,
                google_api_key=Config.GOOGLE_API_KEY,
                temperature=0.0,
            )
        return cls._llm

    @classmethod
    def get_sales_llm_router(cls):
        if cls._sales_llm_router is None:
            cls._sales_llm_router = cls.get_llm().with_structured_output(
                AgentProductResponse
            )
        return cls._sales_llm_router

    @classmethod
    def get_shopify_supervisor_router(cls):
        if cls._shopify_supervisor_router is None:
            cls._shopify_supervisor_router = cls.get_llm().with_structured_output(
                ShopifySupervisorRouter
            )
        return cls._shopify_supervisor_router
