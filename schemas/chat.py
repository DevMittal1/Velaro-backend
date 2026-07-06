from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from typing_extensions import Literal, TypedDict

class ShopifyCreds(TypedDict):
    access_token: str
    shop_domain: str

class AgentRequest(BaseModel):
    text: str = Field(..., description="User query text")
    agent_id: str = Field(..., description="Tenant ID for the agent")
    chat_id: Optional[str] = Field(None, description="Unique chat session ID")
    secret_key: str = Field(..., description="Secret key for authentication")
    user_name: Optional[str] = Field(None, description="User's name")
    user_email: Optional[str] = Field(None, description="User's email")
    shopify_creds: Optional[ShopifyCreds] = Field(None, description="Shopify client credentials")
    type: Literal["AIAgent", "HumanAgent"] = "AIAgent"

class AgentProductResponse(BaseModel):
    answer: str = Field(..., description="Natural language summary for the user")
    product_ids: List[str] = Field(
        default_factory=list, description="List of product IDs suitable with the query"
    )

class QueryArgs(BaseModel):
    flt: Optional[Union[Dict[str, Any], str]] = None
    limit: int = Field(10, description="Max products to return")
    sort: Optional[Union[Dict[str, int], str]] = None

class RetrievalArgs(BaseModel):
    query: str = Field(
        ..., description="Natural language query to search the product catalog"
    )

class RAGArgs(BaseModel):
    query: str = Field(
        ..., description="Natural language query to search the RAG Document"
    )

class RetrievalState(TypedDict):
    original_query: str
    rewritten_query: str
    retrieved_documents: List[Dict[str, Any]]
    reranked_documents: List[Dict[str, Any]]
    relevant_documents: List[Dict[str, Any]]
    applied_filters: Dict[str, Any]
    retrieval_history: List[Dict[str, Any]]
    iteration_count: int
    retrieval_score: float
    evidence_sufficient: bool
    final_answer: str

class ChunkRelevance(BaseModel):
    chunk_id: str = Field(description="The unique Qdrant ID of the evaluated chunk")
    relevance_score: float = Field(description="Relevance score from 0.0 to 1.0")

class RerankResult(BaseModel):
    scores: List[ChunkRelevance]

class EvaluationResult(BaseModel):
    status: Literal["good", "rewrite", "filter", "expand", "fail"]
    reason: str
    confidence: float
