from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from typing_extensions import Literal, TypedDict

class ShopifyCreds(TypedDict):
    access_token: str
    shop_domain: str

class AgentRequest(BaseModel):
    text: str = Field(..., description="User query text")
    agent_id: str = Field(..., description="Tenant ID for the agent")
    chat_id: str = Field(..., description="Unique chat session ID")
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
