from pydantic import BaseModel, Field
from typing import List, Optional
from typing_extensions import Literal

class ShopifySupervisorRouter(BaseModel):
    """Classify and route queries for Shopify workflow."""
    classification: Literal["orderagent", "recommendation_agent", "humanagent", "general", "rag_agent"] = Field(
        description="Route query to orderagent, recommendation_agent, or HumanAgent. General/casual conversations default to general."
    )
    general: Optional[str] = Field(
        default=None,
        description="Answer/description for general queries that don't match any specific agent.",
    )
