# Compatibility wrapper routing to newly structured backend packages
from schemas.chat import AgentRequest, ShopifyCreds
from services.chat_service import ChatService
from agents.sales_agent import MultiTenantSalesAgent
from agents.cache import get_sales_agent

_chat_service = ChatService()

async def chat_with_ai(data: AgentRequest) -> dict:
    # Routes to ChatService orchestrator
    return await _chat_service.process_chat_request(data, "127.0.0.1")

__all__ = [
    "chat_with_ai",
    "AgentRequest",
    "ShopifyCreds",
    "MultiTenantSalesAgent",
    "get_sales_agent",
]