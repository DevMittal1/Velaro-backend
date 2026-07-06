# Compatibility wrapper routing to ChatAgent service classes
from ChatAgent.chatschemas import AgentRequest, ShopifyCreds
from ChatAgent.services.chat_service import ChatService
from ChatAgent.coreagent import MultiTenantSalesAgent
from ChatAgent.agent_cache import get_sales_agent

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