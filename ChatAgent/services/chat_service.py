from typing import Dict, Any
import asyncio
from fastapi import HTTPException

from ChatAgent.chatschemas import AgentRequest
from ChatAgent.agent_cache import get_sales_agent
from ChatAgent.chatutilities import get_store_id_from_agent, get_store_credentials
from ChatAgent.user_facts_analyzer import process_chat_every_interval
from .session_manager import SessionManager
from .rate_limiter import RateLimiter

class ChatService:
    def __init__(self):
        self.session_manager = SessionManager()
        self.rate_limiter = RateLimiter()

    async def process_chat_request(self, data: AgentRequest, client_ip: str) -> Dict[str, Any]:
        # 1. Check client IP rate limit
        if self.rate_limiter.is_rate_limited(client_ip):
            raise HTTPException(status_code=429, detail="Too many requests from this IP address.")

        # 2. Check secret key rate limit
        if self.rate_limiter.is_rate_limited(data.secret_key):
            raise HTTPException(status_code=429, detail="Too many requests using this secret key.")

        # 3. Validate workspace key & subscription status
        try:
            workspace_id = self.rate_limiter.validate_workspace_and_subscription(data.secret_key)
        except ValueError as e:
            raise HTTPException(status_code=403, detail=str(e))

        # 4. Session updates
        chat_id = self.session_manager.create_or_update_chat(
            agent_id=data.agent_id,
            text=data.text,
            chat_id=data.chat_id,
            user_name=data.user_name,
            user_email=data.user_email,
        )

        # 5. Deduct subscription token
        self.rate_limiter.deduct_chat_limit(workspace_id)

        # 6. Retrieve agent domain credentials & invoke Sales Agent
        store_id = get_store_id_from_agent(data.agent_id)
        shopify_creds = get_store_credentials(store_id) if store_id else None
        sales_agent = get_sales_agent(chat_id, store_id)

        response = await sales_agent.chat_with_ai_supervisor(
            AgentRequest(
                text=data.text,
                agent_id=data.agent_id,
                chat_id=chat_id,
                secret_key=data.secret_key,
                user_name=data.user_name,
                user_email=data.user_email,
                shopify_creds=shopify_creds,
            )
        )

        # 7. Asynchronously save history and analyze facts in background thread
        if data.type == "AIAgent":
            asyncio.create_task(self._async_persist_response(data, response, chat_id))

        return response

    async def _async_persist_response(self, data: AgentRequest, response: Dict[str, Any], chat_id: str):
        try:
            self.session_manager.save_message("user", data.text, chat_id)
            ai_response = (response or {}).get("data", {}).get("ai_response", {}) or {}
            self.session_manager.save_message("ai", ai_response, chat_id)
            process_chat_every_interval(chat_id)
        except Exception as e:
            from logger import log
            log.error(f"Error persisting transcript response: {e}")
