from fastapi import APIRouter, Depends, Request
from schemas.chat import AgentRequest
from api.deps import get_chat_service
from services.chat_service import ChatService

router = APIRouter()

@router.post("/chat")
async def chat_endpoint(
    request: Request,
    data: AgentRequest,
    chat_service: ChatService = Depends(get_chat_service)
):
    client_ip = request.client.host if request.client else "127.0.0.1"
    response = await chat_service.process_chat_request(data, client_ip)
    return response
