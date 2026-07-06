from fastapi import APIRouter, Request, Depends, HTTPException
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from ChatAgent.chatschemas import AgentRequest
from ChatAgent.services.chat_service import ChatService
from ChatAgent.services.ingestion_service import IngestionService

router = APIRouter(prefix="/v1", tags=["Chat"])

# -------------------
# Request Schemas
# -------------------
class CreateAgentRequest(BaseModel):
    name: str
    store_id: str
    chat_prompt: Optional[str] = None
    knowledge_base_id: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

class StoreRequest(BaseModel):
    store_id: str

class AddProductRequest(BaseModel):
    store_id: str
    product: Any

class DeleteProductRequest(BaseModel):
    store_id: str
    product_id: int

class FAQIndexRequest(BaseModel):
    agent_id: str

# -------------------
# Dependencies
# -------------------
def get_chat_service() -> ChatService:
    return ChatService()

def get_ingestion_service() -> IngestionService:
    return IngestionService()

# -------------------
# Chat Router Endpoints
# -------------------
@router.post("/chat")
async def chat_endpoint(
    request: Request,
    data: AgentRequest,
    chat_service: ChatService = Depends(get_chat_service)
):
    # Retrieve client host IP
    client_ip = request.client.host if request.client else "127.0.0.1"
    response = await chat_service.process_chat_request(data, client_ip)
    return response

# -------------------
# Ingestion Endpoints
# -------------------
@router.post("/agent/create")
async def create_agent_endpoint(
    data: CreateAgentRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        agent_id = ingestion_service.create_agent(
            name=data.name,
            store_id=data.store_id,
            chat_prompt=data.chat_prompt,
            knowledge_base_id=data.knowledge_base_id,
            metadata=data.metadata
        )
        return {"status": "ok", "agent_id": agent_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/products/index")
async def index_products_endpoint(
    data: StoreRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        count = ingestion_service.index_store_products(data.store_id)
        return {"status": "ok", "indexed": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/products/index/add")
async def add_product_endpoint(
    data: AddProductRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    success = ingestion_service.add_single_product(data.product, data.store_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to add product to index")
    return {"status": "ok", "message": "Product added successfully"}

@router.post("/products/index/delete")
async def delete_product_endpoint(
    data: DeleteProductRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    success = ingestion_service.delete_single_product(data.product_id, data.store_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete product from index")
    return {"status": "ok", "message": "Product deleted successfully"}

@router.post("/index/FAQ")
async def index_faq_endpoint(
    data: FAQIndexRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    success = await ingestion_service.index_knowledge_base_qa(data.agent_id)
    if not success:
         raise HTTPException(status_code=400, detail="No QA pairs could be indexed for this agent.")
    return {"status": "ok", "document_id": data.agent_id}
