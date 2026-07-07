from fastapi import APIRouter, Request, Depends, HTTPException, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from bson import ObjectId
from datetime import datetime, timezone
import hashlib
import uuid

from db import repo
from schemas.chat import AgentRequest
from services.chat_service import ChatService
from services.ingestion_service import IngestionService
from services.eval_service import EvaluationPipeline

router = APIRouter(prefix="/v1", tags=["Chat"])

# -------------------
# Auth & Security
# -------------------
security = HTTPBearer()

def get_current_workspace_id(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    secret_key = credentials.credentials
    keys_col = repo.collection("workspaceskeys")
    workspace = keys_col.find_one({"key": secret_key.lower(), "is_delete": False})
    if not workspace:
        raise HTTPException(status_code=401, detail="Invalid or expired secret key")
    return str(workspace["workspace_id"])

class SignupRequest(BaseModel):
    name: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

@router.post("/auth/signup")
async def signup(data: SignupRequest, background_tasks: BackgroundTasks):
    try:
        user_col = repo.collection("users")
        existing_user = user_col.find_one({"email": data.email.lower()})
        if existing_user:
            raise HTTPException(status_code=400, detail="Email already registered")
            
        workspace_id = ObjectId()
        pwd_hash = hashlib.sha256(data.password.encode()).hexdigest()
        
        user_col.insert_one({
            "name": data.name,
            "email": data.email.lower(),
            "password_hash": pwd_hash,
            "workspace_id": workspace_id
        })
        
        secret_key = f"sk_live_{uuid.uuid4().hex[:16]}"
        keys_col = repo.collection("workspaceskeys")
        keys_col.insert_one({
            "workspace_id": workspace_id,
            "key": secret_key,
            "is_delete": False
        })
        
        sub_col = repo.collection("subscriptions")
        sub_col.insert_one({
            "workspace_id": workspace_id,
            "chat_token_limit_left": 10000,
            "is_active": True
        })

        # ------------------- Provision Default Assets -------------------
        # 1. Create default Knowledge Base
        kb_col = repo.collection("knowledgebases")
        kb_res = kb_col.insert_one({
            "name": "General Guidelines",
            "workspace_id": workspace_id,
            "created_at": datetime.now(timezone.utc)
        })
        kb_id = kb_res.inserted_id

        # 2. Create default Document
        doc_col = repo.collection("documents")
        doc_col.insert_one({
            "knowledge_base_id": kb_id,
            "name": "shipping-and-returns.txt",
            "type": "policy",
            "content": (
                "VelaroAI Store Shipping and Return Policies:\n"
                "1. Returns are accepted within 15 days of order delivery. Items must be in original condition with tags.\n"
                "2. Standard shipping takes 3-5 business days. Express shipping takes 1-2 business days.\n"
                "3. Free shipping is available for all orders above INR 999.\n"
                "4. Refunds are processed back to the original payment method within 5-7 business days."
            )
        })

        # 3. Create default Agent
        agent_col = repo.collection("storeagents")
        agent_res = agent_col.insert_one({
            "name": "Default Support Agent",
            "store_id": workspace_id,
            "chat_prompt": "You are a helpful customer support assistant for VelaroAI Store. Use the retrieved shipping and return policies to answer user questions.",
            "knowledge_base_id": [kb_id],
            "metadata": {}
        })
        agent_id = agent_res.inserted_id

        # 4. Trigger vector indexing asynchronously in background
        ingestion_service = IngestionService()
        background_tasks.add_task(ingestion_service.index_knowledge_base_qa, str(agent_id))
        
        return {
            "status": "ok",
            "user": {
                "name": data.name,
                "email": data.email.lower(),
                "workspace_id": str(workspace_id),
                "secret_key": secret_key
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/auth/login")
async def login(data: LoginRequest):
    try:
        user_col = repo.collection("users")
        user = user_col.find_one({"email": data.email.lower()})
        if not user:
            raise HTTPException(status_code=400, detail="Invalid email or password")
            
        pwd_hash = hashlib.sha256(data.password.encode()).hexdigest()
        if user["password_hash"] != pwd_hash:
            raise HTTPException(status_code=400, detail="Invalid email or password")
            
        workspace_id = user["workspace_id"]
        keys_col = repo.collection("workspaceskeys")
        key_doc = keys_col.find_one({"workspace_id": workspace_id, "is_delete": False})
        secret_key = key_doc["key"] if key_doc else ""
        
        return {
            "status": "ok",
            "user": {
                "name": user["name"],
                "email": user["email"],
                "workspace_id": str(workspace_id),
                "secret_key": secret_key
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -------------------
# Read / List Endpoints
# -------------------
@router.get("/agents")
async def list_agents(workspace_id: str = Depends(get_current_workspace_id)):
    try:
        col = repo.collection("storeagents")
        agents = list(col.find({"store_id": ObjectId(workspace_id)}))
        result = []
        for agent in agents:
            result.append({
                "id": str(agent["_id"]),
                "name": agent.get("name", "Unnamed Agent"),
                "store_id": str(agent.get("store_id", "")),
                "knowledge_base_id": [str(kb) for kb in agent.get("knowledge_base_id", [])],
                "chat_prompt": agent.get("chat_prompt", ""),
                "metadata": agent.get("metadata", {})
            })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/knowledge-bases")
async def list_knowledge_bases(workspace_id: str = Depends(get_current_workspace_id)):
    try:
        col = repo.collection("knowledgebases")
        kbs = list(col.find({"workspace_id": ObjectId(workspace_id)}))
        result = []
        for kb in kbs:
            result.append({
                "id": str(kb["_id"]),
                "name": kb.get("name", "Unnamed KB"),
                "workspace_id": str(kb.get("workspace_id", ""))
            })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/stores")
async def list_stores_workspaces(workspace_id: str = Depends(get_current_workspace_id)):
    # Locked to the user's authenticated workspace_id
    return [workspace_id]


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

class DeleteItemRequest(BaseModel):
    id: str

class FAQIndexRequest(BaseModel):
    agent_id: str

class CreateKBRequest(BaseModel):
    name: str
    workspace_id: str

class CreateDocumentRequest(BaseModel):
    knowledge_base_id: str
    name: str
    type: str
    content: str

class CreateProductRequest(BaseModel):
    store_id: str
    product_id: int
    title: str
    tags: List[str]
    price: float
    options: Optional[str] = None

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

@router.post("/kb/create")
async def create_kb_endpoint(
    data: CreateKBRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        kb_id = ingestion_service.create_knowledge_base(data.name, data.workspace_id)
        return {"status": "ok", "knowledge_base_id": kb_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/document/create")
async def create_document_endpoint(
    data: CreateDocumentRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        doc_id = ingestion_service.create_document(
            knowledge_base_id=data.knowledge_base_id,
            name=data.name,
            doc_type=data.type,
            content=data.content
        )
        return {"status": "ok", "document_id": doc_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/product/create")
async def create_product_endpoint(
    data: CreateProductRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        product_id = ingestion_service.create_product(
            store_id=data.store_id,
            product_id=data.product_id,
            title=data.title,
            tags=data.tags,
            price=data.price,
            options=data.options
        )
        return {"status": "ok", "product_id": product_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/documents")
async def list_documents(knowledge_base_id: str, workspace_id: str = Depends(get_current_workspace_id)):
    try:
        col = repo.collection("documents")
        docs = list(col.find({"knowledge_base_id": ObjectId(knowledge_base_id)}))
        result = []
        for doc in docs:
            result.append({
                "id": str(doc["_id"]),
                "knowledge_base_id": str(doc["knowledge_base_id"]),
                "name": doc.get("name"),
                "type": doc.get("type"),
                "content": doc.get("content", "")
            })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/products")
async def list_products(workspace_id: str = Depends(get_current_workspace_id)):
    try:
        col = repo.collection("shopifyproducts")
        # Try both ObjectId and string representation to ensure matches
        products = list(col.find({
            "$or": [
                {"store_id": ObjectId(workspace_id)},
                {"store_id": workspace_id}
            ]
        }))
        result = []
        for p in products:
            result.append({
                "product_id": p.get("product_id"),
                "title": p.get("title"),
                "price": p.get("price"),
                "tags": p.get("tags", []),
                "options": p.get("options", "")
            })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/eval/run")
async def run_evaluation_endpoint(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        secret_key = credentials.credentials
        keys_col = repo.collection("workspaceskeys")
        workspace = keys_col.find_one({"key": secret_key.lower(), "is_delete": False})
        if not workspace:
            raise HTTPException(status_code=401, detail="Invalid secret key")
            
        workspace_id = str(workspace["workspace_id"])
        pipeline = EvaluationPipeline()
        result = await pipeline.run_suite(workspace_id, secret_key)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/agent/delete")
async def delete_agent_route(
    data: DeleteItemRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    success = ingestion_service.delete_agent(data.id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete agent")
    return {"status": "ok", "message": "Agent deleted successfully"}

@router.post("/kb/delete")
async def delete_kb_route(
    data: DeleteItemRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    success = ingestion_service.delete_knowledge_base(data.id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete knowledge base")
    return {"status": "ok", "message": "Knowledge base deleted successfully"}

@router.post("/document/delete")
async def delete_document_route(
    data: DeleteItemRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    success = ingestion_service.delete_document(data.id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete document")
    return {"status": "ok", "message": "Document deleted successfully"}

@router.post("/product/delete")
async def delete_product_db_route(
    data: DeleteProductRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    success = ingestion_service.delete_product_db(data.product_id, data.store_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete product from database")
    return {"status": "ok", "message": "Product deleted successfully"}
