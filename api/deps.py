from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from bson import ObjectId
from db import repo
from services.chat_service import ChatService
from services.ingestion_service import IngestionService

security = HTTPBearer()

def get_current_workspace_id(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    secret_key = credentials.credentials
    keys_col = repo.collection("workspaceskeys")
    key_doc = keys_col.find_one({"key": secret_key, "is_delete": False})
    if not key_doc:
        raise HTTPException(status_code=401, detail="Invalid workspace API key")
    return str(key_doc["workspace_id"])

def get_chat_service() -> ChatService:
    return ChatService()

def get_ingestion_service() -> IngestionService:
    return IngestionService()
