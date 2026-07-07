from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from typing import Optional
from bson import ObjectId
import hashlib
import uuid
from datetime import datetime, timezone

from db import repo
from api.deps import get_current_workspace_id, security
from api.schemas import UserSignupRequest, UserLoginRequest

router = APIRouter()

@router.post("/auth/signup")
async def signup(data: UserSignupRequest):
    try:
        users_col = repo.collection("users")
        existing_user = users_col.find_one({"email": data.email})
        if existing_user:
            raise HTTPException(status_code=400, detail="Email already registered")

        workspace_id = ObjectId()
        hashed_password = hashlib.sha256(data.password.encode()).hexdigest()
        
        user_doc = {
            "name": data.name,
            "email": data.email,
            "password": hashed_password,
            "workspace_id": workspace_id,
            "created_at": datetime.now(timezone.utc)
        }
        users_col.insert_one(user_doc)

        secret_key = f"sk_live_{uuid.uuid4().hex[:16]}"
        keys_col = repo.collection("workspaceskeys")
        keys_col.insert_one({
            "workspace_id": workspace_id,
            "key": secret_key,
            "is_delete": False,
            "created_at": datetime.now(timezone.utc)
        })

        # Add a default agent for new workspace
        agents_col = repo.collection("storeagents")
        agents_col.insert_one({
            "name": "Default Support Agent",
            "store_id": workspace_id,
            "chat_prompt": "You are a helpful customer support assistant for VelaroAI Store. Use the retrieved shipping and return policies to answer user questions.",
            "knowledge_base_id": [],
            "metadata": {}
        })

        return {
            "status": "ok",
            "user": {
                "name": data.name,
                "email": data.email,
                "workspace_id": str(workspace_id),
                "secret_key": secret_key
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/auth/login")
async def login(data: UserLoginRequest):
    try:
        users_col = repo.collection("users")
        hashed_password = hashlib.sha256(data.password.encode()).hexdigest()
        user = users_col.find_one({"email": data.email, "password": hashed_password})
        if not user:
            raise HTTPException(status_code=401, detail="Invalid email or password")

        keys_col = repo.collection("workspaceskeys")
        key_doc = keys_col.find_one({"workspace_id": user["workspace_id"], "is_delete": False})
        secret_key = key_doc["key"] if key_doc else None

        return {
            "status": "ok",
            "user": {
                "name": user.get("name"),
                "email": user.get("email"),
                "workspace_id": str(user["workspace_id"]),
                "secret_key": secret_key
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/auth/me")
async def get_current_user(workspace_id: str = Depends(get_current_workspace_id)):
    user = repo.collection("users").find_one({"workspace_id": ObjectId(workspace_id)})
    if not user:
         raise HTTPException(status_code=404, detail="Workspace user not found")
    return {
        "workspace_id": str(workspace_id),
        "name": user.get("name"),
        "email": user.get("email")
    }
