from fastapi import APIRouter, Depends, HTTPException
from typing import Optional, List
from bson import ObjectId

from db import repo
from api.deps import get_current_workspace_id, get_ingestion_service
from api.schemas import CreateAgentRequest, UpdateAgentRequest, PatchAgentRequest, DeleteItemRequest
from services.ingestion_service import IngestionService

router = APIRouter()

@router.post("/agent/create")
async def create_agent_route(
    data: CreateAgentRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        # Enforce that agent belongs to the authenticated workspace
        if data.store_id != workspace_id:
            raise HTTPException(status_code=403, detail="Cannot create agent for another workspace")

        # Validate KBs belong to authenticated workspace
        if data.knowledge_base_id:
            for kb_id in data.knowledge_base_id:
                kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(kb_id), "workspace_id": ObjectId(workspace_id)})
                if not kb:
                    raise HTTPException(status_code=400, detail=f"Knowledge base {kb_id} not found or access denied")

        agent_id = ingestion_service.create_agent(
            name=data.name,
            store_id=data.store_id,
            chat_prompt=data.chat_prompt,
            knowledge_base_id=data.knowledge_base_id,
            metadata=data.metadata
        )
        return {"status": "ok", "agent_id": agent_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/agents")
async def list_agents(
    limit: Optional[int] = None,
    skip: Optional[int] = None,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        col = repo.collection("storeagents")
        query = {"store_id": ObjectId(workspace_id)}
        total = col.count_documents(query)
        
        if limit is None and skip is None:
            agents = list(col.find(query))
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
        else:
            effective_limit = limit if limit is not None else 10
            effective_skip = skip if skip is not None else 0
            agents = list(col.find(query).skip(effective_skip).limit(effective_limit))
            items = []
            for agent in agents:
                items.append({
                    "id": str(agent["_id"]),
                    "name": agent.get("name", "Unnamed Agent"),
                    "store_id": str(agent.get("store_id", "")),
                    "knowledge_base_id": [str(kb) for kb in agent.get("knowledge_base_id", [])],
                    "chat_prompt": agent.get("chat_prompt", ""),
                    "metadata": agent.get("metadata", {})
                })
            return {
                "items": items,
                "total": total,
                "limit": effective_limit,
                "skip": effective_skip
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/agent/{agent_id}")
async def get_agent_endpoint(
    agent_id: str,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        agent = repo.collection("storeagents").find_one({"_id": ObjectId(agent_id), "store_id": ObjectId(workspace_id)})
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found in your workspace")
        return {
            "id": str(agent["_id"]),
            "name": agent.get("name"),
            "store_id": str(agent.get("store_id")),
            "knowledge_base_id": [str(kb) for kb in agent.get("knowledge_base_id", [])],
            "chat_prompt": agent.get("chat_prompt"),
            "metadata": agent.get("metadata", {})
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/agent/update")
async def update_agent_endpoint(
    data: UpdateAgentRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    agent = repo.collection("storeagents").find_one({"_id": ObjectId(data.id), "store_id": ObjectId(workspace_id)})
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found in your workspace")
    
    if data.knowledge_base_id is not None:
        for kb_id in data.knowledge_base_id:
            kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(kb_id), "workspace_id": ObjectId(workspace_id)})
            if not kb:
                raise HTTPException(status_code=403, detail=f"Knowledge base {kb_id} not found in your workspace")

    success = ingestion_service.update_agent(
        agent_id=data.id,
        name=data.name,
        chat_prompt=data.chat_prompt,
        knowledge_base_id=data.knowledge_base_id,
        metadata=data.metadata
    )
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update agent")
    return {"status": "ok", "message": "Agent updated successfully"}

@router.patch("/agent/{agent_id}")
async def patch_agent(
    agent_id: str,
    data: PatchAgentRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    agent = repo.collection("storeagents").find_one({"_id": ObjectId(agent_id), "store_id": ObjectId(workspace_id)})
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found in your workspace")
    
    update_dict = data.model_dump(exclude_unset=True)
    if not update_dict:
        return {"status": "ok", "message": "No changes requested"}

    if data.knowledge_base_id is not None:
        for kb_id in data.knowledge_base_id:
            kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(kb_id), "workspace_id": ObjectId(workspace_id)})
            if not kb:
                raise HTTPException(status_code=403, detail=f"Knowledge base {kb_id} not found in your workspace")

    success = ingestion_service.update_agent(
        agent_id=agent_id,
        name=data.name,
        chat_prompt=data.chat_prompt,
        knowledge_base_id=data.knowledge_base_id,
        metadata=data.metadata
    )
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update agent")
    return {"status": "ok", "message": "Agent updated successfully"}

@router.post("/agent/delete")
async def delete_agent_route(
    data: DeleteItemRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    agent = repo.collection("storeagents").find_one({"_id": ObjectId(data.id), "store_id": ObjectId(workspace_id)})
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found in your workspace")
    success = ingestion_service.delete_agent(data.id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete agent")
    return {"status": "ok", "message": "Agent deleted successfully"}

@router.delete("/agent/{agent_id}")
async def delete_agent_rest(
    agent_id: str,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    agent = repo.collection("storeagents").find_one({"_id": ObjectId(agent_id), "store_id": ObjectId(workspace_id)})
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found in your workspace")
    success = ingestion_service.delete_agent(agent_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete agent")
    return {"status": "ok", "message": "Agent deleted successfully"}
