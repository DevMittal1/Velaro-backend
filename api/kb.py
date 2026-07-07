from fastapi import APIRouter, Depends, HTTPException
from typing import Optional
from bson import ObjectId

from db import repo
from api.deps import get_current_workspace_id, get_ingestion_service
from api.schemas import CreateKBRequest, UpdateKBRequest, PatchKBRequest, DeleteItemRequest, IngestUrlRequest
from services.ingestion_service import IngestionService

router = APIRouter()

@router.post("/kb/create")
async def create_kb(
    data: CreateKBRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        # Enforce that KB is created for the user's workspace only
        if data.workspace_id != workspace_id:
            raise HTTPException(status_code=403, detail="Cannot create knowledge base for another workspace")
            
        kb_id = ingestion_service.create_knowledge_base(data.name, workspace_id)
        return {"status": "ok", "knowledge_base_id": kb_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/knowledge-bases")
async def list_knowledge_bases(
    limit: Optional[int] = None,
    skip: Optional[int] = None,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        col = repo.collection("knowledgebases")
        query = {"workspace_id": ObjectId(workspace_id)}
        total = col.count_documents(query)
        
        if limit is None and skip is None:
            kbs = list(col.find(query))
            result = []
            for kb in kbs:
                result.append({
                    "id": str(kb["_id"]),
                    "name": kb.get("name", "Unnamed KB"),
                    "workspace_id": str(kb.get("workspace_id", ""))
                })
            return result
        else:
            effective_limit = limit if limit is not None else 10
            effective_skip = skip if skip is not None else 0
            kbs = list(col.find(query).skip(effective_skip).limit(effective_limit))
            items = []
            for kb in kbs:
                items.append({
                    "id": str(kb["_id"]),
                    "name": kb.get("name", "Unnamed KB"),
                    "workspace_id": str(kb.get("workspace_id", ""))
                })
            return {
                "items": items,
                "total": total,
                "limit": effective_limit,
                "skip": effective_skip
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/kb/{kb_id}")
async def get_kb_endpoint(
    kb_id: str,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(kb_id), "workspace_id": ObjectId(workspace_id)})
        if not kb:
            raise HTTPException(status_code=404, detail="Knowledge base not found or access denied")
        return {
            "id": str(kb["_id"]),
            "name": kb.get("name"),
            "workspace_id": str(kb.get("workspace_id"))
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/kb/update")
async def update_kb_endpoint(
    data: UpdateKBRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(data.id), "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found in your workspace")
    success = ingestion_service.update_knowledge_base(data.id, data.name)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update knowledge base")
    return {"status": "ok", "message": "Knowledge base updated successfully"}

@router.patch("/kb/{kb_id}")
async def patch_kb(
    kb_id: str,
    data: PatchKBRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(kb_id), "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found in your workspace")
    
    update_dict = data.model_dump(exclude_unset=True)
    if not update_dict:
        return {"status": "ok", "message": "No changes requested"}

    success = ingestion_service.update_knowledge_base(kb_id, data.name)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update knowledge base")
    return {"status": "ok", "message": "Knowledge base updated successfully"}

@router.post("/kb/delete")
async def delete_kb_route(
    data: DeleteItemRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(data.id), "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found in your workspace")
    success = ingestion_service.delete_knowledge_base(data.id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete knowledge base")
    return {"status": "ok", "message": "Knowledge base deleted successfully"}

@router.delete("/kb/{kb_id}")
async def delete_kb_rest(
    kb_id: str,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(kb_id), "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found in your workspace")
    success = ingestion_service.delete_knowledge_base(kb_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete knowledge base")
    return {"status": "ok", "message": "Knowledge base deleted successfully"}

@router.post("/kb/ingest-url")
async def ingest_url_endpoint(
    data: IngestUrlRequest,
    agent_id: Optional[str] = None,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(data.knowledge_base_id), "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found in your workspace")
    
    try:
        content = ingestion_service.scrape_url_text(data.url)
        if not content:
            raise HTTPException(status_code=400, detail="Webpage returned no text content")
            
        doc_id = ingestion_service.create_document(
            knowledge_base_id=data.knowledge_base_id,
            name=data.name,
            doc_type="url",
            content=content
        )
        
        indexed = False
        if agent_id:
            agent = repo.collection("storeagents").find_one({"_id": ObjectId(agent_id), "store_id": ObjectId(workspace_id)})
            if not agent:
                raise HTTPException(status_code=404, detail="Agent not found or access denied")
            indexed = await ingestion_service.index_single_document_qa(doc_id, agent_id)
            
        return {
            "status": "ok",
            "document_id": doc_id,
            "indexed": indexed,
            "message": "URL scraped and document created successfully" + (" and indexed" if indexed else "")
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
