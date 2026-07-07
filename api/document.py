from fastapi import APIRouter, Depends, HTTPException
from typing import Optional
from bson import ObjectId

from db import repo
from api.deps import get_current_workspace_id, get_ingestion_service
from api.schemas import CreateDocumentRequest, UpdateDocumentRequest, PatchDocumentRequest, DeleteItemRequest
from services.ingestion_service import IngestionService

router = APIRouter()

@router.post("/document/create")
async def create_document_endpoint(
    data: CreateDocumentRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        # Validate KB belongs to user workspace
        kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(data.knowledge_base_id), "workspace_id": ObjectId(workspace_id)})
        if not kb:
            raise HTTPException(status_code=403, detail="Not authorized to access this knowledge base")
            
        doc_id = ingestion_service.create_document(
            knowledge_base_id=data.knowledge_base_id,
            name=data.name,
            doc_type=data.type,
            content=data.content
        )
        return {"status": "ok", "document_id": doc_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/documents")
async def list_documents(
    knowledge_base_id: str,
    limit: Optional[int] = None,
    skip: Optional[int] = None,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        kb = repo.collection("knowledgebases").find_one({"_id": ObjectId(knowledge_base_id), "workspace_id": ObjectId(workspace_id)})
        if not kb:
            raise HTTPException(status_code=403, detail="Not authorized to access this knowledge base")
        
        col = repo.collection("documents")
        query = {"knowledge_base_id": ObjectId(knowledge_base_id)}
        total = col.count_documents(query)
        
        if limit is None and skip is None:
            docs = list(col.find(query))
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
        else:
            effective_limit = limit if limit is not None else 10
            effective_skip = skip if skip is not None else 0
            docs = list(col.find(query).skip(effective_skip).limit(effective_limit))
            items = []
            for doc in docs:
                items.append({
                    "id": str(doc["_id"]),
                    "knowledge_base_id": str(doc["knowledge_base_id"]),
                    "name": doc.get("name"),
                    "type": doc.get("type"),
                    "content": doc.get("content", "")
                })
            return {
                "items": items,
                "total": total,
                "limit": effective_limit,
                "skip": effective_skip
            }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/document/{doc_id}")
async def get_document_endpoint(
    doc_id: str,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        doc = repo.collection("documents").find_one({"_id": ObjectId(doc_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        kb = repo.collection("knowledgebases").find_one({"_id": doc["knowledge_base_id"], "workspace_id": ObjectId(workspace_id)})
        if not kb:
            raise HTTPException(status_code=403, detail="Not authorized to access this document")
        return {
            "id": str(doc["_id"]),
            "knowledge_base_id": str(doc["knowledge_base_id"]),
            "name": doc.get("name"),
            "type": doc.get("type"),
            "content": doc.get("content", "")
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/document/update")
async def update_document_endpoint(
    data: UpdateDocumentRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    doc = repo.collection("documents").find_one({"_id": ObjectId(data.id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    kb = repo.collection("knowledgebases").find_one({"_id": doc["knowledge_base_id"], "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=403, detail="Not authorized to update this document")
    
    success = ingestion_service.update_document(
        doc_id=data.id,
        name=data.name,
        doc_type=data.type,
        content=data.content
    )
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update document")
    return {"status": "ok", "message": "Document updated successfully"}

@router.patch("/document/{doc_id}")
async def patch_document(
    doc_id: str,
    data: PatchDocumentRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    doc = repo.collection("documents").find_one({"_id": ObjectId(doc_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    kb = repo.collection("knowledgebases").find_one({"_id": doc["knowledge_base_id"], "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=403, detail="Not authorized to update this document")
    
    update_dict = data.model_dump(exclude_unset=True)
    if not update_dict:
        return {"status": "ok", "message": "No changes requested"}

    success = ingestion_service.update_document(
        doc_id=doc_id,
        name=data.name,
        doc_type=data.type,
        content=data.content
    )
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update document")
    return {"status": "ok", "message": "Document updated successfully"}

@router.post("/document/delete")
async def delete_document_route(
    data: DeleteItemRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    doc = repo.collection("documents").find_one({"_id": ObjectId(data.id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    kb = repo.collection("knowledgebases").find_one({"_id": doc["knowledge_base_id"], "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=403, detail="Not authorized to delete this document")
    success = ingestion_service.delete_document(data.id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete document")
    return {"status": "ok", "message": "Document deleted successfully"}

@router.delete("/document/{doc_id}")
async def delete_document_rest(
    doc_id: str,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    doc = repo.collection("documents").find_one({"_id": ObjectId(doc_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    kb = repo.collection("knowledgebases").find_one({"_id": doc["knowledge_base_id"], "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=403, detail="Not authorized to delete this document")
    success = ingestion_service.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete document")
    return {"status": "ok", "message": "Document deleted successfully"}

@router.post("/document/{doc_id}/index")
async def index_single_document_endpoint(
    doc_id: str,
    agent_id: str,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    doc = repo.collection("documents").find_one({"_id": ObjectId(doc_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    kb = repo.collection("knowledgebases").find_one({"_id": doc["knowledge_base_id"], "workspace_id": ObjectId(workspace_id)})
    if not kb:
        raise HTTPException(status_code=403, detail="Not authorized to access this document")
    
    agent = repo.collection("storeagents").find_one({"_id": ObjectId(agent_id), "store_id": ObjectId(workspace_id)})
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found or access denied")
        
    success = await ingestion_service.index_single_document_qa(doc_id, agent_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to index document QA vectors")
        
    return {"status": "ok", "message": "Document indexed successfully"}
