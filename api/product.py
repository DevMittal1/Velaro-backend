from fastapi import APIRouter, Depends, HTTPException
from typing import Optional, List
from bson import ObjectId

from db import repo
from api.deps import get_current_workspace_id, get_ingestion_service
from api.schemas import CreateProductRequest, UpdateProductRequest, PatchProductRequest, DeleteProductRequest, StoreRequest, AddProductRequest
from services.ingestion_service import IngestionService

router = APIRouter()

@router.post("/product/create")
async def create_product_endpoint(
    data: CreateProductRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    try:
        if data.store_id != workspace_id:
            raise HTTPException(status_code=403, detail="Cannot create product for another workspace")

        # Parse tags
        tags_list = data.tags
        
        product_id_str = ingestion_service.create_product(
            product_id=data.product_id,
            store_id=data.store_id,
            title=data.title,
            tags=tags_list,
            price=data.price,
            options=data.options
        )
        return {"status": "ok", "message": "Product inserted into catalog database"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/products")
async def list_products(
    limit: Optional[int] = None,
    skip: Optional[int] = None,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        col = repo.collection("shopifyproducts")
        query = {
            "$or": [
                {"store_id": ObjectId(workspace_id)},
                {"store_id": workspace_id}
            ]
        }
        total = col.count_documents(query)
        
        if limit is None and skip is None:
            products = list(col.find(query))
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
        else:
            effective_limit = limit if limit is not None else 10
            effective_skip = skip if skip is not None else 0
            products = list(col.find(query).skip(effective_skip).limit(effective_limit))
            items = []
            for p in products:
                items.append({
                    "product_id": p.get("product_id"),
                    "title": p.get("title"),
                    "price": p.get("price"),
                    "tags": p.get("tags", []),
                    "options": p.get("options", "")
                })
            return {
                "items": items,
                "total": total,
                "limit": effective_limit,
                "skip": effective_skip
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/product/{product_id}")
async def get_product_endpoint(
    product_id: int,
    workspace_id: str = Depends(get_current_workspace_id)
):
    try:
        col = repo.collection("shopifyproducts")
        p = col.find_one({
            "product_id": product_id,
            "$or": [
                {"store_id": ObjectId(workspace_id)},
                {"store_id": workspace_id}
            ]
        })
        if not p:
            raise HTTPException(status_code=404, detail="Product not found or access denied")
        return {
            "product_id": p.get("product_id"),
            "title": p.get("title"),
            "price": p.get("price"),
            "tags": p.get("tags", []),
            "options": p.get("options", "")
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/product/update")
async def update_product_endpoint(
    data: UpdateProductRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    product = repo.collection("shopifyproducts").find_one({
        "product_id": data.product_id,
        "$or": [
            {"store_id": ObjectId(workspace_id)},
            {"store_id": workspace_id}
        ]
    })
    if not product:
        raise HTTPException(status_code=404, detail="Product not found in your workspace")
    success = ingestion_service.update_product_db(
        product_id=data.product_id,
        store_id=workspace_id,
        title=data.title,
        tags=data.tags,
        price=data.price,
        options=data.options
    )
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update product")
    return {"status": "ok", "message": "Product updated successfully"}

@router.patch("/product/{product_id}")
async def patch_product(
    product_id: int,
    data: PatchProductRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    product = repo.collection("shopifyproducts").find_one({
        "product_id": product_id,
        "$or": [
            {"store_id": ObjectId(workspace_id)},
            {"store_id": workspace_id}
        ]
    })
    if not product:
        raise HTTPException(status_code=404, detail="Product not found in your workspace")
    
    update_dict = data.model_dump(exclude_unset=True)
    if not update_dict:
        return {"status": "ok", "message": "No changes requested"}

    tags_list = None
    if data.tags is not None:
        if isinstance(data.tags, str):
            tags_list = [t.strip() for t in data.tags.split(",") if t.strip()]
        else:
            tags_list = data.tags

    success = ingestion_service.update_product_db(
        product_id=product_id,
        store_id=workspace_id,
        title=data.title,
        tags=tags_list,
        price=data.price,
        options=data.options
    )
    if not success:
        raise HTTPException(status_code=400, detail="Failed to update product")
    return {"status": "ok", "message": "Product updated successfully"}

@router.post("/product/delete")
async def delete_product_db_route(
    data: DeleteProductRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    if data.store_id != workspace_id:
        raise HTTPException(status_code=403, detail="Not authorized to delete this product")
    product = repo.collection("shopifyproducts").find_one({
        "product_id": data.product_id,
        "$or": [
            {"store_id": ObjectId(workspace_id)},
            {"store_id": workspace_id}
        ]
    })
    if not product:
        raise HTTPException(status_code=404, detail="Product not found in your workspace")
    success = ingestion_service.delete_product_db(data.product_id, workspace_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete product")
    return {"status": "ok", "message": "Product deleted successfully"}

@router.delete("/product/{product_id}")
async def delete_product_rest(
    product_id: int,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    product = repo.collection("shopifyproducts").find_one({
        "product_id": product_id,
        "$or": [
            {"store_id": ObjectId(workspace_id)},
            {"store_id": workspace_id}
        ]
    })
    if not product:
        raise HTTPException(status_code=404, detail="Product not found in your workspace")
    success = ingestion_service.delete_product_db(product_id, workspace_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete product")
    return {"status": "ok", "message": "Product deleted successfully"}

@router.post("/products/index")
async def index_products_endpoint(
    data: StoreRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    if data.store_id != workspace_id:
        raise HTTPException(status_code=403, detail="Cannot index products for another workspace")
    indexed = ingestion_service.index_store_products(data.store_id)
    return {"status": "ok", "indexed_count": indexed}

@router.post("/products/index/add")
async def add_product_index_endpoint(
    data: AddProductRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    if data.store_id != workspace_id:
        raise HTTPException(status_code=403, detail="Cannot index products for another workspace")
    success = ingestion_service.add_single_product(data.product, data.store_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to add product to index")
    return {"status": "ok", "message": "Product added to vector index"}

@router.post("/products/index/delete")
async def delete_product_index_endpoint(
    data: DeleteProductRequest,
    workspace_id: str = Depends(get_current_workspace_id),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
):
    if data.store_id != workspace_id:
         raise HTTPException(status_code=403, detail="Cannot delete indexed products for another workspace")
    success = ingestion_service.delete_indexed_product(data.product_id, data.store_id)
    if not success:
         raise HTTPException(status_code=400, detail="Failed to delete product from vector index")
    return {"status": "ok", "message": "Product deleted from vector index"}
