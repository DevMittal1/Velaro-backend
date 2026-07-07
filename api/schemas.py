from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Union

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

class UpdateAgentRequest(BaseModel):
    id: str
    name: Optional[str] = None
    chat_prompt: Optional[str] = None
    knowledge_base_id: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

class UpdateKBRequest(BaseModel):
    id: str
    name: str

class UpdateDocumentRequest(BaseModel):
    id: str
    name: Optional[str] = None
    type: Optional[str] = None
    content: Optional[str] = None

class UpdateProductRequest(BaseModel):
    product_id: int
    title: Optional[str] = None
    price: Optional[float] = None
    tags: Optional[List[str]] = None
    options: Optional[str] = None

class PatchAgentRequest(BaseModel):
    name: Optional[str] = None
    chat_prompt: Optional[str] = None
    knowledge_base_id: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

class PatchKBRequest(BaseModel):
    name: Optional[str] = None

class PatchDocumentRequest(BaseModel):
    name: Optional[str] = None
    type: Optional[str] = None
    content: Optional[str] = None

class PatchProductRequest(BaseModel):
    title: Optional[str] = None
    tags: Optional[Union[List[str], str]] = None
    price: Optional[float] = None
    options: Optional[str] = None

class IngestUrlRequest(BaseModel):
    knowledge_base_id: str
    url: str
    name: str

class UserSignupRequest(BaseModel):
    name: str
    email: str
    password: str

class UserLoginRequest(BaseModel):
    email: str
    password: str
