from fastapi import APIRouter
from api.auth import router as auth_router
from api.agent import router as agent_router
from api.kb import router as kb_router
from api.document import router as document_router
from api.product import router as product_router
from api.chat import router as chat_router
from api.eval import router as eval_router

router = APIRouter(prefix="/v1")

router.include_router(auth_router)
router.include_router(agent_router)
router.include_router(kb_router)
router.include_router(document_router)
router.include_router(product_router)
router.include_router(chat_router)
router.include_router(eval_router)
