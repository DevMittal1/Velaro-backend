from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from api.deps import get_current_workspace_id, security
from services.eval_service import EvaluationPipeline

router = APIRouter()

@router.post("/eval/run")
async def run_evaluation_endpoint(
    workspace_id: str = Depends(get_current_workspace_id),
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        secret_key = credentials.credentials
        pipeline = EvaluationPipeline()
        result = await pipeline.run_suite(workspace_id, secret_key)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
