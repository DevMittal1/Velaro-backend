from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ChatAgent.router import router as chat_router
from logger import log

app = FastAPI(
    title="VelaroAI Backend",
    description="Production-grade, modular sales agent APIs.",
    version="1.0.0",
)

# Register endpoints
app.include_router(chat_router)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error(f"Global exception caught on request {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )

@app.get("/")
async def root_endpoint():
    return {"message": "VelaroAI Backend is running successfully."}
