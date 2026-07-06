from arize.otel import register  
from openinference.instrumentation.langchain import LangChainInstrumentor
from core.config import Config

tp = register(
    project_name=Config.OTEL_PROJECT_NAME,
    api_key=Config.OTEL_API_KEY,
    space_id=Config.OTEL_SPACE_ID
)
LangChainInstrumentor().instrument(tracer_provider=tp)