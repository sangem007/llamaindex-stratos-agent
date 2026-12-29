from datetime import datetime
import os
import warnings

from dotenv import load_dotenv

# Load .env BEFORE initializing OpenTelemetry
load_dotenv(override=True)

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

resource = Resource.create(
    {"service.name": os.getenv("OTEL_SERVICE_NAME", "llamaindex-cloud-agent")}
)
tracer_provider = TracerProvider(resource=resource)
tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(tracer_provider)

LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)

from llama_cloud import AsyncLlamaCloud
from llama_index.core import Settings
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI

warnings.filterwarnings(
    "ignore", message="Skipping serialization of known unserializable key: memory"
)


def get_current_time() -> str:
    """Returns the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate_math(expression: str) -> str:
    """Evaluates a basic arithmetic expression (e.g., '25 * 4 + 10')."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Invalid expression."
    try:
        return str(eval(expression, {"__builtins__": None}, {}))
    except Exception as e:
        return f"Calculation error: {e}"


def create_cloud_rag_tool(api_key: str, index_id: str):
    """Creates an async RAG search tool backed by your managed LlamaCloud v2 Index."""
    client = AsyncLlamaCloud(api_key=api_key)

    async def search_cloud_docs(query: str) -> str:
        """Searches online documents stored in the managed LlamaCloud knowledge base."""
        response = await client.retrieval.retrieve(
            index_id=index_id,
            query=query,
            top_k=5,
        )
        results = getattr(response, "results", None) or []
        chunks = [
            getattr(item, "content", None) or getattr(item, "text", "")
            for item in results
            if getattr(item, "content", None) or getattr(item, "text", None)
        ]
        if not chunks:
            return "No relevant information found in the LlamaCloud documents."
        return "\n\n---\n\n".join(chunks)

    return search_cloud_docs


api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
Settings.llm = GoogleGenAI(model="gemini-3.5-flash-lite", api_key=api_key)
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001", api_key=api_key
)

tools = [get_current_time, calculate_math]
cloud_key = os.getenv("LLAMA_CLOUD_API_KEY")
cloud_index_id = os.getenv("LLAMA_CLOUD_INDEX_ID")
if cloud_key and cloud_index_id:
    tools.append(create_cloud_rag_tool(cloud_key, cloud_index_id))

agent = FunctionAgent(
    tools=tools,
    llm=Settings.llm,
    system_prompt=(
        "You are a helpful hybrid AI assistant. "
        "1) Use 'search_cloud_docs' whenever the user asks about uploaded documents or company knowledge. "
        "2) Answer general knowledge questions directly using your own knowledge. "
        "3) Use 'get_current_time' or 'calculate_math' when relevant."
    ),
)
