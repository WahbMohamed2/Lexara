"""
src/api/main.py

FastAPI application — the production interface to the Legal AI system.

This layer does four things that the CLI does not:
1. Exposes the system over HTTP so any client (browser, mobile app,
   another service) can call it without knowing Python exists
2. Validates every incoming request with Pydantic before it touches
   any model code — malformed requests are rejected at the boundary
3. Returns structured JSON responses with full cost and routing metadata
   so callers can make informed decisions about their own budgets
4. Provides a /health endpoint for load balancers and monitoring systems
   to verify the service is alive without consuming model quota

Why FastAPI specifically:
- Automatic request validation via Pydantic type annotations
- Automatic interactive documentation at /docs (we will use this)
- Async-ready but works fine with synchronous model calls for now
- The most widely used Python API framework in production ML systems
"""

import os
import sys
import time
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
))))

from src.core.model_client import call, MODELS
from src.core.router import route, RoutingDecision

# ── Logging ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("legal_ai.api")

# ── App Initialization ───────────────────────────────────────────────────────────
app = FastAPI(
    title="Legal Document AI",
    description=(
        "Multilingual legal document question answering with "
        "automatic model tier routing based on query complexity, "
        "document length, and language cost."
    ),
    version="1.0.0",
)

# ── Request Schema ───────────────────────────────────────────────────────────────
# Pydantic BaseModel does three things simultaneously:
# 1. Defines the expected JSON structure of incoming requests
# 2. Validates and coerces types automatically (string "0.01" → float 0.01)
# 3. Generates the /docs interactive documentation schema
#
# Field() adds metadata: description appears in /docs, ge/le set numeric bounds.
# If a required field is missing or the wrong type, FastAPI returns a 422
# Unprocessable Entity error automatically — before our code runs.

class QueryRequest(BaseModel):
    query: str = Field(
        ...,  # ... means required — no default
        description="The legal question to answer.",
        min_length=5,
        max_length=2000,
    )
    document: str = Field(
        default="",
        description="The legal document text to analyze. Can be empty for general questions.",
        max_length=100000,
    )
    max_cost_usd: float = Field(
        default=0.01,
        description="Cost ceiling in USD. Request proceeds even if exceeded — check within_budget in response.",
        ge=0.000001,  # ge = greater than or equal
        le=1.0,
    )
    max_output_tokens: int = Field(
        default=512,
        description="Maximum tokens in the model response.",
        ge=50,
        le=4096,
    )
    tier_override: str = Field(
        default="",
        description=(
            "Force a specific tier: 'small', 'moe', or 'large'. "
            "Empty string uses automatic routing."
        ),
    )


# ── Response Schema ──────────────────────────────────────────────────────────────
# Every field in the response is documented and typed.
# Callers should use routing_reason and within_budget to make
# decisions about whether to retry with a different tier or budget.

class QueryResponse(BaseModel):
    answer: str
    model_id: str
    tier: str
    detected_language: str
    language_multiplier: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    actual_cost_usd: float
    latency_seconds: float
    routing_reason: str
    within_budget: bool
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    models_available: list
    api_key_configured: bool
    version: str


# ── System Prompt ────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a precise legal document analyst. "
    "Answer questions based only on the provided document text. "
    "Be concise and accurate. "
    "If the answer is not in the document, say so explicitly. "
    "Do not add disclaimers, caveats, or unsolicited advice."
)


# ── Routes ───────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Health check endpoint.

    Returns 200 if the service is running and the API key is configured.
    Load balancers and monitoring systems call this endpoint to verify
    the service is alive before routing traffic to it.
    This endpoint makes zero model API calls — it is always cheap and fast.
    """
    api_key_present = bool(os.environ.get("GROQ_API_KEY", ""))
    return HealthResponse(
        status="healthy" if api_key_present else "degraded",
        models_available=list(MODELS.keys()),
        api_key_configured=api_key_present,
        version="1.0.0",
    )


@app.post("/query", response_model=QueryResponse)
def query_document(request: QueryRequest):
    """
    Answer a legal question about a document.

    The system automatically selects the optimal model tier based on:
    - Document length (longer docs need more capable models)
    - Query complexity (analytical questions need larger models)
    - Detected language (non-English queries incur token multipliers)

    Use tier_override to force a specific tier for benchmarking.
    """
    logger.info(
        f"Incoming query: lang=auto "
        f"doc_len={len(request.document)} chars "
        f"max_cost=${request.max_cost_usd}"
    )

    # ── Routing ──────────────────────────────────────────────────────────────────
    if request.tier_override and request.tier_override in MODELS:
        # Caller forced a specific tier — still run the router for metadata
        # but override the tier selection
        decision: RoutingDecision = route(
            query=request.query,
            document=request.document,
            max_cost_usd=request.max_cost_usd,
            max_output_tokens=request.max_output_tokens,
        )
        selected_tier  = request.tier_override
        routing_reason = f"Manual override to '{request.tier_override}'. " \
                         f"Auto would have selected '{decision.tier}'."
    elif request.tier_override and request.tier_override not in MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid tier_override '{request.tier_override}'. "
                   f"Must be one of: {list(MODELS.keys())}",
        )
    else:
        decision: RoutingDecision = route(
            query=request.query,
            document=request.document,
            max_cost_usd=request.max_cost_usd,
            max_output_tokens=request.max_output_tokens,
        )
        selected_tier  = decision.tier
        routing_reason = decision.routing_reason

    # ── Model Call ───────────────────────────────────────────────────────────────
    user_prompt = request.query
    if request.document:
        user_prompt = f"Document:\n{request.document}\n\nQuestion: {request.query}"

    try:
        response = call(
            tier=selected_tier,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=request.max_output_tokens,
        )
    except RuntimeError as e:
        # Model call failed after retries — return 503 Service Unavailable
        logger.error(f"Model call failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"Model call failed: {str(e)}",
        )

    # ── Response Assembly ────────────────────────────────────────────────────────
    return QueryResponse(
        answer=response.text,
        model_id=response.model_id,
        tier=response.tier,
        detected_language=decision.detected_language,
        language_multiplier=decision.language_multiplier,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        estimated_cost_usd=decision.estimated_cost_usd,
        actual_cost_usd=response.cost_usd,
        latency_seconds=response.latency_seconds,
        routing_reason=routing_reason,
        within_budget=decision.within_budget,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )


@app.get("/models")
def list_models():
    """
    List all available model tiers and their specifications.
    Useful for clients that want to make informed tier_override decisions.
    """
    return {
        "tiers": {
            tier: {
                "model_id": config["id"],
                "context_tokens": config["context_tokens"],
                "description": config["description"],
                "cost_per_1m_input": config["cost_per_1m_input"],
                "cost_per_1m_output": config["cost_per_1m_output"],
            }
            for tier, config in MODELS.items()
        }
    }