"""
src/core/model_client.py

The central model client for the Legal AI project.
All model calls in the entire system go through this module.

Design rationale:
- Single point of control for retry logic, logging, and cost tracking
- Model tier constants defined once, referenced everywhere
- Every call returns a ModelResponse dataclass, not a raw API object
  This decouples the rest of the system from Groq's specific response format.
  If we ever switch providers, only this file changes.
"""

import os
import time
import logging
from dataclasses import dataclass
from groq import Groq, RateLimitError, APIStatusError
from dotenv import load_dotenv

# Load .env file from project root automatically on every import.
# This means any script that imports model_client will have the
# API key available regardless of how the terminal was started.
# load_dotenv() is a no-op if .env does not exist — safe to always call.
load_dotenv()


# ── Logging Setup ───────────────────────────────────────────────────────────────
# We use Python's standard logging module, not print statements.
# This means log output can be redirected to files, filtered by severity,
# and formatted consistently across the entire project.
# In production, you would configure handlers to write to a log aggregator.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("legal_ai.model_client")

# ── Model Tier Registry ─────────────────────────────────────────────────────────
# Each tier maps to a specific model with documented characteristics.
# This is the architectural core of the routing system.
# The router (built later) selects a tier based on document length,
# language, and query complexity — then calls this client with that tier.

MODELS = {
    "small": {
        "id": "llama-3.1-8b-instant",
        "context_tokens": 131072,
        "description": "Dense 8B. Low latency. Simple queries, high-resource languages.",
        "cost_per_1m_input": 0.05,
        "cost_per_1m_output": 0.08,
    },
    "large": {
        "id": "llama-3.3-70b-versatile",
        "context_tokens": 131072,
        "description": "Dense 70B. Higher capability. Complex legal reasoning.",
        "cost_per_1m_input": 0.59,
        "cost_per_1m_output": 0.79,
    },
    "moe": {
        "id": "meta-llama/llama-4-scout-17b-16e-instruct",
        "context_tokens": 131072,
        "description": "MoE 17B-16E. Sparse activation. Efficient for mixed workloads.",
        "cost_per_1m_input": 0.11,
        "cost_per_1m_output": 0.34,
    },
}

# ── Response Dataclass ──────────────────────────────────────────────────────────
# We never return raw Groq response objects outside this module.
# Instead, we extract exactly what we need into a typed dataclass.
#
# Why? The Groq SDK's response object structure can change across SDK versions.
# If they rename a field, every file that touches the raw object breaks.
# With this dataclass, only this file needs to change — the rest of the system
# is insulated. This is the "adapter pattern" applied to external API clients.


@dataclass
class ModelResponse:
    text: str  # The model's response text
    model_id: str  # Which model produced this response
    tier: str  # Which tier was used ("small", "large", "moe")
    input_tokens: int  # Tokens consumed by the prompt
    output_tokens: int  # Tokens generated in the response
    total_tokens: int  # Sum of input + output
    latency_seconds: float  # Wall-clock time for the API call
    cost_usd: float  # Estimated cost in USD
    tokens_per_second: float  # Output generation throughput


def _calculate_cost(tier: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate the estimated USD cost of a single API call.

    Cost = (input_tokens / 1_000_000) * input_price
         + (output_tokens / 1_000_000) * output_price

    Prices are per million tokens as published by Groq.
    This calculation will be used by the cost circuit breaker in the router.
    """
    model_config = MODELS[tier]
    input_cost = (input_tokens / 1_000_000) * model_config["cost_per_1m_input"]
    output_cost = (output_tokens / 1_000_000) * model_config["cost_per_1m_output"]
    return input_cost + output_cost


def call(
    tier: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_tokens: int = 512,
    max_retries: int = 3,
) -> ModelResponse:
    """
    Make a single model call and return a structured ModelResponse.

    Parameters
    ----------
    tier : str
        One of "small", "large", "moe". Determines which model is used.
    system_prompt : str
        Sets the model's behavioral context. For legal tasks, this should
        specify the analyst role and output format constraints.
    user_prompt : str
        The actual question or task. Kept separate from system_prompt
        because the router may modify one without changing the other.
    temperature : float
        Sampling temperature. 0.1 is near-deterministic — appropriate
        for legal extraction tasks where consistency matters more than
        creativity. Set higher (0.7+) only for generative tasks.
    max_tokens : int
        Hard cap on output length. Prevents runaway generation that
        would spike costs. Set based on expected response length.
    max_retries : int
        How many times to retry on rate limit before raising.

    Returns
    -------
    ModelResponse
        Fully populated dataclass with text, token counts, cost, latency.

    Raises
    ------
    ValueError
        If tier is not one of the registered model tiers.
    RuntimeError
        If rate limit is hit more than max_retries times.
    RuntimeError
        If a non-retryable API error occurs (bad request, auth failure).
    """
    if tier not in MODELS:
        raise ValueError(
            f"Unknown tier '{tier}'. Must be one of: {list(MODELS.keys())}"
        )

    model_config = MODELS[tier]
    model_id = model_config["id"]
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable is not set.\n"
            "Run: $env:GROQ_API_KEY = 'gsk_...' in PowerShell."
        )

    client = Groq(api_key=api_key)

    logger.info(
        f"Calling tier='{tier}' model='{model_id}' "
        f"temp={temperature} max_tokens={max_tokens}"
    )

    for attempt in range(max_retries + 1):
        try:
            t0 = time.perf_counter()

            raw_response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            latency = time.perf_counter() - t0

            # Extract fields from raw response into our dataclass
            usage = raw_response.usage
            input_tokens = usage.prompt_tokens
            output_tokens = usage.completion_tokens
            total_tokens = usage.total_tokens
            text = raw_response.choices[0].message.content.strip()
            cost = _calculate_cost(tier, input_tokens, output_tokens)
            tps = output_tokens / latency if latency > 0 else 0.0

            logger.info(
                f"Success: {input_tokens} in / {output_tokens} out / "
                f"{latency:.2f}s / ${cost:.6f}"
            )

            return ModelResponse(
                text=text,
                model_id=model_id,
                tier=tier,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                latency_seconds=latency,
                cost_usd=cost,
                tokens_per_second=tps,
            )

        except RateLimitError as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Rate limit hit {max_retries + 1} times on '{model_id}'. "
                    f"Last error: {e}"
                ) from e

            wait = 60 * (2**attempt)
            logger.warning(
                f"Rate limit on '{model_id}'. "
                f"Waiting {wait}s (attempt {attempt + 1}/{max_retries})..."
            )
            time.sleep(wait)

        except APIStatusError as e:
            raise RuntimeError(
                f"Non-retryable API error on '{model_id}': "
                f"{e.status_code} — {e.message}"
            ) from e
