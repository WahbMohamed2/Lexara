"""
src/core/analyzer.py

The LegalAnalyzer — the main pipeline class that connects the router
to the model client into a single end-to-end operation.

This is the class that the rest of the system (API, evaluation, CLI)
will interact with. Neither the router nor the model client are called
directly by anything outside this module.

Flow for every request:
  1. Router examines the query + document → picks tier + estimates cost
  2. Cost guard checks against caller's budget ceiling
  3. Model client calls the selected tier with a legal-domain system prompt
  4. Response is returned as an AnalysisResult with full audit trail

This separation of concerns means:
  - You can swap the router logic without touching model calls
  - You can swap model providers without touching routing logic
  - Every result carries the full audit trail for debugging and logging
"""

import os
import sys
import logging
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
))))

from src.core.router import route, RoutingDecision
from src.core.model_client import call, ModelResponse

logger = logging.getLogger("legal_ai.analyzer")

# ── System Prompt ───────────────────────────────────────────────────────────────
# This is the behavioral contract we set for the model on every call.
# It does four things:
#   1. Sets the role (legal analyst, not general assistant)
#   2. Constrains output format (structured, no filler)
#   3. Sets the grounding rule (only use the provided document)
#   4. Sets the uncertainty rule (say so if the answer is not in the doc)
#
# Why grounding matters: without it, the model will answer from its
# training data when the document does not contain the answer.
# For legal work, a confident answer drawn from training data instead
# of the actual contract is a hallucination — potentially a serious one.

LEGAL_SYSTEM_PROMPT = """You are a precise legal document analyst.

Rules you must follow:
1. Answer ONLY based on the document provided. Do not use outside knowledge.
2. If the answer is not present in the document, say exactly:
   "This information is not present in the provided document."
3. Be concise. No preamble, no filler phrases, no disclaimers.
4. When extracting clauses, quote the relevant text directly.
5. Structure your answer clearly using numbered points when listing items."""


@dataclass
class AnalysisResult:
    """
    The complete output of one end-to-end analysis request.

    Contains both the model's answer AND the full audit trail:
    routing decision, cost, latency, token counts.

    This design means every result is self-documenting — you can log
    a single AnalysisResult object and reconstruct exactly what happened,
    why it cost what it cost, and which model produced the answer.
    """
    # The actual answer
    answer: str

    # Routing audit trail
    tier_used: str
    model_id: str
    routing_reason: str
    detected_language: str
    language_multiplier: float
    complexity: str

    # Cost and performance metrics
    input_tokens: int
    output_tokens: int
    total_tokens: int
    actual_cost_usd: float
    latency_seconds: float
    tokens_per_second: float

    # Budget tracking
    estimated_cost_usd: float
    within_budget: bool

    def summary(self) -> str:
        """Return a human-readable one-line summary for logging."""
        return (
            f"tier={self.tier_used!r} lang={self.detected_language!r} "
            f"tokens={self.input_tokens}in/{self.output_tokens}out "
            f"cost=${self.actual_cost_usd:.6f} "
            f"latency={self.latency_seconds:.2f}s"
        )


class LegalAnalyzer:
    """
    End-to-end legal document analysis pipeline.

    Usage:
        analyzer = LegalAnalyzer()
        result = analyzer.analyze(
            query="What are the termination conditions?",
            document="...contract text...",
        )
        print(result.answer)
        print(result.summary())
    """

    def __init__(
        self,
        default_max_cost_usd: float = 0.01,
        default_max_output_tokens: int = 512,
    ):
        """
        Parameters
        ----------
        default_max_cost_usd : float
            Default budget ceiling per request. Can be overridden per call.
            $0.01 is generous for legal Q&A — most calls cost under $0.001.
        default_max_output_tokens : int
            Default output token cap. 512 is sufficient for most legal
            clause extractions. Increase for summarization tasks.
        """
        self.default_max_cost_usd      = default_max_cost_usd
        self.default_max_output_tokens = default_max_output_tokens
        logger.info(
            f"LegalAnalyzer initialized. "
            f"default_budget=${default_max_cost_usd} "
            f"default_max_output={default_max_output_tokens} tokens"
        )

    def analyze(
        self,
        query: str,
        document: str = "",
        max_cost_usd: float = None,
        max_output_tokens: int = None,
        force_tier: str = None,
    ) -> AnalysisResult:
        """
        Analyze a legal query against a document.

        Parameters
        ----------
        query : str
            The question to answer about the document.
        document : str
            The legal document text. If empty, the model answers from
            its training knowledge — useful for general legal definitions
            but risky for specific contract questions.
        max_cost_usd : float, optional
            Per-request budget ceiling. Overrides the instance default.
        max_output_tokens : int, optional
            Per-request output token cap. Overrides the instance default.
        force_tier : str, optional
            Override the router and force a specific tier.
            One of "small", "large", "moe".
            Use only for testing — bypasses all routing logic.

        Returns
        -------
        AnalysisResult
            Full result with answer and complete audit trail.

        Raises
        ------
        ValueError
            If force_tier is not a valid tier name.
        RuntimeError
            If the model call fails after all retries.
        """
        budget     = max_cost_usd      or self.default_max_cost_usd
        max_tokens = max_output_tokens or self.default_max_output_tokens

        # ── Step 1: Route the request ───────────────────────────────────────────
        routing: RoutingDecision = route(
            query=query,
            document=document,
            max_cost_usd=budget,
            max_output_tokens=max_tokens,
        )

        # ── Step 2: Apply force_tier override if set ────────────────────────────
        # force_tier bypasses the router's tier selection but keeps all
        # other routing metadata (language, cost estimate, etc.) intact.
        tier = force_tier if force_tier else routing.tier

        if force_tier:
            logger.info(f"force_tier={force_tier!r} overrides router tier={routing.tier!r}")

        # ── Step 3: Build the user prompt ───────────────────────────────────────
        # We structure the prompt to make the grounding rule easy to follow.
        # The document is clearly delimited so the model knows exactly
        # what text it is allowed to reference.
        if document:
            user_prompt = (
                f"DOCUMENT:\n"
                f"---\n"
                f"{document}\n"
                f"---\n\n"
                f"QUESTION: {query}"
            )
        else:
            user_prompt = f"QUESTION: {query}"

        # ── Step 4: Call the model ──────────────────────────────────────────────
        logger.info(f"Calling model tier={tier!r} for query: {query[:80]}...")

        model_response: ModelResponse = call(
            tier=tier,
            system_prompt=LEGAL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=max_tokens,
        )

        # ── Step 5: Assemble the result ─────────────────────────────────────────
        result = AnalysisResult(
            answer=model_response.text,
            tier_used=tier,
            model_id=model_response.model_id,
            routing_reason=routing.routing_reason,
            detected_language=routing.detected_language,
            language_multiplier=routing.language_multiplier,
            complexity=routing.complexity,
            input_tokens=model_response.input_tokens,
            output_tokens=model_response.output_tokens,
            total_tokens=model_response.total_tokens,
            actual_cost_usd=model_response.cost_usd,
            latency_seconds=model_response.latency_seconds,
            tokens_per_second=model_response.tokens_per_second,
            estimated_cost_usd=routing.estimated_cost_usd,
            within_budget=routing.within_budget,
        )

        logger.info(f"Analysis complete. {result.summary()}")
        return result