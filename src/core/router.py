"""
src/core/router.py

The request router — the decision-making brain of the system.

Every incoming request passes through this module before touching any model.
The router answers one question: given this query and document, which model
tier should handle it, and what will it cost?

Routing logic (in order of priority):
  1. Estimate token count of the full request
  2. Detect the language and apply the token multiplier
  3. Classify query complexity (simple lookup vs complex reasoning)
  4. Select the cheapest tier that satisfies all constraints
  5. Check the cost against the caller's budget ceiling
  6. Return a RoutingDecision with full audit trail

This module has zero API calls — it is pure local computation.
Fast, free, and runs before any money is spent.
"""

import os
import sys
import logging
from dataclasses import dataclass
from langdetect import detect, LangDetectException
import tiktoken

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.core.model_client import MODELS

logger = logging.getLogger("legal_ai.router")

# ── Language Tax Table ──────────────────────────────────────────────────────────
# These multipliers come directly from our tokenizer_audit.py measurements.
# They represent how many MORE tokens Llama uses for each language
# relative to English on legal domain text.
#
# Format: ISO 639-1 language code → Llama token multiplier vs English
#
# We use Llama multipliers (not tiktoken) because Groq bills by Llama tokens.
# Using tiktoken multipliers here would cause systematic cost overestimation.
#
# Languages not in this table default to 2.0× (conservative estimate).
# This is intentionally high — it is better to overestimate cost and
# route to a cheaper tier than to underestimate and bust the budget.

LANGUAGE_MULTIPLIERS = {
    "en": 1.00,  # English   — baseline
    "sw": 2.13,  # Swahili   — measured
    "ar": 1.87,  # Arabic    — measured
    "hi": 2.57,  # Hindi     — measured
    "fr": 1.10,  # French    — estimated (Latin script, high resource)
    "de": 1.10,  # German    — estimated (Latin script, high resource)
    "zh": 3.50,  # Chinese   — estimated (logographic, very token-heavy)
    "ja": 3.50,  # Japanese  — estimated (mixed scripts)
    "ko": 3.00,  # Korean    — estimated (Hangul script)
    "ru": 2.00,  # Russian   — estimated (Cyrillic script)
    "ur": 2.80,  # Urdu      — estimated (Arabic script + Nastaliq)
}

# ── Query Complexity Keywords ───────────────────────────────────────────────────
# We classify query complexity by looking for keywords that signal
# multi-step legal reasoning vs simple factual lookup.
#
# Simple queries: "what is", "define", "list", "when does" —
#   these can be answered by pattern-matching against the document.
#   The small 8B model handles these correctly.
#
# Complex queries: "compare", "analyze", "what are the implications",
#   "is this enforceable", "conflicts with" —
#   these require the model to reason across multiple clauses,
#   apply legal principles, or make judgments. Needs the large tier.

COMPLEX_KEYWORDS = {
    # Analytical tasks
    "analyze",
    "analyse",
    "compare",
    "contrast",
    "evaluate",
    "assess",
    "examine",
    "review",
    "explain",
    "describe",
    # Legal reasoning
    "implications",
    "enforceable",
    "conflict",
    "conflicts",
    "inconsistent",
    "argue",
    "argument",
    "validity",
    "valid",
    "interpretation",
    "interpret",
    "ambiguous",
    "ambiguity",
    "recommend",
    "recommendation",
    "strategy",
    "risk",
    "risks",
    "liable",
    "liability",
    "breach",
    "damages",
    "remedy",
    # Obligation and condition questions
    "obligations",
    "obligation",
    "requirements",
    "requirement",
    "responsibilities",
    "responsibility",
    "conditions",
    "condition",
    "rights",
    "entitle",
    "entitled",
    "permitted",
    "prohibited",
    "must",
    "shall",
    "required",
    "allowed",
    "restricted",
    # Consequence questions
    "happens",
    "occur",
    "result",
    "effect",
    "consequences",
}
# ── Document Length Thresholds ──────────────────────────────────────────────────
# These thresholds determine when to escalate to a more capable tier
# based on document length alone, regardless of query complexity.
#
# Why document length matters:
# - Short docs (<500 tokens): any tier works fine
# - Medium docs (500-3000 tokens): small model may lose context
# - Long docs (>3000 tokens): large model needed for coherent reasoning
#   across many clauses; the small model's attention degrades

SHORT_DOC_THRESHOLD = 500  # tokens — use small tier
MEDIUM_DOC_THRESHOLD = 3000  # tokens — use large tier


@dataclass
class RoutingDecision:
    """
    The complete output of the router for a single request.

    Every field here is an audit trail entry — you can log this object
    and reconstruct exactly why the router made its decision.
    This is essential for debugging production routing errors.
    """

    tier: str  # "small", "large", or "moe"
    model_id: str  # The actual model string sent to Groq
    detected_language: str  # ISO 639-1 code ("en", "hi", etc.)
    language_multiplier: float  # Token cost multiplier for this language
    estimated_input_tokens: int  # Raw tiktoken count of the full prompt
    adjusted_token_estimate: int  # After applying language multiplier
    estimated_cost_usd: float  # Projected cost of this request
    complexity: str  # "simple" or "complex"
    doc_length_tokens: int  # Token count of the document alone
    routing_reason: str  # Human-readable explanation of the decision
    within_budget: bool  # Whether cost is under the caller's ceiling


# ── Tokenizer Instance ──────────────────────────────────────────────────────────
# We instantiate tiktoken once at module load time, not on every call.
# Instantiation reads a ~1MB vocabulary file from disk — doing this
# per-request would add ~50ms of unnecessary I/O latency.
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    """Count tokens using the module-level tiktoken instance."""
    return len(_TOKENIZER.encode(text))


def _detect_language(text: str) -> tuple[str, float]:
    """
    Detect the language of a text string.

    Returns (language_code, multiplier).

    langdetect works by comparing character n-gram frequency profiles
    against trained language profiles. It is fast (pure Python, no API)
    but has two known failure modes:
    1. Very short texts (<20 characters) — unreliable, defaults to "en"
    2. Mixed-language texts — returns the dominant language

    For our use case (legal queries + documents), texts are almost always
    long enough for reliable detection.
    """
    try:
        if len(text.strip()) < 20:
            logger.warning(
                "Text too short for reliable language detection. Defaulting to 'en'."
            )
            return "en", LANGUAGE_MULTIPLIERS["en"]

        lang = detect(text)
        multiplier = LANGUAGE_MULTIPLIERS.get(lang, 2.0)

        if lang not in LANGUAGE_MULTIPLIERS:
            logger.warning(
                f"Language '{lang}' not in multiplier table. "
                f"Using conservative default 2.0×"
            )

        return lang, multiplier

    except LangDetectException:
        logger.warning("Language detection failed. Defaulting to 'en'.")
        return "en", LANGUAGE_MULTIPLIERS["en"]


# Phrases that signal complex reasoning when they appear together.
# Two-word patterns that single keyword matching misses.
# "what happens" = consequence reasoning
# "after termination" = post-event obligation reasoning
# "what are the" + obligation noun = multi-clause extraction
COMPLEX_PHRASES = [
    "what happens",
    "after termination",
    "after expiry",
    "upon termination",
    "following termination",
    "what are the obligations",
    "what are the consequences",
    "what are the rights",
    "what are the requirements",
    "how does",
    "in what circumstances",
    "under what conditions",
]


def _classify_complexity(query: str) -> str:
    """
    Classify a query as 'simple' or 'complex' based on keyword and phrase presence.

    Two-pass check:
    1. Single keyword match — catches explicit analytical requests
    2. Phrase match — catches implicit complexity like "after termination"
       that single keywords miss without over-triggering on simple lookups.
    """
    query_lower = query.lower()
    query_words = set(query_lower.split())

    # Pass 1: single keyword match
    if query_words & COMPLEX_KEYWORDS:
        matched = query_words & COMPLEX_KEYWORDS
        logger.debug(f"Complex query detected. Keywords matched: {matched}")
        return "complex"

    # Pass 2: phrase match
    for phrase in COMPLEX_PHRASES:
        if phrase in query_lower:
            logger.debug(f"Complex query detected. Phrase matched: {phrase!r}")
            return "complex"

    return "simple"


def route(
    query: str,
    document: str = "",
    max_cost_usd: float = 0.01,
    max_output_tokens: int = 512,
) -> RoutingDecision:
    """
    Determine the optimal model tier for a given query and document.
    Parameters
    ----------
    query : str
        The user question about the legal document.
    document : str
        The legal document text. Can be empty string if no document.
    max_cost_usd : float
        Cost ceiling in USD. within_budget=False if exceeded.
    max_output_tokens : int
        Expected maximum output length for cost estimation.

    Returns
    -------
    RoutingDecision
        Complete routing decision with full audit trail.
    """
    full_input = query + " " + document
    doc_tokens = _count_tokens(document) if document else 0
    total_tokens = _count_tokens(full_input)

    lang, multiplier = _detect_language(query)
    adjusted_tokens = int(total_tokens * multiplier)
    complexity = _classify_complexity(query)

    if doc_tokens > MEDIUM_DOC_THRESHOLD or complexity == "complex":
        tier = "large"
        reason = (
            "Escalated to large: "
            + (
                f"document {doc_tokens} tokens exceeds medium threshold. "
                if doc_tokens > MEDIUM_DOC_THRESHOLD
                else ""
            )
            + ("complex query detected." if complexity == "complex" else "")
        ).strip()
    elif doc_tokens > SHORT_DOC_THRESHOLD:
        tier = "moe"
        reason = f"MoE tier: document {doc_tokens} tokens exceeds short threshold."
    else:
        tier = "small"
        reason = (
            f"Small tier: doc={doc_tokens} tokens, "
            f"complexity={complexity!r}, lang={lang!r}."
        )

    model_config = MODELS[tier]
    input_cost = (adjusted_tokens / 1_000_000) * model_config["cost_per_1m_input"]
    output_cost = (max_output_tokens / 1_000_000) * model_config["cost_per_1m_output"]
    estimated_cost = input_cost + output_cost
    within_budget = estimated_cost <= max_cost_usd

    if not within_budget:
        logger.warning(
            f"Estimated cost ${estimated_cost:.6f} exceeds budget "
            f"${max_cost_usd:.6f} for tier={tier!r}."
        )

    decision = RoutingDecision(
        tier=tier,
        model_id=model_config["id"],
        detected_language=lang,
        language_multiplier=multiplier,
        estimated_input_tokens=total_tokens,
        adjusted_token_estimate=adjusted_tokens,
        estimated_cost_usd=estimated_cost,
        complexity=complexity,
        doc_length_tokens=doc_tokens,
        routing_reason=reason,
        within_budget=within_budget,
    )

    logger.info(
        f"Routing: tier={tier!r} lang={lang!r} "
        f"multiplier={multiplier}x complexity={complexity!r} "
        f"est_cost=${estimated_cost:.6f} within_budget={within_budget}"
    )

    return decision
