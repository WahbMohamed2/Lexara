"""
tests/test_router.py

Verification tests for src/core/router.py

These are pure logic tests — zero API calls, zero cost.
The router is entirely local computation so we can test it
exhaustively without worrying about rate limits or quota.

Run from project root:
    python tests\test_router.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.router import route, RoutingDecision, COMPLEX_KEYWORDS

# ── Test Fixtures ────────────────────────────────────────────────────────────────
SHORT_EN_QUERY = "What is the termination notice period?"
SHORT_EN_DOC = "Either party may terminate with 30 days written notice."

COMPLEX_EN_QUERY = (
    "Analyze whether the termination clause conflicts with the liability waiver."
)

# 3100+ tokens of realistic legal text to trigger the MEDIUM_DOC_THRESHOLD
LONG_DOC = " ".join(
    [
        "MASTER SERVICES AGREEMENT. This Master Services Agreement governs the relationship between the parties.",
        "Section 1: Definitions. 'Confidential Information' means any non-public information disclosed by either party.",
        "Section 2: Services. The Service Provider shall deliver the agreed deliverables within the timeframes specified.",
        "Section 3: Payment Terms. Client shall pay all invoices within thirty days of receipt without deduction or setoff.",
        "Section 4: Intellectual Property. All work product created under this agreement shall be owned by the Client.",
        "Section 5: Indemnification. Each party shall indemnify the other against third party claims arising from its breach.",
        "Section 6: Limitation of Liability. Neither party shall be liable for indirect, incidental, or consequential damages.",
        "Section 7: Termination. Either party may terminate with thirty days written notice to the other party.",
        "Section 8: Governing Law. This agreement shall be governed by the laws of the State of New York.",
        "Section 9: Dispute Resolution. All disputes shall be resolved through binding arbitration in New York City.",
        "Section 10: Confidentiality. Each party agrees to maintain strict confidentiality of all proprietary information.",
        "Section 11: Non-Solicitation. During the term and for two years thereafter neither party shall solicit the employees.",
        "Section 12: Force Majeure. Neither party shall be liable for delays caused by circumstances beyond reasonable control.",
        "Section 13: Amendment. This agreement may only be amended by written instrument signed by authorized representatives.",
        "Section 14: Severability. If any provision is found invalid the remaining provisions shall continue in full force.",
        "Section 15: Entire Agreement. This document constitutes the entire agreement and supersedes all prior negotiations.",
    ]
    * 25
)
HINDI_QUERY = "इस अनुबंध को समाप्त करने के लिए कितने दिनों की सूचना आवश्यक है?"


def assert_equal(label, actual, expected):
    if actual != expected:
        print(f"  FAILED [{label}]: expected {expected!r}, got {actual!r}")
        sys.exit(1)


def assert_true(label, condition, message=""):
    if not condition:
        print(f"  FAILED [{label}]: {message}")
        sys.exit(1)


# ── Test 1: Simple English short document → small tier ──────────────────────────
def test_simple_english_routes_to_small():
    print("Test 1: Simple English short doc → small tier")
    d = route(query=SHORT_EN_QUERY, document=SHORT_EN_DOC)
    assert isinstance(d, RoutingDecision), "Must return RoutingDecision"
    assert_equal("tier", d.tier, "small")
    assert_equal("language", d.detected_language, "en")
    assert_equal("complexity", d.complexity, "simple")
    assert_true("within_budget", d.within_budget, "Should be within $0.01 budget")
    assert_true("cost_positive", d.estimated_cost_usd > 0, "Cost must be positive")
    print(
        f"  tier={d.tier} lang={d.detected_language} "
        f"cost=${d.estimated_cost_usd:.6f}  PASSED"
    )


# ── Test 2: Complex query → large tier regardless of doc length ──────────────────
def test_complex_query_routes_to_large():
    print("Test 2: Complex query → large tier")
    d = route(query=COMPLEX_EN_QUERY, document=SHORT_EN_DOC)
    assert_equal("tier", d.tier, "large")
    assert_equal("complexity", d.complexity, "complex")
    print(f"  tier={d.tier} reason='{d.routing_reason}'  PASSED")


# ── Test 3: Long document → large tier regardless of query simplicity ────────────
def test_long_doc_routes_to_large():
    print("Test 3: Long document → large tier")
    d = route(query=SHORT_EN_QUERY, document=LONG_DOC)
    assert_equal("tier", d.tier, "large")
    assert_true(
        "doc_tokens",
        d.doc_length_tokens > 3000,
        f"Expected >3000 doc tokens, got {d.doc_length_tokens}",
    )
    print(f"  tier={d.tier} doc_tokens={d.doc_length_tokens}  PASSED")


# ── Test 4: Hindi query → language multiplier applied ───────────────────────────
def test_hindi_query_applies_multiplier():
    print("Test 4: Hindi query → 2.57x multiplier applied")
    d = route(query=HINDI_QUERY, document=SHORT_EN_DOC)
    assert_equal("language", d.detected_language, "hi")
    assert_equal("multiplier", d.language_multiplier, 2.57)
    assert_true(
        "adjusted_vs_raw",
        d.adjusted_token_estimate > d.estimated_input_tokens,
        "Adjusted tokens must exceed raw tiktoken count due to multiplier",
    )
    print(
        f"  lang={d.detected_language} multiplier={d.language_multiplier}x "
        f"raw={d.estimated_input_tokens} adjusted={d.adjusted_token_estimate}"
        f"  PASSED"
    )


# ── Test 5: Budget ceiling triggers within_budget=False ─────────────────────────
def test_budget_ceiling():
    print("Test 5: Tiny budget → within_budget=False")
    d = route(query=SHORT_EN_QUERY, document=SHORT_EN_DOC, max_cost_usd=0.000001)
    assert_true(
        "over_budget",
        not d.within_budget,
        "Should be over budget with $0.000001 ceiling",
    )
    print(
        f"  cost=${d.estimated_cost_usd:.6f} budget=$0.000001 "
        f"within_budget={d.within_budget}  PASSED"
    )


# ── Test 6: No document → still routes correctly ────────────────────────────────
def test_no_document():
    print("Test 6: No document → routes on query alone")
    d = route(query=SHORT_EN_QUERY, document="")
    assert_equal("doc_tokens", d.doc_length_tokens, 0)
    assert_equal("tier", d.tier, "small")
    print(f"  doc_tokens={d.doc_length_tokens} tier={d.tier}  PASSED")


# ── Test 7: Verify complex keywords are detected correctly ───────────────────────
def test_complex_keyword_detection():
    print("Test 7: All complex keywords detected correctly")
    sample_keywords = ["analyze", "liability", "enforceable", "ambiguous", "breach"]
    for kw in sample_keywords:
        d = route(query=f"Please {kw} this contract clause.", document=SHORT_EN_DOC)
        assert_equal(f"complexity for '{kw}'", d.complexity, "complex")
    print(f"  All {len(sample_keywords)} sample keywords correctly detected  PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("router.py test suite")
    print("=" * 60)
    print()

    test_simple_english_routes_to_small()
    test_complex_query_routes_to_large()
    test_long_doc_routes_to_large()
    test_hindi_query_applies_multiplier()
    test_budget_ceiling()
    test_no_document()
    test_complex_keyword_detection()

    print()
    print("=" * 60)
    print("All 7 router tests passed. Zero API calls made.")
    print("=" * 60)
