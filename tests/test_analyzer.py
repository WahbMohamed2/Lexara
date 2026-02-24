"""
tests/test_analyzer.py

End-to-end integration test for the full pipeline.
This makes real API calls — approximately 4-5 calls total.

Run from project root:
    python tests\test_analyzer.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.analyzer import LegalAnalyzer, AnalysisResult

# ── Test Document ────────────────────────────────────────────────────────────────
CONTRACT = """
SERVICES AGREEMENT

Section 1 - Termination
Either party may terminate this agreement with 30 days written notice.
Termination does not relieve either party of obligations incurred prior
to the termination date. In case of material breach, the non-breaching
party may terminate immediately without notice.

Section 2 - Payment
Client shall pay all invoices within 14 days of receipt.
Late payments shall accrue interest at 1.5% per month.

Section 3 - Confidentiality
Both parties agree to maintain strict confidentiality of all proprietary
information received during the term of this agreement and for 3 years
after termination.

Section 4 - Limitation of Liability
Neither party shall be liable for indirect, incidental, or consequential
damages. Total liability shall not exceed the fees paid in the prior
3 months.
"""

analyzer = LegalAnalyzer()


def print_result(test_name: str, result: AnalysisResult) -> None:
    print(f"\n  Answer   : {result.answer[:200]}")
    print(f"  Tier     : {result.tier_used} ({result.model_id})")
    print(f"  Tokens   : {result.input_tokens} in / {result.output_tokens} out")
    print(f"  Cost     : ${result.actual_cost_usd:.6f} actual / "
          f"${result.estimated_cost_usd:.6f} estimated")
    print(f"  Latency  : {result.latency_seconds:.2f}s")
    print(f"  Language : {result.detected_language} ({result.language_multiplier}x)")
    print(f"  Reason   : {result.routing_reason}")


def test_simple_extraction():
    print("\nTest 1: Simple clause extraction → expects small tier")
    result = analyzer.analyze(
        query="What is the notice period required for termination?",
        document=CONTRACT,
    )
    assert isinstance(result, AnalysisResult)
    assert result.tier_used == "small"
    assert "30" in result.answer, "Answer should mention 30 days"
    assert result.actual_cost_usd > 0
    print_result("test_simple_extraction", result)
    print("  PASSED")


def test_complex_reasoning():
    print("\nTest 2: Complex reasoning → expects large tier")
    result = analyzer.analyze(
        query="Analyze the liability limitations and explain what risks remain for each party.",
        document=CONTRACT,
    )
    assert result.tier_used == "large"
    assert result.complexity == "complex"
    assert len(result.answer) > 50
    print_result("test_complex_reasoning", result)
    print("  PASSED")


def test_grounding_rule():
    print("\nTest 3: Question not in document → expects grounding refusal")
    result = analyzer.analyze(
        query="What is the governing law jurisdiction for this agreement?",
        document=CONTRACT,
    )
    # The contract has no governing law clause — model should say so
    answer_lower = result.answer.lower()
    grounded = (
        "not present" in answer_lower or
        "not specified" in answer_lower or
        "not mentioned" in answer_lower or
        "no governing" in answer_lower or
        "does not" in answer_lower or
        "not included" in answer_lower
    )
    assert grounded, (
        f"Model should have flagged missing info but said: {result.answer}"
    )
    print_result("test_grounding_rule", result)
    print("  PASSED")


def test_force_tier():
    print("\nTest 4: force_tier='moe' overrides router")
    result = analyzer.analyze(
        query="What is the late payment interest rate?",
        document=CONTRACT,
        force_tier="moe",
    )
    assert result.tier_used == "moe"
    assert "1.5" in result.answer or "one" in result.answer.lower()
    print_result("test_force_tier", result)
    print("  PASSED")


def test_cost_estimation_accuracy():
    print("\nTest 5: Estimated vs actual cost within 3x margin")
    result = analyzer.analyze(
        query="What are the confidentiality obligations after termination?",
        document=CONTRACT,
    )
    # Estimated cost uses tiktoken + multiplier (imprecise)
    # Actual cost uses real Groq token counts
    # We allow up to 3x difference — anything more means our estimator is broken
    ratio = result.actual_cost_usd / result.estimated_cost_usd
    assert 0.1 < ratio < 3.0, (
        f"Cost estimate too far off: estimated=${result.estimated_cost_usd:.6f} "
        f"actual=${result.actual_cost_usd:.6f} ratio={ratio:.2f}"
    )
    print_result("test_cost_estimation_accuracy", result)
    print(f"  Estimate accuracy ratio: {ratio:.2f}x  PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("LegalAnalyzer end-to-end integration test")
    print("=" * 60)

    test_simple_extraction()
    test_complex_reasoning()
    test_grounding_rule()
    test_force_tier()
    test_cost_estimation_accuracy()

    print("\n" + "=" * 60)
    print("All 5 end-to-end tests passed.")
    print("=" * 60)