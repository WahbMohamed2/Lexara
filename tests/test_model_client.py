"""
tests/test_model_client.py

Verification test for src/core/model_client.py

Run from project root with:
    python tests/test_model_client.py

This is not a unit test with mocks — it is an integration test that
makes real API calls. We do this deliberately at this stage because
what we are verifying is the contract between our code and the Groq API,
not internal logic that can be tested in isolation.
"""

import sys
import os

# Add project root to path so we can import src.*
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.model_client import call, ModelResponse, MODELS

SYSTEM_PROMPT = (
    "You are a precise legal document analyst. "
    "Answer concisely and accurately. "
    "Do not add disclaimers or caveats."
)

USER_PROMPT = (
    "A contract clause states: 'Either party may terminate this agreement "
    "with 30 days written notice. Termination does not relieve either party "
    "of obligations incurred prior to the termination date.' "
    "What are the two key legal obligations this clause establishes? "
    "Answer in two numbered sentences only."
)

def test_tier(tier: str) -> None:
    print(f"\n--- Testing tier: '{tier}' ({MODELS[tier]['id']}) ---")
    response = call(
        tier=tier,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        temperature=0.1,
        max_tokens=150,
    )

    # Verify we got a ModelResponse back, not a raw object
    assert isinstance(response, ModelResponse), \
        f"Expected ModelResponse, got {type(response)}"

    # Verify text is non-empty
    assert len(response.text) > 10, "Response text is suspiciously short"

    # Verify token counts are positive integers
    assert response.input_tokens > 0,  "input_tokens must be positive"
    assert response.output_tokens > 0, "output_tokens must be positive"
    assert response.total_tokens == response.input_tokens + response.output_tokens, \
        "total_tokens must equal input + output"

    # Verify cost is a positive float
    assert response.cost_usd > 0, "cost must be positive"

    # Verify latency is realistic (between 0.1s and 30s)
    assert 0.1 < response.latency_seconds < 30, \
        f"Latency {response.latency_seconds}s is outside expected range"

    print(f"  Text     : {response.text[:120]}...")
    print(f"  Tokens   : {response.input_tokens} in / "
          f"{response.output_tokens} out / {response.total_tokens} total")
    print(f"  Cost     : ${response.cost_usd:.6f} USD")
    print(f"  Latency  : {response.latency_seconds:.2f}s")
    print(f"  Tok/s    : {response.tokens_per_second:.1f}")
    print(f"  PASSED")


def test_invalid_tier() -> None:
    print("\n--- Testing invalid tier raises ValueError ---")
    try:
        call(tier="nonexistent", system_prompt="x", user_prompt="x")
        print("  FAILED — should have raised ValueError")
        sys.exit(1)
    except ValueError as e:
        print(f"  Correctly raised ValueError: {e}")
        print(f"  PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("model_client.py integration test")
    print("=" * 60)

    test_invalid_tier()

    for tier in ["small", "large", "moe"]:
        test_tier(tier)

    print("\n" + "=" * 60)
    print("All tests passed.")
    print("=" * 60)