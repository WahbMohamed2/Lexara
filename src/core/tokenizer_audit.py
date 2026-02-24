"""
src/core/tokenizer_audit.py

Tokenization audit harness — measures the "language tax" described in
the chapter: the phenomenon where non-English text requires significantly
more tokens than English to represent the same semantic content.

Why this matters for the system:
  - Groq charges per token (input + output)
  - More tokens = higher cost AND higher latency (longer decode sequence)
  - A 10x token multiplier on Burmese text = 10x cost for the same query
  - The router must account for token multipliers when estimating request cost

We use two tokenizers:
  1. tiktoken (cl100k_base) — the tokenizer used by GPT-3.5/GPT-4.
     We use this as a reference baseline because it is well-documented
     and its multilingual behavior is studied extensively.

  2. Groq's actual token counting via the API — the real cost.
     The Groq API returns prompt_tokens in usage metadata, which is
     computed by the model's own tokenizer, not tiktoken. For Llama
     models this differs from tiktoken. We measure both and compare.

This dual measurement is important: if you only measure with tiktoken
and the actual model uses a different tokenizer, your cost estimates
will be wrong. We build the audit to expose this gap explicitly.
"""

import os
import sys
import tiktoken
from dataclasses import dataclass

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.core.model_client import call


# ── Sample Texts ────────────────────────────────────────────────────────────────
# These are semantically equivalent legal sentences across languages.
# "Semantically equivalent" is approximate — translation is never perfect —
# but they all convey: "Either party may terminate this agreement with
# 30 days written notice."
#
# We use a legal sentence deliberately, not generic text, because the
# language tax in legal documents is what affects our system's real costs.
# Legal vocabulary tends to have more technical terms, which tokenize
# differently than common words.

LEGAL_SENTENCE_EN = (
    "Either party may terminate this agreement with 30 days written notice. "
    "Termination does not relieve either party of obligations incurred prior "
    "to the termination date."
)

LEGAL_SENTENCE_HI = (
    "कोई भी पक्ष 30 दिनों की लिखित सूचना देकर इस अनुबंध को समाप्त कर सकता है। "
    "समाप्ति किसी भी पक्ष को समाप्ति तिथि से पहले उत्पन्न दायित्वों से मुक्त नहीं करती।"
)

LEGAL_SENTENCE_AR = (
    "يحق لأي من الطرفين إنهاء هذه الاتفاقية مع إشعار مكتوب مدته 30 يومًا. "
    "لا يعفي الإنهاء أيًا من الطرفين من الالتزامات المترتبة قبل تاريخ الإنهاء."
)

LEGAL_SENTENCE_SW = (
    "Chama chochote kinaweza kusitisha mkataba huu kwa notisi ya maandishi ya siku 30. "
    "Kusitishwa hakumwachi chama chochote wajibu walioingia kabla ya tarehe ya kusitishwa."
)

SAMPLES = {
    "English": LEGAL_SENTENCE_EN,
    "Hindi": LEGAL_SENTENCE_HI,
    "Arabic": LEGAL_SENTENCE_AR,
    "Swahili": LEGAL_SENTENCE_SW,
}


@dataclass
class TokenAuditResult:
    language: str
    text: str
    char_count: int
    tiktoken_count: int  # tokens by cl100k_base
    api_token_count: int  # tokens as counted by Groq/Llama tokenizer
    tiktoken_multiplier: float  # relative to English via tiktoken
    api_multiplier: float  # relative to English via API


def count_tiktoken(text: str, encoding_name: str = "cl100k_base") -> int:
    """
    Count tokens using OpenAI's tiktoken library.

    cl100k_base is the encoding used by GPT-3.5-turbo and GPT-4.
    It is a Byte Pair Encoding (BPE) tokenizer trained primarily on
    English text, which is why it is inefficient for non-Latin scripts.

    BPE works by starting with individual bytes and iteratively merging
    the most frequent byte pairs into new tokens. Because English character
    sequences appear far more frequently in training data, English words
    get merged into efficient single tokens. Rare scripts get represented
    as individual bytes or short byte sequences — many tokens per character.
    """
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def count_api_tokens(text: str, tier: str = "small") -> int:
    """
    Count tokens as the actual Groq/Llama tokenizer sees them.

    We do this by sending the text as a prompt and reading prompt_tokens
    from the usage metadata. We ask for 1 max_token output to minimize
    cost — we only care about the input token count, not the response.

    This is the ground truth for cost estimation in our system because
    Groq bills based on this count, not tiktoken's count.
    """
    response = call(
        tier=tier,
        system_prompt="Count only.",
        user_prompt=text,
        temperature=0.0,
        max_tokens=1,
    )
    # Subtract the system prompt tokens.
    # "Count only." is 3 tokens in Llama tokenizer.
    # This is an approximation — good enough for multiplier comparison.
    # 37 = measured fixed overhead: BOS + role markers + EOS tokens
    # Measured empirically via measure_overhead.py on llama-3.1-8b-instant
    return max(1, response.input_tokens - 37)


def run_audit(use_api: bool = True) -> list[TokenAuditResult]:
    """
    Run the full tokenization audit across all sample languages.

    Parameters
    ----------
    use_api : bool
        If True, also measure actual Groq token counts (costs ~4 API calls).
        If False, only use tiktoken (no API calls, instant).
        Set to False if you want to run this repeatedly without consuming quota.
    """
    print("=" * 65)
    print("TOKENIZATION AUDIT — Measuring the Language Tax")
    print("=" * 65)
    print(f"Reference tokenizer : tiktoken cl100k_base (GPT-4 encoding)")
    print(f"API tokenizer       : Llama-3.1-8B via Groq (actual billing)")
    print(f"Domain              : Legal contract termination clause")
    print()

    results = []

    # Get English baseline token counts first
    en_text = SAMPLES["English"]
    en_tiktoken = count_tiktoken(en_text)
    en_api = count_api_tokens(en_text) if use_api else None

    for language, text in SAMPLES.items():
        char_count = len(text)
        tiktoken_cnt = count_tiktoken(text)
        tiktoken_mult = tiktoken_cnt / en_tiktoken

        if use_api:
            api_cnt = count_api_tokens(text)
            api_mult = api_cnt / en_api
        else:
            api_cnt = 0
            api_mult = 0.0

        result = TokenAuditResult(
            language=language,
            text=text,
            char_count=char_count,
            tiktoken_count=tiktoken_cnt,
            api_token_count=api_cnt,
            tiktoken_multiplier=tiktoken_mult,
            api_multiplier=api_mult,
        )
        results.append(result)

    return results


def print_audit_table(results: list[TokenAuditResult]) -> None:
    """Print a formatted comparison table of tokenization results."""

    print(
        f"{'Language':<10} {'Chars':>6} {'tiktoken':>9} {'API tok':>8} "
        f"{'tiktoken ×':>11} {'API ×':>7} {'Gap':>6}"
    )
    print("-" * 65)

    for r in results:
        gap = ""
        if r.api_token_count > 0:
            # Gap shows how much tiktoken UNDERESTIMATES real cost.
            # Positive gap = tiktoken sees fewer tokens than Llama does
            # = you would UNDERESTIMATE cost if using tiktoken for budgeting
            gap_pct = (
                (r.api_multiplier - r.tiktoken_multiplier) / r.tiktoken_multiplier * 100
            )
            gap = f"{gap_pct:+.0f}%"

        print(
            f"{r.language:<10} {r.char_count:>6} {r.tiktoken_count:>9} "
            f"{r.api_token_count:>8} {r.tiktoken_multiplier:>10.2f}x "
            f"{r.api_multiplier:>6.2f}x {gap:>6}"
        )

    print()
    print("Interpretation:")
    print("  tiktoken × — cost multiplier relative to English (GPT-4 tokenizer)")
    print("  API ×      — cost multiplier relative to English (Llama tokenizer)")
    print("  Gap        — how much tiktoken under/over-estimates real Llama cost")
    print()
    print("  A 4.5x multiplier on Hindi means the SAME legal query costs")
    print("  4.5x more in tokens — and takes 4.5x longer in the decode step.")
    print("  This is the 'hidden tax' the chapter describes.")


if __name__ == "__main__":
    results = run_audit(use_api=True)
    print_audit_table(results)
