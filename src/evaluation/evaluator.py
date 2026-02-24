"""
src/evaluation/evaluator.py

Evaluation framework for the Legal AI system.

What "evaluation" means here precisely:
  Given a (document, question, reference_answer) triple, we send the
  question to each model tier, collect the response, and score it against
  the reference answer using three complementary metrics:

  1. ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation)
     Measures the longest common subsequence between the model response
     and the reference answer, normalized by length.
     Range: 0.0 (no overlap) to 1.0 (perfect match).
     Good for: detecting whether key phrases from the reference appear
     in the response, regardless of word order.
     Weakness: does not detect factual errors that use different words.

  2. Token Overlap F1
     Treats both texts as bags of words and computes precision/recall/F1
     on the token sets. Complementary to ROUGE-L because it is
     order-insensitive — catches paraphrases that ROUGE-L might miss.

  3. Length Ratio
     Response length / Reference length.
     A ratio near 1.0 means appropriate length.
     >2.0 means the model is verbose (wasting tokens and money).
     <0.3 means the response is suspiciously short (possible refusal).

Why not use an LLM as judge?
  LLM-as-judge is a valid approach but it costs money on every eval run
  and introduces its own biases. For a learning project, deterministic
  metrics give you instant, free, reproducible scores. We will add
  LLM-as-judge as a stretch extension once the deterministic baseline works.
"""

import os
import sys
import time
import json
import logging
from dataclasses import dataclass, asdict

from rouge_score import rouge_scorer as rs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
))))
from src.core.model_client import call, ModelResponse
from src.core.router import route

logger = logging.getLogger("legal_ai.evaluator")

# ── Evaluation Dataset ───────────────────────────────────────────────────────────
# Each entry is a (document, question, reference_answer, difficulty) tuple.
# Reference answers are written by us — they are the gold standard.
#
# Difficulty levels:
#   simple   — single clause lookup, answered by pattern matching
#   medium   — requires reading multiple clauses together
#   complex  — requires legal reasoning or inference beyond stated text

EVAL_DATASET = [
    {
        "id": "nda_001",
        "document_file": "data/nda_contract.txt",
        "question": "What is the notice period required to terminate this agreement?",
        "reference": "Either party may terminate this agreement with 30 days written notice.",
        "difficulty": "simple",
    },
    {
        "id": "nda_002",
        "document_file": "data/nda_contract.txt",
        "question": "What obligations survive termination of this agreement?",
        "reference": (
            "Confidentiality obligations survive termination. "
            "Each party must promptly return or destroy all confidential information received."
        ),
        "difficulty": "medium",
    },
    {
        "id": "nda_003",
        "document_file": "data/nda_contract.txt",
        "question": "What is excluded from the definition of confidential information?",
        "reference": (
            "Information that is publicly available, already known to the receiving party, "
            "independently developed, or received from a third party without restriction "
            "is excluded from confidential information."
        ),
        "difficulty": "medium",
    },
    {
        "id": "nda_004",
        "document_file": "data/nda_contract.txt",
        "question": (
            "Analyze whether a party could share confidential information "
            "with a subcontractor."
        ),
        "reference": (
            "The agreement restricts disclosure to third parties without consent. "
            "Sharing with a subcontractor would likely require written consent "
            "from the disclosing party unless the subcontractor falls under "
            "permitted disclosures to employees with need-to-know."
        ),
        "difficulty": "complex",
    },
]


@dataclass
class SingleScore:
    """Scores for one (question, tier) pair."""
    eval_id: str
    difficulty: str
    tier: str
    model_id: str
    question: str
    reference: str
    response: str
    rouge_l: float           # 0.0–1.0
    token_f1: float          # 0.0–1.0
    length_ratio: float      # response_tokens / reference_tokens
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    cost_usd: float


@dataclass
class TierSummary:
    """Aggregated scores across all questions for one tier."""
    tier: str
    model_id: str
    avg_rouge_l: float
    avg_token_f1: float
    avg_length_ratio: float
    avg_latency: float
    total_cost_usd: float
    questions_evaluated: int


def _token_f1(response: str, reference: str) -> float:
    """
    Compute token-level F1 between response and reference.

    Precision = |response_tokens ∩ reference_tokens| / |response_tokens|
    Recall    = |response_tokens ∩ reference_tokens| / |reference_tokens|
    F1        = 2 * precision * recall / (precision + recall)

    We lowercase and split on whitespace. No stemming — this keeps the
    implementation dependency-free and fast while still being informative.
    """
    resp_tokens = set(response.lower().split())
    ref_tokens  = set(reference.lower().split())

    if not resp_tokens or not ref_tokens:
        return 0.0

    intersection = resp_tokens & ref_tokens
    if not intersection:
        return 0.0

    precision = len(intersection) / len(resp_tokens)
    recall    = len(intersection) / len(ref_tokens)
    f1        = 2 * precision * recall / (precision + recall)
    return round(f1, 4)


def _rouge_l(response: str, reference: str) -> float:
    """Compute ROUGE-L F1 score using the rouge-score library."""
    scorer = rs.RougeScorer(["rougeL"], use_stemmer=False)
    scores = scorer.score(target=reference, prediction=response)
    return round(scores["rougeL"].fmeasure, 4)


def _length_ratio(response: str, reference: str) -> float:
    """
    Compute response length / reference length in tokens (whitespace split).
    Capped at 5.0 to prevent outliers from distorting averages.
    """
    resp_len = max(1, len(response.split()))
    ref_len  = max(1, len(reference.split()))
    return round(min(5.0, resp_len / ref_len), 4)


def evaluate_single(
    eval_entry: dict,
    tier: str,
    document: str,
) -> SingleScore:
    """
    Evaluate one (question, tier) pair and return a SingleScore.
    """
    question  = eval_entry["question"]
    reference = eval_entry["reference"]

    system_prompt = (
        "You are a precise legal document analyst. "
        "Answer based only on the provided document. "
        "Be concise and accurate. Do not add disclaimers."
    )
    user_prompt = f"Document:\n{document}\n\nQuestion: {question}"

    response: ModelResponse = call(
        tier=tier,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=256,
    )

    rouge  = _rouge_l(response.text, reference)
    tf1    = _token_f1(response.text, reference)
    lratio = _length_ratio(response.text, reference)

    return SingleScore(
        eval_id=eval_entry["id"],
        difficulty=eval_entry["difficulty"],
        tier=tier,
        model_id=response.model_id,
        question=question,
        reference=reference,
        response=response.text,
        rouge_l=rouge,
        token_f1=tf1,
        length_ratio=lratio,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_seconds=response.latency_seconds,
        cost_usd=response.cost_usd,
    )


def run_evaluation(
    tiers: list = None,
    save_results: bool = True,
) -> list[SingleScore]:
    """
    Run the full evaluation benchmark across all questions and tiers.

    Parameters
    ----------
    tiers : list
        Which tiers to evaluate. Defaults to all three.
    save_results : bool
        If True, saves results to logs/eval_results.json

    Returns
    -------
    list[SingleScore]
        One entry per (question, tier) combination.
    """
    if tiers is None:
        tiers = ["small", "moe", "large"]

    all_scores = []

    print("=" * 65)
    print("LEGAL AI EVALUATION BENCHMARK")
    print("=" * 65)
    print(f"Questions : {len(EVAL_DATASET)}")
    print(f"Tiers     : {tiers}")
    print(f"Total API calls: {len(EVAL_DATASET) * len(tiers)}")
    print()

    for entry in EVAL_DATASET:
        # Load document
        doc_path = entry["document_file"]
        if not os.path.exists(doc_path):
            logger.warning(f"Document not found: {doc_path}. Skipping {entry['id']}")
            continue

        with open(doc_path, "r", encoding="utf-8") as f:
            document = f.read()

        print(f"Question [{entry['id']}] difficulty={entry['difficulty']}")
        print(f"  Q: {entry['question'][:80]}...")

        for tier in tiers:
            print(f"  Calling tier='{tier}'...", end=" ", flush=True)
            try:
                score = evaluate_single(entry, tier, document)
                all_scores.append(score)
                print(
                    f"ROUGE-L={score.rouge_l:.3f}  "
                    f"F1={score.token_f1:.3f}  "
                    f"len={score.length_ratio:.2f}x  "
                    f"${score.cost_usd:.6f}  "
                    f"{score.latency_seconds:.2f}s"
                )
            except Exception as e:
                print(f"ERROR: {e}")

        print()

    # ── Tier Summaries ───────────────────────────────────────────────────────────
    print("=" * 65)
    print("TIER SUMMARY")
    print("=" * 65)

    summaries = []
    for tier in tiers:
        tier_scores = [s for s in all_scores if s.tier == tier]
        if not tier_scores:
            continue

        n = len(tier_scores)
        summary = TierSummary(
            tier=tier,
            model_id=tier_scores[0].model_id,
            avg_rouge_l=round(sum(s.rouge_l for s in tier_scores) / n, 4),
            avg_token_f1=round(sum(s.token_f1 for s in tier_scores) / n, 4),
            avg_length_ratio=round(sum(s.length_ratio for s in tier_scores) / n, 4),
            avg_latency=round(sum(s.latency_seconds for s in tier_scores) / n, 4),
            total_cost_usd=round(sum(s.cost_usd for s in tier_scores), 6),
            questions_evaluated=n,
        )
        summaries.append(summary)

        print(f"\nTier: {tier} ({summary.model_id})")
        print(f"  Avg ROUGE-L      : {summary.avg_rouge_l:.4f}")
        print(f"  Avg Token F1     : {summary.avg_token_f1:.4f}")
        print(f"  Avg Length Ratio : {summary.avg_length_ratio:.4f}")
        print(f"  Avg Latency      : {summary.avg_latency:.3f}s")
        print(f"  Total Cost       : ${summary.total_cost_usd:.6f}")
        print(f"  Questions Eval'd : {summary.questions_evaluated}")

    # ── Cost-Quality Table ───────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("COST vs QUALITY (higher ROUGE-L = better, lower cost = better)")
    print("=" * 65)
    print(f"  {'Tier':<8} {'ROUGE-L':>8} {'Token F1':>9} {'Cost':>10} {'Latency':>8}")
    print(f"  {'-'*8} {'-'*8} {'-'*9} {'-'*10} {'-'*8}")
    for s in summaries:
        print(
            f"  {s.tier:<8} {s.avg_rouge_l:>8.4f} {s.avg_token_f1:>9.4f} "
            f"${s.total_cost_usd:>9.6f} {s.avg_latency:>7.3f}s"
        )

    # ── Save Results ─────────────────────────────────────────────────────────────
    if save_results:
        os.makedirs("logs", exist_ok=True)
        output = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "scores": [asdict(s) for s in all_scores],
            "summaries": [asdict(s) for s in summaries],
        }
        with open("logs/eval_results.json", "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        print(f"\n  Results saved to logs/eval_results.json")

    return all_scores


if __name__ == "__main__":
    run_evaluation()