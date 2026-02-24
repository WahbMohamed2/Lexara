# Lexara

**Multilingual Legal Document Intelligence with Architecture-Aware Model Routing**

Built by Wahb Elsayad

---

## Overview

Lexara is a production-oriented legal document question-answering system that automatically routes each request to the most cost-efficient AI model tier based on query complexity, document length, and the detected language of the input. The system exposes a REST API, maintains full cost and latency telemetry on every request, and includes a benchmarking framework for measuring answer quality across model tiers.

The project was built as a hands-on implementation of foundation model engineering concepts including tokenization efficiency, mixture-of-experts architecture, sampling strategy, post-training alignment trade-offs, and the economics of inference-time compute.

---

## Architecture

```
Incoming Request
      |
      v
Request Router  <-- language detection, complexity classification,
      |              token estimation, cost ceiling check
      |
      +-- simple query + short doc  -->  Small Tier  (Llama 3.1 8B)
      |
      +-- medium doc length         -->  MoE Tier    (Llama 4 Scout 17B-16E)
      |
      +-- complex query / long doc  -->  Large Tier  (Llama 3.3 70B)
      |
      v
  Model Client  <-- retry logic, cost tracking, structured response
      |
      v
  API Response  <-- answer, tier used, actual cost, routing reason,
                    token counts, latency, language multiplier
```

Every request returns a complete audit trail: which model was used, why it was selected, the estimated and actual cost, token counts, wall-clock latency, detected language, and whether the request stayed within the caller's specified budget ceiling.

---

## Project Structure

```
lexara/
├── src/
│   ├── core/
│   │   ├── model_client.py       Central API client for all model calls.
│   │   │                         Handles retry on rate limits, cost calculation,
│   │   │                         and returns typed ModelResponse objects.
│   │   │                         All three tiers are routed through this module.
│   │   │
│   │   ├── router.py             Request routing engine. Detects input language,
│   │   │                         applies per-language token multipliers, classifies
│   │   │                         query complexity via keyword analysis, selects the
│   │   │                         cheapest tier that satisfies all constraints, and
│   │   │                         estimates request cost before any API call is made.
│   │   │                         Zero external calls -- pure local computation.
│   │   │
│   │   └── tokenizer_audit.py    Language tax measurement harness. Compares token
│   │                             counts between tiktoken (GPT-4 encoding) and the
│   │                             actual Llama tokenizer via the Groq API. Produces
│   │                             the per-language multiplier table used by the router.
│   │
│   ├── evaluation/
│   │   └── evaluator.py          Benchmark framework. Runs a fixed question set
│   │                             across all three model tiers, scores each response
│   │                             with ROUGE-L and Token F1 against reference answers,
│   │                             and saves structured results to logs/eval_results.json.
│   │
│   └── api/
│       └── main.py               FastAPI application. Validates requests with Pydantic,
│                                 calls the router and model client, exposes /health,
│                                 /query, and /models endpoints, and returns structured
│                                 JSON with full cost and routing metadata on every call.
│
├── tests/
│   ├── test_model_client.py      Integration tests for the model client. Makes real
│   │                             API calls and verifies the ModelResponse contract,
│   │                             token count integrity, cost positivity, and latency
│   │                             bounds across all three tiers.
│   │
│   └── test_router.py            Logic tests for the routing engine. Zero API calls.
│                                 Covers simple routing, complexity escalation, long
│                                 document escalation, language multiplier application,
│                                 budget ceiling behavior, and keyword detection.
│
├── data/
│   └── nda_contract.txt          Sample NDA used for integration testing and
│                                 the evaluation benchmark.
│
├── logs/
│   └── eval_results.json         Benchmark output. Populated by evaluator.py.
│
├── .env                          API key storage. Not committed to version control.
├── .gitignore
├── requirements.txt              Exact dependency versions for environment reproduction.
└── README.md
```

---

## Model Tiers

| Tier | Model | Parameters | Architecture | Input Cost | Output Cost |
|------|-------|------------|--------------|------------|-------------|
| small | llama-3.1-8b-instant | 8B dense | Transformer | $0.05 / 1M | $0.08 / 1M |
| moe | llama-4-scout-17b-16e | 17B / 16 experts | Mixture-of-Experts | $0.11 / 1M | $0.34 / 1M |
| large | llama-3.3-70b-versatile | 70B dense | Transformer | $0.59 / 1M | $0.79 / 1M |

The MoE tier (Llama 4 Scout) activates only a subset of its 16 experts per token, which means inference cost scales with active parameters rather than total parameter count. In practice this makes it faster than the parameter count suggests while retaining higher reasoning capacity than the 8B model.

---

## Language Tax

Non-English text requires more tokens than English to represent the same semantic content, which translates directly into higher API cost and longer decode latency. The multipliers below were measured empirically using the Llama tokenizer on legal domain text.

| Language | Llama Multiplier | tiktoken (GPT-4) Multiplier | Gap |
|----------|------------------|-----------------------------|-----|
| English | 1.00x | 1.00x | -- |
| Arabic | 1.87x | 3.41x | tiktoken overestimates by 45% |
| Swahili | 2.13x | 2.24x | tiktoken overestimates by 5% |
| Hindi | 2.57x | 4.97x | tiktoken overestimates by 48% |

The gap between tiktoken and actual Llama token counts is significant for cost estimation. Using tiktoken as a cost proxy for Llama-hosted models systematically overestimates non-English query costs, which would cause the budget ceiling to fire unnecessarily and route queries to cheaper tiers when the target tier was actually affordable.

---

## Evaluation Results

Benchmark run across four NDA questions (simple, medium, medium, complex) on all three tiers.

| Tier | Avg ROUGE-L | Avg Token F1 | Total Cost | Avg Latency |
|------|-------------|--------------|------------|-------------|
| small | 0.4557 | 0.4755 | $0.000101 | 0.286s |
| moe | 0.3073 | 0.3757 | $0.000261 | 0.316s |
| large | 0.4239 | 0.4895 | $0.001174 | 0.369s |

The small tier scores highest on ROUGE-L because its concise responses closely match the concise reference answers. The large tier scores higher on Token F1 for complex questions where more elaborate reasoning is required. ROUGE-L is a lexical metric -- it rewards word overlap, not legal accuracy -- so these scores should be interpreted relative to each other, not as absolute quality measures.

---

## Setup

### Requirements

- Python 3.10 or later
- A Groq API key (free tier available at console.groq.com)

### Installation

```bash
git clone https://github.com/wahbelsayad/lexara.git
cd lexara
python -m venv venv
venv\Scripts\Activate.ps1      # Windows PowerShell
# or
source venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
GROQ_API_KEY=gsk_your_key_here
```

The application loads this file automatically on startup via `python-dotenv`. Do not commit this file.

### Running the API Server

```bash
uvicorn src.api.main:app --reload --port 8000
```

The server starts at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### Running the Tests

```bash
# Router logic tests -- zero API calls
python tests\test_router.py

# Model client integration tests -- makes real API calls
python tests\test_model_client.py
```

### Running the Evaluation Benchmark

```bash
python src\evaluation\evaluator.py
```

Results are saved to `logs/eval_results.json`.

### Running the Tokenization Audit

```bash
python src\core\tokenizer_audit.py
```

---

## API Reference

### POST /query

Answer a legal question, with automatic model tier selection.

Request body:

```json
{
  "query": "What is the notice period required to terminate this agreement?",
  "document": "Either party may terminate this agreement with 30 days written notice...",
  "max_cost_usd": 0.01,
  "max_output_tokens": 256,
  "tier_override": ""
}
```

Response:

```json
{
  "answer": "30 days written notice is required.",
  "model_id": "llama-3.1-8b-instant",
  "tier": "small",
  "detected_language": "en",
  "language_multiplier": 1.0,
  "input_tokens": 129,
  "output_tokens": 8,
  "estimated_cost_usd": 0.0000429,
  "actual_cost_usd": 0.0000068,
  "latency_seconds": 0.263,
  "routing_reason": "Small tier: doc=29 tokens, complexity='simple', lang='en'.",
  "within_budget": true,
  "timestamp": "2026-02-24T22:10:31"
}
```

Use `tier_override` with values `"small"`, `"moe"`, or `"large"` to force a specific tier. Leave empty for automatic routing.

### GET /health

Returns service status and whether the API key is configured. Makes no model API calls.

### GET /models

Returns all available model tiers with their specifications and pricing.

---

## Known Limitations

The complexity classifier is keyword-based and occasionally misclassifies simple factual queries that happen to contain words in the complexity keyword list. For example, "What happens to confidential information after termination?" routes to the large tier because certain verbs trigger the classifier, despite being a straightforward lookup. Replacing the keyword classifier with a lightweight LLM-based classifier that asks the model itself to rate complexity is the most impactful improvement available.

ROUGE-L and Token F1 are lexical metrics that measure surface-level word overlap against reference answers. They do not measure legal accuracy. A response can be legally correct and score low because it paraphrases the reference answer rather than matching its exact wording. An LLM-as-judge evaluation layer would address this at the cost of additional API calls per benchmark run.

---

## License

MIT License. See LICENSE for details.
