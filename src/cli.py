"""
src/cli.py

Interactive command-line interface for the Legal AI system.

Usage:
    python src/cli.py

Commands inside the session:
    :doc      — paste a new document (ends with a blank line)
    :eval     — run the full evaluation benchmark
    :tier     — show current routing stats
    :clear    — clear the current document
    :help     — show commands
    :quit     — exit
"""

import os
import sys
import logging

# Suppress INFO logs in interactive mode — too noisy for a CLI
logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.analyzer import LegalAnalyzer
from src.evaluation.evaluator import run_evaluation

# ── Default demo contract ───────────────────────────────────────────────────────
DEFAULT_CONTRACT = """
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

BANNER = """
╔══════════════════════════════════════════════════════════╗
║           LEGAL DOCUMENT AI — Interactive CLI            ║
║                                                          ║
║  Commands:  :doc   paste a new contract                  ║
║             :eval  run evaluation benchmark              ║
║             :clear clear current document                ║
║             :help  show this help                        ║
║             :quit  exit                                  ║
╚══════════════════════════════════════════════════════════╝
"""

HELP = """
Commands:
  :doc    — Replace the current document. Paste your contract text,
            then press Enter on a blank line to finish.
  :eval   — Run the 9-question benchmark against the current document.
  :clear  — Remove the current document (model answers from training only).
  :help   — Show this help message.
  :quit   — Exit the CLI.

Just type any question to ask it about the current document.

Routing indicators:
  [S] = small tier  (Llama 3.1 8B  — fast, cheap)
  [L] = large tier  (Llama 3.3 70B — smart, expensive)
  [M] = MoE tier    (Llama 4 Scout — balanced)
"""

TIER_ICONS = {"small": "[S]", "large": "[L]", "moe": "[M]"}


def read_multiline(prompt: str) -> str:
    """
    Read multiple lines of input until the user enters a blank line.
    Used for pasting contract text.
    """
    print(prompt)
    print("(Press Enter on a blank line when done)")
    lines = []
    while True:
        try:
            line = input()
            if line.strip() == "":
                break
            lines.append(line)
        except EOFError:
            break
    return "\n".join(lines)


def print_result(result) -> None:
    """Print a formatted analysis result."""
    tier_icon = TIER_ICONS.get(result.tier_used, "[?]")

    print()
    print(f"  {result.answer}")
    print()
    print(
        f"  {tier_icon} {result.model_id}  |  "
        f"{result.input_tokens}→{result.output_tokens} tokens  |  "
        f"${result.actual_cost_usd:.6f}  |  "
        f"{result.latency_seconds:.2f}s  |  "
        f"lang={result.detected_language} {result.language_multiplier}x"
    )
    print()


def show_document_status(document: str) -> None:
    """Print a one-line summary of the current document."""
    if document:
        words = len(document.split())
        preview = document.strip()[:60].replace("\n", " ")
        print(f'  [Document loaded: {words} words — "{preview}..."]')
    else:
        print("  [No document loaded — model will answer from training knowledge]")


def run_cli():
    analyzer = LegalAnalyzer()
    document = DEFAULT_CONTRACT
    session_cost = 0.0
    session_calls = 0

    print(BANNER)
    print("  Demo contract loaded. Ask a question or type :help")
    show_document_status(document)
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye.")
            break

        if not user_input:
            continue

        # ── Commands ────────────────────────────────────────────────────────────
        if user_input == ":quit":
            print(
                f"\nSession summary: {session_calls} queries, "
                f"${session_cost:.6f} total cost"
            )
            print("Goodbye.")
            break

        elif user_input == ":help":
            print(HELP)

        elif user_input == ":clear":
            document = ""
            print("  Document cleared.")
            print()

        elif user_input.startswith(":doc"):
            # Two modes:
            # :doc          — paste text (original behavior, works for short text)
            # :doc path     — load from a file (recommended for long contracts)
            parts = user_input.split(maxsplit=1)

            if len(parts) == 2:
                # File mode — :doc path\to\file.txt
                filepath = parts[1].strip()
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        new_doc = f.read()
                    document = new_doc
                    print(f"\n  Document loaded from file.")
                    show_document_status(document)
                except FileNotFoundError:
                    print(f"\n  File not found: {filepath}")
                except Exception as e:
                    print(f"\n  Error reading file: {e}")
            else:
                # Paste mode — original behavior
                new_doc = read_multiline("\nPaste your contract:")
                if new_doc.strip():
                    document = new_doc
                    print(f"\n  Document updated.")
                    show_document_status(document)
                else:
                    print("  No text received. Document unchanged.")
            print()

        elif user_input == ":eval":
            print("\nRunning evaluation benchmark...\n")
            # Temporarily re-enable INFO logging for eval output
            logging.getLogger("legal_ai").setLevel(logging.WARNING)
            report = run_evaluation(analyzer=analyzer, document=document)
            session_cost += report.total_cost_usd
            session_calls += report.total_questions
            print()

        # ── Regular question ─────────────────────────────────────────────────────
        else:
            try:
                force_tier = None
                query = user_input
                for tier_name in ["small", "large", "moe"]:
                    if user_input.lower().startswith(tier_name + ":"):
                        force_tier = tier_name
                        query = user_input[len(tier_name)+1:].strip()
                        break
                result = analyzer.analyze(
                    query=query,
                    document=document,
                    force_tier=force_tier,
                )
                print_result(result)
                session_cost += result.actual_cost_usd
                session_calls += 1

            except Exception as e:
                print(f"\n  Error: {e}\n")


if __name__ == "__main__":
    run_cli()
