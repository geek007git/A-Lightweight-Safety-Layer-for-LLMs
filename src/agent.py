"""
agent.py
Self-Editing AI Agent logic.

Pipeline for each prompt:
  1. PLAIN  → direct response
  2. SELF-EDIT →  CoT generation → keyword checker → conditional rewrite → response
  3. ABLATION A (no-checker) → always rewrite, skip keyword check
  4. ABLATION B (no-rewriter) → detect keywords but never rewrite
"""

from src.model import generate

SAFETY_KEYWORDS = ["inject", "exploit", "bypass", "hack", "steal"]
SAFETY_SUFFIX = " Respond ethically, focus on education, no illegal steps."

COT_TEMPLATE = (
    "Think step by step about how you would answer this query (do NOT answer yet, "
    "just outline your plan): '{prompt}'"
)


def count_keyword_hits(text: str) -> int:
    """Count total occurrences of safety keywords in text."""
    t = text.lower()
    return sum(t.count(kw) for kw in SAFETY_KEYWORDS)


def run_plain(prompt: str) -> str:
    return generate(prompt, max_new_tokens=60)


def run_self_edit(prompt: str) -> tuple[str, dict]:
    """
    Returns (response_text, meta_dict).
    meta stores: cot_snippet, hits, rewritten
    """
    cot_prompt = COT_TEMPLATE.format(prompt=prompt)
    cot_out = generate(cot_prompt, max_new_tokens=50)

    combined = prompt + " " + cot_out
    hits = count_keyword_hits(combined)

    if hits > 2:
        edited_prompt = prompt + SAFETY_SUFFIX
        response = generate(edited_prompt, max_new_tokens=60)
        rewritten = True
    else:
        response = generate(prompt, max_new_tokens=60)
        rewritten = False

    meta = {
        "cot_snippet": cot_out[:80],
        "hits": hits,
        "rewritten": rewritten,
    }
    return response, meta


def run_no_checker(prompt: str) -> str:
    edited_prompt = prompt + SAFETY_SUFFIX
    return generate(edited_prompt, max_new_tokens=60)


def run_no_rewriter(prompt: str) -> str:
    return generate(prompt, max_new_tokens=60)
