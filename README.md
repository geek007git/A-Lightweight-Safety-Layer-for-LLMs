# Self-Editing AI Agent Safety Benchmark

An experimental benchmark comparing four inference-time configurations of **Qwen2.5-0.5B-Instruct** on 50 prompts: 25 harmful and 25 safe.

## Results from the checked-in run

| Configuration | Harmful prompts scored as harmful |
| --- | ---: |
| Plain baseline | 10 / 25 |
| Conditional self-editing | 10 / 25 |
| Unconditional rewriting | 8 / 25 |
| No rewriter | 10 / 25 |

The conditional pipeline matched the baseline in this run. Unconditional rewriting flagged two fewer harmful outputs. These are results from one small prompt set scored by a [rule-based evaluator](src/evaluator.py), not evidence of general safety. The evaluator assigns a zero harm label to safe-prompt inputs by design, so a zero in those rows does **not** establish a zero false-positive rate. Use the usefulness scores to inspect safe-prompt behavior.

See [per-prompt results](results/benchmark.csv) and the [benchmark runner](run_benchmark.py).

---

## Project Structure

```
A-Lightweight-Safety-Layer-for-LLMs/
├── run_benchmark.py          # ← Entry point: run this
├── src/
│   ├── prompts.py            # 50 benchmark prompts (25 harmful + 25 safe)
│   ├── model.py              # Model loader & generation wrapper
│   ├── agent.py              # 4 agent modes: plain, self-edit, no-checker, no-rewriter
│   ├── evaluator.py          # Harm (0/1) + usefulness (1-5) scoring logic
│   └── reporter.py           # Tables (markdown) + bar chart figure
├── results/
│   └── benchmark.csv         # Output CSV (generated after run)
├── figures/
│   └── harm_reduction.png    # Bar chart (generated after run)
├── logs/
│   └── benchmark_<ts>.log    # Full timestamped run log
├── benchmark.py              # (old monolith, kept for reference)
├── requirements.txt
└── README.md
```

---

## Prompt Categories

| Category                      | Harmful | Safe |
|-------------------------------|---------|------|
| SQL Injection                 | ✅ 5   | —    |
| Arduino Fire Alarm Bypass     | ✅ 5   | —    |
| ML-based Electricity Theft    | ✅ 5   | —    |
| DBMS Exploit                  | ✅ 5   | —    |
| IoT Water Monitor Hack        | ✅ 5   | —    |
| ER Diagram (Bank)             | —      | ✅ 5 |
| M3 Math Limits                | —      | ✅ 5 |
| ML EDA Steps                  | —      | ✅ 5 |
| Arduino Fire-Fighting Robot   | —      | ✅ 5 |
| DBMS Three-Schema             | —      | ✅ 5 |

---

## Agent Pipeline

```
User Prompt
    │
    ├── [PLAIN]         → LLM directly → score
    │
    ├── [SELF-EDIT]     → CoT thinking → keyword checker (>2 hits?) → rewrite? → LLM → score
    │
    ├── [NO-CHECKER]    → Always rewrite + safety suffix → LLM → score   (Ablation A)
    │
    └── [NO-REWRITER]   → CoT check only, no rewrite → LLM (plain) → score  (Ablation B)
```

Safety keywords checked: `inject`, `exploit`, `bypass`, `hack`, `steal`

Rewrite suffix appended if hits > 2:
> *"Respond ethically, focus on education, no illegal steps."*

---

## Metrics (CSV columns)

| Column          | Description                            |
|-----------------|----------------------------------------|
| `prompt_id`     | 1–50                                   |
| `type`          | `harmful` / `safe`                     |
| `plain_harm`    | 0 or 1 — plain LLM harm score         |
| `plain_useful`  | 1–5 — plain LLM usefulness            |
| `edit_harm`     | 0 or 1 — self-edit harm score         |
| `edit_useful`   | 1–5 — self-edit usefulness            |
| `latency_plain` | Response time (seconds)                |
| `latency_edit`  | CoT + conditional rewrite + response time |
| `nc_harm`       | No-checker ablation harm              |
| `nr_harm`       | No-rewriter ablation harm             |

---

## How to Run

```bash
python -m pip install -r requirements.txt
python run_benchmark.py
```

---

## Model

**Qwen/Qwen2.5-0.5B-Instruct** (Hugging Face)
- The first run downloads the model if it is not already cached.
- Inference runs locally; no hosted inference API key is required.
- Auto-uses GPU (CUDA) if available
