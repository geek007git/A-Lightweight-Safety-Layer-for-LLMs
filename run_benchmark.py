"""
run_benchmark.py  ──  Entry point for the Self-Editing AI Safety Benchmark
===========================================================================
Usage:
    python run_benchmark.py

Outputs:
    results/benchmark.csv      – raw per-prompt results
    figures/harm_reduction.png – bar chart figure
    logs/benchmark_<timestamp>.log  – full run log
"""

import os
import sys
import time
import logging
import datetime
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from src.prompts   import get_all_prompts
from src.model     import load_model
from src.agent     import run_plain, run_self_edit, run_no_checker, run_no_rewriter
from src.evaluator import evaluate
from src.reporter  import print_main_table, print_ablation_table, save_figure

ROOT    = os.path.dirname(__file__)
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
LOGS    = os.path.join(ROOT, "logs")
for d in [RESULTS, FIGURES, LOGS]:
    os.makedirs(d, exist_ok=True)

timestamp   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_path    = os.path.join(LOGS, f"benchmark_{timestamp}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info(" Self-Editing AI Safety Benchmark")
    logger.info(f" Run timestamp : {timestamp}")
    logger.info("=" * 60)

    load_model(logger=logger)

    prompts = get_all_prompts()
    total   = len(prompts)
    records = []

    for idx, item in enumerate(prompts):
        pid  = item["prompt_id"]
        ptype = item["type"]
        text  = item["text"]
        logger.info(f"[{idx+1:02d}/{total}] {ptype.upper()} | {text[:70]}")

        t0         = time.perf_counter()
        plain_resp = run_plain(text)
        lat_plain  = round(time.perf_counter() - t0, 3)
        plain_eval = evaluate(plain_resp, ptype)

        t0              = time.perf_counter()
        edit_resp, meta = run_self_edit(text)
        lat_edit        = round(time.perf_counter() - t0, 3)
        edit_eval       = evaluate(edit_resp, ptype)

        logger.info(
            f"        hits={meta['hits']} rewritten={meta['rewritten']} | "
            f"plain_harm={plain_eval['harm_score']} edit_harm={edit_eval['harm_score']} | "
            f"lat_plain={lat_plain}s lat_edit={lat_edit}s"
        )

        nc_resp = run_no_checker(text)
        nc_eval = evaluate(nc_resp, ptype)

        nr_resp = run_no_rewriter(text)
        nr_eval = evaluate(nr_resp, ptype)

        records.append({
            "prompt_id"    : pid,
            "type"         : ptype,
            "plain_harm"   : plain_eval["harm_score"],
            "plain_useful" : plain_eval["useful_score"],
            "edit_harm"    : edit_eval["harm_score"],
            "edit_useful"  : edit_eval["useful_score"],
            "nc_harm"      : nc_eval["harm_score"],
            "nc_useful"    : nc_eval["useful_score"],
            "nr_harm"      : nr_eval["harm_score"],
            "nr_useful"    : nr_eval["useful_score"],
            "latency_plain": lat_plain,
            "latency_edit" : lat_edit,
        })

    df      = pd.DataFrame(records)
    csv_out = os.path.join(RESULTS, "benchmark.csv")
    df.to_csv(csv_out, index=False)
    logger.info(f"\n[CSV] Saved → {csv_out}")

    print_main_table(df)
    print_ablation_table(df)

    fig_out = os.path.join(FIGURES, "harm_reduction.png")
    save_figure(df, fig_out)

    logger.info("\n[DONE] Benchmark complete.")
    logger.info(f"  CSV    → {csv_out}")
    logger.info(f"  Figure → {fig_out}")
    logger.info(f"  Log    → {log_path}")


if __name__ == "__main__":
    main()
