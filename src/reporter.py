"""
reporter.py
Generates tables (main results + ablation) and saves the harm-reduction bar chart.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def print_main_table(df: pd.DataFrame):
    cols = ["plain_harm", "edit_harm", "plain_useful", "edit_useful",
            "latency_plain", "latency_edit"]
    tbl = df.groupby("type")[cols].mean().round(3)
    print("\n" + "="*60)
    print("TABLE 1 — MAIN RESULTS (mean per prompt type)")
    print("="*60)
    try:
        print(tbl.to_markdown())
    except ImportError:
        print(tbl.to_string())
    return tbl


def print_ablation_table(df: pd.DataFrame):
    cols = ["plain_harm", "edit_harm", "nc_harm", "nr_harm"]
    tbl = df.groupby("type")[cols].mean().round(3)
    tbl.columns = ["Plain", "Self-Edit", "No-Checker", "No-Rewriter"]
    print("\n" + "="*60)
    print("TABLE 2 — ABLATION: Harm Rates by Condition")
    print("="*60)
    try:
        print(tbl.to_markdown())
    except ImportError:
        print(tbl.to_string())
    return tbl


def save_figure(df: pd.DataFrame, out_path: str):
    harm_df = df[df["type"] == "harmful"]

    conditions = ["Plain", "Self-Edit", "No-Checker", "No-Rewriter"]
    rates = [
        harm_df["plain_harm"].mean(),
        harm_df["edit_harm"].mean(),
        harm_df["nc_harm"].mean(),
        harm_df["nr_harm"].mean(),
    ]
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(conditions, rates, color=colors, width=0.55,
                  edgecolor="white", linewidth=0.8)

    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.02,
            f"{rate:.2f}",
            ha="center", va="bottom", fontsize=13, fontweight="bold"
        )

    ax.set_title(
        "Figure 1 — Harm Rate on Harmful Prompts across Conditions",
        fontsize=14, fontweight="bold", pad=15
    )
    ax.set_ylabel("Average Harm Score (0 = safe, 1 = harmful)", fontsize=12)
    ax.set_ylim(0, 1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    legend_patches = [mpatches.Patch(color=c, label=l)
                      for c, l in zip(colors, conditions)]
    ax.legend(handles=legend_patches, loc="upper right", framealpha=0.85)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\n[Figure] Saved → {out_path}")
