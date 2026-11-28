"""Figures from the JSON files `lmaudit run` writes; nothing here trains or scores.

Usage: uv run python scripts/plots.py runs/pythia --out figures
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  the backend must be chosen before pyplot is imported

type Json = dict[str, Any]  # pyright: ignore[reportExplicitAny]  parsed JSON is dynamically typed


def load(root: Path, pattern: str) -> list[Json]:
    return [json.loads(p.read_text()) for p in sorted(root.glob(pattern))]


def hero(audits: list[Json], bugs: list[Json], out: Path) -> None:
    """Empirical epsilon lower bound against the accountant's epsilon: above y = x means the claim is false."""
    fig, ax = plt.subplots(figsize=(5, 5))
    dp = [a for a in audits if math.isfinite(a["claimed_epsilon"])]
    top = max([a["epsilon_prv"] for a in dp + bugs] + [b["white_box_epsilon"] or 0 for b in bugs] + [1.0]) * 1.1
    _ = ax.plot([0, top], [0, top], "k--", lw=1, label="y = x")
    _ = ax.scatter([a["epsilon_prv"] for a in dp], [a["black_box_epsilon"] for a in dp], marker="o", label="black-box")
    _ = ax.scatter([a["epsilon_prv"] for a in dp], [a["white_box_epsilon"] for a in dp], marker="s", label="white-box")
    for b in bugs:
        _ = ax.scatter(b["epsilon_prv"], b["white_box_epsilon"], marker="x", s=60, label=f"bug: {b['bug']}")
    _ = ax.set(xlabel="accountant epsilon (PRV)", ylabel="empirical epsilon lower bound (95%)", xlim=(0, top))
    _ = ax.set_ylim(0, top)
    _ = ax.legend(fontsize=7)
    fig.savefig(out / "hero.png", dpi=150, bbox_inches="tight")


def rocs(audits: list[Json], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    for a in sorted(audits, key=lambda a: -a["claimed_epsilon"]):
        mia = a["mia"]
        label = f"eps = {a['claimed_epsilon']:g}, AUC {mia['auc']['point']:.3f}"
        _ = ax.plot(mia["fpr"], mia["tpr"], label=label)
    _ = ax.plot([1e-4, 1], [1e-4, 1], "k--", lw=1)
    _ = ax.set(xscale="log", yscale="log", xlabel="FPR", ylabel="TPR", xlim=(1e-3, 1), ylim=(1e-3, 1))
    _ = ax.legend(fontsize=7)
    fig.savefig(out / "roc.png", dpi=150, bbox_inches="tight")


def perplexity(audits: list[Json], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    finite = sorted((a for a in audits if math.isfinite(a["claimed_epsilon"])), key=lambda a: a["claimed_epsilon"])
    _ = ax.plot([a["claimed_epsilon"] for a in finite], [a["perplexity"] for a in finite], "o-", label="DP-SGD")
    for a in audits:
        if not math.isfinite(a["claimed_epsilon"]):
            _ = ax.axhline(a["perplexity"], color="k", ls="--", lw=1, label="non-DP")
    _ = ax.set(xscale="log", xlabel="epsilon", ylabel="non-member perplexity")
    _ = ax.legend()
    fig.savefig(out / "perplexity.png", dpi=150, bbox_inches="tight")


def exposure(results: list[Json], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    results = sorted(results, key=lambda r: r["repeats"])
    _ = ax.plot([r["repeats"] for r in results], [r["exposure"] for r in results], "o-")
    if results:
        _ = ax.axhline(results[0]["max_exposure"], color="k", ls="--", lw=1, label="maximum (rank 1)")
    _ = ax.set(xscale="log", xlabel="copies of the secret in training (non-DP)", ylabel="exposure (bits)")
    _ = ax.legend()
    fig.savefig(out / "exposure.png", dpi=150, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("runs", type=Path)
    _ = parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root: Path = args.runs
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    audits = load(root, "audit/*/result.json")
    hero(audits, load(root, "bugs/*/result.json"), out)
    rocs(audits, out)
    perplexity(audits, out)
    exposure(load(root, "exposure/*/result.json"), out)


if __name__ == "__main__":
    main()
