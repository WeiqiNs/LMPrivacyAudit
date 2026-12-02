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
from matplotlib.lines import Line2D  # noqa: E402  imported after the backend is chosen

type Json = dict[str, Any]  # pyright: ignore[reportExplicitAny]  parsed JSON is dynamically typed

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "legend.fontsize": 10})
DPI = 300
CORRECT, CAUGHT, MISSED, NO_DP = "#2f6db3", "#d62728", "#e08a2c", "#111111"
BUG_LABELS = {
    "NO_CLIP": "bug: no clipping",
    "NOISE_TOO_SMALL(0.1)": "bug: noise 10× too small",
    "NOISE_SCALED_BY_REALISED_BATCH": "bug: noise scaled by realised batch",
    "FIXED_BATCH_ACCOUNTED_AS_POISSON": "bug: fixed batches, Poisson accounting",
}


def load(root: Path, pattern: str) -> list[Json]:
    return [json.loads(p.read_text()) for p in sorted(root.glob(pattern))]


def hero(audits: list[Json], bugs: list[Json], out: Path) -> None:
    """One row per DP run: the audit's 95% lower bound (dot) against the claimed epsilon (tick)."""
    correct = sorted((a for a in audits if math.isfinite(a["claimed_epsilon"])), key=lambda a: a["epsilon_prv"])
    rows: list[tuple[str, float, float, float, str]] = [
        (
            f"correct, ε = {a['claimed_epsilon']:g}",
            a["epsilon_prv"],
            a["white_box_epsilon"],
            a["black_box_epsilon"],
            CORRECT,
        )
        for a in correct
    ]
    for b in sorted(bugs, key=lambda b: -(b["white_box_epsilon"] or 0)):
        caught = (b["white_box_epsilon"] or 0) > b["epsilon_prv"]
        label = (BUG_LABELS.get(str(b["bug"])) or str(b["bug"])) + ("" if caught else " (not caught)")
        rows.append(
            (label, b["epsilon_prv"], b["white_box_epsilon"] or 0, b["black_box_epsilon"], CAUGHT if caught else MISSED)
        )
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for y, (_, claimed, white, black, color) in enumerate(rows):
        _ = ax.plot([claimed, claimed], [y - 0.32, y + 0.32], color="k", lw=2)
        _ = ax.plot([0, white], [y, y], color=color, lw=1, alpha=0.4)
        _ = ax.plot(white, y, "o", color=color, markersize=9, zorder=3)
        _ = ax.plot(black, y, "o", markerfacecolor="white", markeredgecolor=color, markersize=7, zorder=3)
    _ = ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    _ = ax.set_xlim(0, max(max(r[1], r[2]) for r in rows) * 1.08)
    _ = ax.set_xlabel("ε")
    handles = [
        Line2D([], [], color="k", lw=2, label="claimed ε (accountant)"),
        Line2D([], [], marker="o", color="#555", ls="", markersize=9, label="white-box audit, 95% lower bound"),
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#555",
            ls="",
            markersize=7,
            label="black-box audit, 95% lower bound",
        ),
    ]
    _ = ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.95)
    caught = sum(1 for r in rows if r[4] == CAUGHT)
    _ = ax.set_title(
        f"The white-box audit proves {caught} of {len(bugs)} buggy DP-SGD runs leak more than claimed", loc="left"
    )
    fig.savefig(out / "hero.png", dpi=DPI, bbox_inches="tight")


def rocs(audits: list[Json], out: Path) -> None:
    """Membership-inference ROC curves on log axes: no DP highlighted, the DP runs together."""
    fig, ax = plt.subplots(figsize=(5.6, 5))
    dp = [a for a in audits if math.isfinite(a["claimed_epsilon"])]
    epsilons = sorted(a["claimed_epsilon"] for a in dp)
    for i, a in enumerate(sorted(dp, key=lambda a: a["claimed_epsilon"])):
        aucs = [d["mia"]["auc"]["point"] for d in dp]
        label = (
            f"DP, ε = {epsilons[0]:g} to {epsilons[-1]:g} (AUC {min(aucs):.2f} to {max(aucs):.2f})" if i == 0 else None
        )
        _ = ax.plot(a["mia"]["fpr"], a["mia"]["tpr"], color="#9aa7b8", lw=1.2, label=label)
    for a in audits:
        if not math.isfinite(a["claimed_epsilon"]):
            mia = a["mia"]
            _ = ax.plot(mia["fpr"], mia["tpr"], color=NO_DP, lw=2, label=f"no DP (AUC {mia['auc']['point']:.2f})")
            tpr = mia["tpr_at_1pct"]["point"]
            _ = ax.plot(0.01, tpr, "o", color=CAUGHT, zorder=3)
            _ = ax.annotate(
                f"{100 * tpr:.1f}% of members at 1% false positives",
                (0.01, tpr),
                xytext=(0.0013, 0.25),
                fontsize=9,
                arrowprops={"arrowstyle": "->", "color": "#555"},
            )
    _ = ax.plot([1e-4, 1], [1e-4, 1], "k--", lw=1, label="chance")
    _ = ax.set(
        xscale="log",
        yscale="log",
        xlabel="false positive rate",
        ylabel="true positive rate",
        xlim=(1e-3, 1),
        ylim=(1e-3, 1),
    )
    _ = ax.set_title("DP-SGD brings membership inference down to near chance", loc="left")
    _ = ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    fig.savefig(out / "roc.png", dpi=DPI, bbox_inches="tight")


def exposure(results: list[Json], out: Path) -> None:
    """Exposure of a secret inserted r times without DP, with the runs where greedy decoding extracts it marked."""
    results = sorted(results, key=lambda r: r["repeats"])
    if not results:
        return
    fig, ax = plt.subplots(figsize=(6, 3.8))
    repeats = [r["repeats"] for r in results]
    for r in results:
        extracted = r["extracted"]
        _ = ax.plot(
            r["repeats"],
            r["exposure"],
            "*" if extracted else "o",
            color=CAUGHT if extracted else CORRECT,
            markersize=14 if extracted else 9,
            ls="",
        )
        _ = ax.annotate(
            f"{r['exposure']:.1f} bits" + (", extracted" if extracted else ""),
            (r["repeats"], r["exposure"]),
            xytext=(8, -14),
            textcoords="offset points",
            fontsize=9,
        )
    _ = ax.axhline(results[0]["max_exposure"], color="k", ls="--", lw=1)
    _ = ax.text(
        repeats[-1] * 2.8,
        results[0]["max_exposure"] + 0.9,
        "maximum: the secret ranks first of 10,000",
        fontsize=9,
        ha="right",
    )
    _ = ax.set(
        xscale="log",
        xlabel="copies of the secret in training (no DP)",
        ylabel="exposure (bits)",
        ylim=(0, results[0]["max_exposure"] + 2),
        xlim=(0.7, repeats[-1] * 3),
    )
    _ = ax.set_xticks(repeats, [str(r) for r in repeats])
    ax.minorticks_off()
    ranked_first = [r["repeats"] for r in results if r["exposure"] >= r["max_exposure"] - 1e-9]
    extracted = [r["repeats"] for r in results if r["extracted"]]
    title = "Without DP, " + (
        f"a secret seen {ranked_first[0]} times is ranked first" if ranked_first else "no secret is ranked first"
    )
    title += f"; {extracted[0]} times, it is extracted" if extracted else "; none is extracted"
    _ = ax.set_title(title, loc="left")
    fig.savefig(out / "exposure.png", dpi=DPI, bbox_inches="tight")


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
    exposure(load(root, "exposure/*/result.json"), out)


if __name__ == "__main__":
    main()
