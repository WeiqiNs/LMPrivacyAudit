"""The README figure, from the JSON files `lmaudit run` writes; nothing here trains or scores.

It is written twice, `hero-light.svg` and `hero-dark.svg`, each with a transparent background.

Usage: uv run python scripts/plots.py runs/pythia --out figures
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  the backend must be chosen before pyplot is imported
from matplotlib.lines import Line2D  # noqa: E402  imported after the backend is chosen

from lmaudit.experiment import Json, load_seeds  # noqa: E402  imported after the backend is chosen


@dataclass(frozen=True, slots=True)
class Theme:
    name: str
    ink: str
    muted: str
    grid: str
    blue: str
    orange: str


THEMES = (
    Theme("light", ink="#1f2328", muted="#59636e", grid="#d8dee4", blue="#257de0", orange="#f47230"),
    Theme("dark", ink="#e6edf3", muted="#9198a1", grid="#30363d", blue="#338ced", orange="#e76624"),
)
BUG_LABELS = {
    "NO_CLIP": "no clipping",
    "NOISE_TOO_SMALL(0.1)": "noise 10× too small",
    "NOISE_SCALED_BY_REALISED_BATCH": "noise scaled by realised batch",
    "FIXED_BATCH_ACCOUNTED_AS_POISSON": "fixed batches, Poisson accounting",
}


def style(theme: Theme) -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": theme.ink,
            "axes.labelcolor": theme.muted,
            "axes.edgecolor": theme.grid,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": theme.muted,
            "ytick.color": theme.muted,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "grid.color": theme.grid,
            "grid.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "svg.hashsalt": "lmaudit",  # reproducible element ids
        }
    )


def hero(correct: list[list[Json]], bugs: list[list[Json]], out: Path, theme: Theme) -> None:
    """One row per DP run: each seed's white-box lower bound (dots) against the claimed epsilon (tick)."""
    correct = sorted(correct, key=lambda rs: -rs[0]["claimed_epsilon"])
    bugs = sorted(bugs, key=lambda rs: -max(r["white_box_epsilon"] for r in rs))
    rows = [(f"correct, ε = {rs[0]['claimed_epsilon']:g}", rs, theme.blue) for rs in correct]
    rows += [("bug: " + BUG_LABELS.get(str(rs[0]["bug"]), str(rs[0]["bug"])), rs, theme.orange) for rs in bugs]
    fig, ax = plt.subplots(figsize=(8, 0.46 * len(rows) + 0.6))
    ys = [i + (0.5 if i >= len(correct) else 0) for i in range(len(rows))]
    right = 1.04 * max(max(r["epsilon_prv"], r["white_box_epsilon"]) for _, rs, _ in rows for r in rs)
    for y, (_, rs, color) in zip(ys, rows, strict=True):
        claimed = rs[0]["epsilon_prv"]
        bounds = [r["white_box_epsilon"] for r in rs]
        _ = ax.plot([claimed, claimed], [y - 0.34, y + 0.34], color=theme.ink, lw=2.5, solid_capstyle="butt")
        _ = ax.plot(bounds, [y] * len(bounds), "o", color=color, markersize=9, alpha=0.6, mew=0, clip_on=False)
        above = sum(b > r["epsilon_prv"] for b, r in zip(bounds, rs, strict=True))
        _ = ax.text(right * 1.03, y, f"{above} of {len(rs)}", va="center", color=theme.ink)
    _ = ax.text(right * 1.03, -0.85, "above claim", va="center", color=theme.muted, fontsize=10)
    _ = ax.set_yticks(ys, [label for label, _, _ in rows], color=theme.ink)
    _ = ax.set(xlim=(0, right), ylim=(ys[-1] + 0.6, -0.6), xlabel="ε")
    ax.tick_params(axis="y", pad=12)
    ax.grid(visible=False, axis="y")
    ax.spines["left"].set_visible(False)
    handles = [
        Line2D([], [], marker="|", color=theme.ink, ls="", markersize=14, mew=2.5, label="claimed ε"),
        Line2D(
            [], [], marker="o", color=theme.blue, ls="", markersize=9, mew=0, label="audit lower bound, correct code"
        ),
        Line2D(
            [], [], marker="o", color=theme.orange, ls="", markersize=9, mew=0, label="audit lower bound, planted bug"
        ),
    ]
    _ = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.36, 1.05), ncols=3, handletextpad=0.3)
    fig.savefig(out / f"hero-{theme.name}.svg", transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("runs", type=Path)
    _ = parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    audits = list(load_seeds(args.runs, ("audit",)).values())
    bugs = list(load_seeds(args.runs, ("bugs",)).values())
    for theme in THEMES:
        style(theme)
        hero([rs for rs in audits if math.isfinite(rs[0]["claimed_epsilon"])], bugs, out, theme)


if __name__ == "__main__":
    main()
