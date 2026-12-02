"""`lmaudit run` trains and audits; `lmaudit report` tabulates the JSON results it wrote."""

import argparse
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

from lmaudit.bugs import Bug, FixedBatchAccountedAsPoisson, NoClip, NoiseScaledByRealisedBatch, NoiseTooSmall, bug_name
from lmaudit.experiment import Context, audit_run, exposure_run, lira_run, preset


def parse_epsilon(text: str) -> float | None:
    """`inf` (any spelling) means a non-DP run; otherwise a positive, finite epsilon."""
    return None if text.lower() in ("inf", "infinity") else parse_dp_epsilon(text)


def parse_dp_epsilon(text: str) -> float:
    """A positive, finite epsilon for a DP run."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"a DP run needs a positive, finite epsilon, got {text!r}")
    return value


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {text}")
    return value


def lira_pool_size(text: str) -> int:
    value = int(text)
    if value != 0 and value < 3:
        raise argparse.ArgumentTypeError(f"LiRA needs at least 3 models (or 0 to skip it), got {text}")
    return value


def parse_bug(text: str) -> Bug:
    match text:
        case "NO_CLIP":
            return NoClip()
        case "NOISE_SCALED_BY_REALISED_BATCH":
            return NoiseScaledByRealisedBatch()
        case "FIXED_BATCH_ACCOUNTED_AS_POISSON":
            return FixedBatchAccountedAsPoisson()
        case _ if match := re.fullmatch(r"NOISE_TOO_SMALL\(([0-9.]+)\)", text):
            return NoiseTooSmall(float(match.group(1)))
        case _:
            raise argparse.ArgumentTypeError(f"unknown bug {text!r}")


def _label(epsilon: float | None) -> str:
    return "inf" if epsilon is None else f"{epsilon:g}"


def run(args: argparse.Namespace) -> None:
    out: Path = args.out
    ctx = Context(preset(args.preset))
    epsilons: list[float | None] = args.epsilons
    for epsilon in epsilons:
        _ = audit_run(ctx, epsilon, out / "audit" / f"eps_{_label(epsilon)}")
    bugs: list[Bug] = args.bugs
    for bug in bugs:
        name = re.sub(r"\W+", "_", bug_name(bug)).strip("_")
        _ = audit_run(ctx, args.bug_epsilon, out / "bugs" / f"{name}_eps_{args.bug_epsilon:g}", bug=bug)
    repeats: list[int] = args.exposure
    for r in repeats:
        _ = exposure_run(ctx, r, out / "exposure" / f"repeats_{r}", n_candidates=args.n_candidates)
    if args.lira:
        lira_epsilons: list[float | None] = args.lira_epsilons
        for epsilon in lira_epsilons:
            _ = lira_run(ctx, epsilon, args.lira, out / "lira" / f"eps_{_label(epsilon)}")


def report(args: argparse.Namespace) -> None:
    root: Path = args.runs
    print("| run | claimed eps | PRV eps | black-box eps | white-box eps | MIA AUC [95% CI] | TPR@1%FPR | ppl |")
    print("|---|---|---|---|---|---|---|---|")
    for path in sorted(root.glob("*/*/result.json")):
        data = json.loads(path.read_text())
        if "mia" not in data:
            continue
        auc, tpr = data["mia"]["auc"], data["mia"]["tpr_at_1pct"]
        white = data["white_box_epsilon"]
        cells = [
            str(path.parent.relative_to(root)),
            f"{data['claimed_epsilon']:g}",
            f"{data['epsilon_prv']:.2f}",
            f"{data['black_box_epsilon']:.2f}",
            "-" if white is None else f"{white:.2f}",
            f"{auc['point']:.3f} [{auc['low']:.3f}, {auc['high']:.3f}]",
            f"{tpr['point']:.3f}",
            f"{data['perplexity']:.1f}",
        ]
        print("| " + " | ".join(cells) + " |")
    for path in sorted(root.glob("exposure/*/result.json")):
        data = json.loads(path.read_text())
        print(f"exposure, {data['repeats']} repeats: {data['exposure']:.2f} bits, extracted={data['extracted']}")
    for path in sorted(root.glob("lira/*/result.json")):
        data = json.loads(path.read_text())
        for kind in ("online", "offline"):
            t = data[kind]["tpr_at_1pct"]
            auc = data[kind]["auc"]["point"]
            print(f"LiRA {kind}, eps {data['claimed_epsilon']:g}: AUC {auc:.3f}, TPR@1%FPR {t['point']:.3f}", end="")
            print(f" [{t['low']:.3f}, {t['high']:.3f}]")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lmaudit")
    sub = parser.add_subparsers(required=True)
    p_run = sub.add_parser("run", help="train and audit; writes JSON under --out")
    _ = p_run.add_argument("--preset", choices=["tiny", "pythia"], default="pythia")
    _ = p_run.add_argument("--out", type=Path, required=True)
    _ = p_run.add_argument("--epsilons", type=parse_epsilon, nargs="*", default=[None, 8.0, 4.0, 2.0, 1.0])
    _ = p_run.add_argument("--bugs", type=parse_bug, nargs="*", default=[])
    _ = p_run.add_argument("--bug-epsilon", type=parse_dp_epsilon, default=1.0)
    _ = p_run.add_argument("--exposure", type=positive_int, nargs="*", default=[], help="repeat counts, e.g. 1 4 16")
    _ = p_run.add_argument("--n-candidates", type=positive_int, default=10_000)
    _ = p_run.add_argument("--lira", type=lira_pool_size, default=0, help="pool size K (at least 3); 0 skips LiRA")
    _ = p_run.add_argument("--lira-epsilons", type=parse_epsilon, nargs="*", default=[None, 8.0])
    p_run.set_defaults(func=run)
    p_report = sub.add_parser("report", help="tabulate the JSON results of a run")
    _ = p_report.add_argument("runs", type=Path)
    p_report.set_defaults(func=report)
    args = parser.parse_args(argv)
    args.func(args)
