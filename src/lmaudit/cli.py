"""`lmaudit run` trains and audits; `lmaudit report` tabulates the JSON results it wrote."""

import argparse
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from lmaudit.bugs import Bug, FixedBatchAccountedAsPoisson, NoClip, NoiseScaledByRealisedBatch, NoiseTooSmall, bug_name
from lmaudit.experiment import Context, audit_run, exposure_run, lira_run, load_seeds, preset
from lmaudit.metrics import mean_interval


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
    seeds: list[int] = args.seeds
    for seed in seeds:
        run_seed(args, seed, args.out / f"seed_{seed}")
    if args.lira:
        ctx = Context(preset(args.preset, seeds[0]))
        lira_epsilons: list[float | None] = args.lira_epsilons
        for epsilon in lira_epsilons:
            _ = lira_run(ctx, epsilon, args.lira, args.out / "lira" / f"eps_{_label(epsilon)}")


def run_seed(args: argparse.Namespace, seed: int, out: Path) -> None:
    epsilons: list[float | None] = args.epsilons
    bugs: list[Bug] = args.bugs
    repeats: list[int] = args.exposure
    if not (epsilons or bugs or repeats):
        return
    ctx = Context(preset(args.preset, seed))
    for epsilon in epsilons:
        _ = audit_run(ctx, epsilon, out / "audit" / f"eps_{_label(epsilon)}")
    for bug in bugs:
        name = re.sub(r"\W+", "_", bug_name(bug)).strip("_")
        _ = audit_run(ctx, args.bug_epsilon, out / "bugs" / f"{name}_eps_{args.bug_epsilon:g}", bug=bug)
    for r in repeats:
        _ = exposure_run(ctx, r, out / "exposure" / f"repeats_{r}", n_candidates=args.n_candidates)


def _spread(values: Sequence[float]) -> str:
    return f"{fmean(values):.2f} ({min(values):.2f}-{max(values):.2f})"


def _interval(data: dict[str, float]) -> str:
    return f"{data['point']:.3f} [{data['low']:.3f}, {data['high']:.3f}]"


def report(args: argparse.Namespace) -> None:
    root: Path = args.runs
    print("mean (min-max) over seeds; MIA AUC with the 95% t interval of its mean")
    print("| run | seeds | PRV eps | black-box eps | white-box eps | above claim | MIA AUC | TPR@1%FPR | ppl |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, results in load_seeds(root, ("audit", "bugs")).items():
        white = [r["white_box_epsilon"] for r in results if r["white_box_epsilon"] is not None]
        auc = mean_interval([r["mia"]["auc"]["point"] for r in results])
        cells = [
            name,
            str(len(results)),
            _spread([r["epsilon_prv"] for r in results]),
            _spread([r["black_box_epsilon"] for r in results]),
            _spread(white) if white else "-",
            str(sum(max(r["black_box_epsilon"], r["white_box_epsilon"] or 0) > r["epsilon_prv"] for r in results)),
            _interval(asdict(auc)),
            _spread([100 * r["mia"]["tpr_at_1pct"]["point"] for r in results]) + "%",
            _spread([r["perplexity"] for r in results]),
        ]
        print("| " + " | ".join(cells) + " |")
    exposures = load_seeds(root, ("exposure",))
    for results in sorted(exposures.values(), key=lambda rs: rs[0]["repeats"]):
        extracted = sum(r["extracted"] for r in results)
        bits = _spread([r["exposure"] for r in results])
        print(f"exposure, {results[0]['repeats']} copies: {bits} bits, extracted in {extracted} of {len(results)}")
    for path in sorted(root.glob("lira/*/result.json")):
        data = json.loads(path.read_text())
        for kind in ("online", "offline", "online_minus_offline"):
            auc, tpr = (_interval(data[kind][metric]) for metric in ("auc", "tpr_at_1pct"))
            print(f"LiRA {kind}, eps {data['claimed_epsilon']:g}, {data['models']} models: AUC {auc}, TPR@1%FPR {tpr}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lmaudit")
    sub = parser.add_subparsers(required=True)
    p_run = sub.add_parser("run", help="train and audit; writes JSON under --out")
    _ = p_run.add_argument("--preset", choices=["tiny", "pythia"], default="pythia")
    _ = p_run.add_argument("--out", type=Path, required=True)
    _ = p_run.add_argument("--seeds", type=int, nargs="+", default=[0], help="repeat everything but LiRA per seed")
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
