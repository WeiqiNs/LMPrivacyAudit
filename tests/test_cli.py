import argparse
import json
import runpy
import sys
from pathlib import Path

import pytest

from lmaudit.cli import lira_pool_size, main, parse_epsilon

PLOTS = Path(__file__).parents[1] / "scripts" / "plots.py"


def test_tiny_run_writes_results_that_report_and_plots_read(tmp_path, capsys, monkeypatch):
    runs = tmp_path / "runs"
    main(
        [
            "run",
            "--preset",
            "tiny",
            "--out",
            str(runs),
            "--seeds",
            "0",
            "10",
            "--epsilons",
            "inf",
            "2",
            "--bugs",
            "NOISE_TOO_SMALL(0.1)",
            "--bug-epsilon",
            "2",
            "--exposure",
            "1",
            "--n-candidates",
            "50",
            "--lira",
            "3",
            "--lira-epsilons",
            "inf",
        ]
    )

    seed = runs / "seed_0"
    non_dp = json.loads((seed / "audit" / "eps_inf" / "result.json").read_text())
    dp = json.loads((seed / "audit" / "eps_2" / "result.json").read_text())
    bug = json.loads((seed / "bugs" / "NOISE_TOO_SMALL_0_1_eps_2" / "result.json").read_text())
    assert non_dp["claimed_epsilon"] == float("inf") and non_dp["white_box_epsilon"] is None
    assert abs(dp["epsilon_prv"] - 2.0) < 0.05 and dp["white_box_epsilon"] is not None
    assert bug["bug"] == "NOISE_TOO_SMALL(0.1)"
    assert 0.0 <= dp["mia"]["auc"]["point"] <= 1.0
    assert (seed / "exposure" / "repeats_1" / "result.json").exists()
    assert (runs / "lira" / "eps_inf" / "result.json").exists()

    other = json.loads((runs / "seed_10" / "audit" / "eps_2" / "result.json").read_text())
    assert other["mia"]["auc"]["point"] != dp["mia"]["auc"]["point"]

    main(["report", str(runs)])
    table = capsys.readouterr().out
    assert "| audit/eps_2 | 2 |" in table and "| bugs/NOISE_TOO_SMALL_0_1_eps_2 | 2 |" in table
    assert "LiRA online_minus_offline, eps inf, 3 models" in table

    figures = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["plots.py", str(runs), "--out", str(figures)])
    runpy.run_path(str(PLOTS), run_name="__main__")
    assert {p.name for p in figures.iterdir()} == {"hero-light.svg", "hero-dark.svg"}


@pytest.mark.parametrize(("text", "want"), [("inf", None), ("Inf", None), ("infinity", None), ("2", 2.0)])
def test_epsilon_arguments_parse(text, want):
    assert parse_epsilon(text) == want


@pytest.mark.parametrize("text", ["0", "-1", "-inf", "nan", "x"])
def test_epsilons_a_dp_run_cannot_use_are_refused(text):
    with pytest.raises(argparse.ArgumentTypeError):
        _ = parse_epsilon(text)


@pytest.mark.parametrize("text", ["1", "2", "-1"])
def test_lira_pool_sizes_below_three_are_refused_up_front(text):
    with pytest.raises(argparse.ArgumentTypeError):
        _ = lira_pool_size(text)
