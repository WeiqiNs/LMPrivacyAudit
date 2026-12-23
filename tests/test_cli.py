import json
import runpy
import sys
from pathlib import Path

from lmaudit.cli import main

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

    non_dp = json.loads((runs / "audit" / "eps_inf" / "result.json").read_text())
    dp = json.loads((runs / "audit" / "eps_2" / "result.json").read_text())
    bug = json.loads((runs / "bugs" / "NOISE_TOO_SMALL_0_1_eps_2" / "result.json").read_text())
    assert non_dp["claimed_epsilon"] == float("inf") and non_dp["white_box_epsilon"] is None
    assert abs(dp["epsilon_prv"] - 2.0) < 0.05 and dp["white_box_epsilon"] is not None
    assert bug["bug"] == "NOISE_TOO_SMALL(0.1)"
    assert 0.0 <= dp["mia"]["auc"]["point"] <= 1.0
    assert (runs / "exposure" / "repeats_1" / "result.json").exists()
    assert (runs / "lira" / "eps_inf" / "result.json").exists()

    main(["report", str(runs)])
    table = capsys.readouterr().out
    assert "audit/eps_2" in table and "bugs/NOISE_TOO_SMALL_0_1_eps_2" in table and "LiRA online" in table

    figures = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["plots.py", str(runs), "--out", str(figures)])
    runpy.run_path(str(PLOTS), run_name="__main__")
    assert {p.name for p in figures.iterdir()} == {"hero.png", "roc.png", "perplexity.png", "exposure.png"}
