"""Short GPU runs on Pythia-160M and BBC News 2024-06; run with `uv run pytest -m gpu`."""

import pytest
import torch
from transformers import AutoTokenizer

from lmaudit.attacks import reference_score
from lmaudit.data import CorpusConfig, load_corpus
from lmaudit.metrics import roc
from lmaudit.train import PYTHIA_160M, TrainConfig, finetune, load_base

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CorpusConfig(max_docs=200), AutoTokenizer.from_pretrained(PYTHIA_160M))


def test_non_dp_baseline_leaks_membership(corpus, tmp_path):
    cfg = TrainConfig(epochs=2)
    model = finetune(cfg, corpus.members, tmp_path).model
    score = reference_score(load_base(cfg))
    curve = roc(score(model, corpus.members).numpy(), score(model, corpus.non_members).numpy())
    print(f"reference AUC {curve.auc:.3f}, CI {curve.auc_ci()}")
    assert curve.auc_ci().low > 0.6
