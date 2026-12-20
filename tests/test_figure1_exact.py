"""CPU-only checks for exact propagation across steps without usable batches."""

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def figure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts import compute_figure1_exact

    return compute_figure1_exact


class QuadraticModel(torch.nn.Module):
    """The Hessian is the identity, so eta=0.5 halves the influence."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self):
        return SimpleNamespace(loss=self.weight.square().sum() / 2)


@pytest.mark.parametrize(
    "skipped",
    [
        {"eta": 0.0, "sample_indices": [0]},
        {"eta": 0.5},
        {"eta": 0.5, "sample_indices": [99]},
    ],
)
def test_fallback_decays_vector_before_next_hvp(figure, skipped):
    model = QuadraticModel()
    records = [
        {"step_id": 1, "u": torch.tensor([-1.0])},
        {"step_id": 2, **skipped},
        {"step_id": 3, "eta": 0.5, "sample_indices": [0]},
    ]
    norms, _ = figure.propagate_influence_exact(
        model, records, 1, 2, list(model.parameters()), [0], lambda samples: {}, "cpu"
    )
    assert norms == pytest.approx([1.0, 0.99, 0.495])


def test_exact_curve_includes_unindexed_steps_and_last_lag(
    figure, tmp_path, monkeypatch
):
    records = [
        {"step_id": 1, "eta": 0.0, "u": torch.tensor([-1.0])},
        {"step_id": 2, "eta": 0.5},
        {"step_id": 3, "eta": 0.5},
    ]
    (tmp_path / "step_records_chunk_3.pkl").write_bytes(pickle.dumps(records))
    (tmp_path / "sample_indices.json").write_text('{"1":[0], "3":[0]}')
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        figure.AutoTokenizer,
        "from_pretrained",
        lambda path: SimpleNamespace(pad_token="pad"),
    )
    monkeypatch.setattr(
        figure.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: QuadraticModel(),
    )
    monkeypatch.setattr(
        figure, "load_dataset_and_collator", lambda *args: ([0], lambda samples: {})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compute_figure1_exact.py",
            "--model_path",
            "local",
            "--log_dir",
            str(tmp_path),
            "--output_dir",
            str(tmp_path),
            "--target_steps",
            "1",
            "--max_propagation_lag",
            "2",
        ],
    )
    figure.main()
    result = json.loads((tmp_path / "figure1_data.json").read_text())
    assert result["decay_curves"]["1"] == pytest.approx([1.0, 0.99, 0.495])
