"""Validate archived metrics and optionally load every final checkpoint."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check(task, weights=False):
    folder = ROOT / "results" / task
    read = lambda name: pd.read_csv(folder / (name + ".csv"), keep_default_na=False)
    scores = read("scores")
    keys = ["Model", "Method", "Defense", "Seed", "Test"]
    expected = pd.MultiIndex.from_product(
        [
            ["MLP", "RNN", "CNN", "GRU", "LSTM"],
            ["Central", "FedAvg", "FedProx", "SCAFFOLD"],
            ["None", "AT-FGSM", "AT-PGD"],
            [42, 43, 44] if task == "binary" else [42],
            ["Clean", "FGSM", "PGD"],
        ],
        names=keys,
    )
    assert scores.set_index(keys).index.sort_values().equals(expected.sort_values())
    assert scores[["Accuracy", "Macro_F1"]].apply(lambda v: v.between(0, 1)).all().all()
    if task == "binary":
        assert np.allclose((scores.TN + scores.TP) / 25000, scores.Accuracy)
        counts = (
            read("captures")
            .query("Split=='test'")
            .groupby(keys)[["N", "Correct"]]
            .sum()
        )
        assert (counts.N == 25000).all()
        assert np.allclose(
            counts.Correct / 25000, scores.set_index(keys).Accuracy.sort_index()
        )
    else:
        cm = read("confusion")
        labels = list(cm.columns[1:12])
        for key, g in cm.groupby(keys):
            matrix = g.set_index("True_class").loc[labels, labels].to_numpy()
            row = scores.set_index(keys).loc[key]
            assert matrix.sum() == 25000 and np.isclose(
                matrix.trace() / 25000, row.Accuracy
            )
            assert np.isclose(
                (2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))).mean(),
                row.Macro_F1,
            )
        assert len(cm) == 11 * len(scores)
    if weights:
        import engine as E
        import torch

        E.cols = range(50)
        E.classes = range(2 if task == "binary" else 11)
        for row in scores.query("Test=='Clean'").itertuples():
            tag = f"{row.Model}_{row.Method}_{row.Defense}_{row.Seed}_{row.LR}"
            obj = torch.load(
                ROOT / "checkpoints" / task / (tag + ".pt"),
                weights_only=True,
                map_location="cpu",
            )
            model = E.restore(E.build(row.Model, row.Seed), obj).eval()
            assert len(obj["history"]) == 10
            with torch.no_grad():
                assert torch.isfinite(
                    E.L.forward(
                        model,
                        torch.zeros(2, 50, device=E.dev),
                        row.Model,
                        row.Model != "MLP",
                    )
                ).all()
    print(
        task, len(scores), "scores verified", "including checkpoints" if weights else ""
    )


if __name__ == "__main__":
    for task in ("binary", "multiclass"):
        check(task, "--weights" in sys.argv)
