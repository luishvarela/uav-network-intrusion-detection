"""Rebuild the paper panels and detailed views entirely from CSV files."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["MLP", "RNN", "CNN", "GRU", "LSTM"]
METHODS = ["Central", "FedAvg", "FedProx", "SCAFFOLD"]
TESTS = ["Clean", "FGSM", "PGD"]
DEFENSES = ["None", "AT-FGSM", "AT-PGD"]
COLORS = ["#868686", "#242424", "#287eb4", "#329844"]
METRICS = {"Accuracy": "Accuracy", "Macro_F1": "Macro-F1"}


def panel(data, task, metric):
    """Match the comparison layout. The dashed baseline is specific to each test."""
    if task == "binary":
        data = data[data.Seed == 42]
    models = [m for m in MODELS if m in data.Model.unique()]
    keys = ["Model", "Method", "Defense", "Test"]
    if (
        data.duplicated(keys + ["Seed"]).any()
        or len(data) != len(models) * 36 * data.Seed.nunique()
    ):
        raise ValueError(
            "Panels require the full method and defense grid for each seed."
        )
    mean = data.groupby(keys)[metric].mean()
    fig, axes = plt.subplots(
        3, len(models), figsize=(4.55 * len(models) + 1, 10), sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        left=0.9 / fig.get_figwidth(),
        right=0.99,
        top=0.855,
        bottom=0.04,
        wspace=0.07,
        hspace=0.2,
    )
    seeds = ", ".join(map(str, sorted(data.Seed.unique())))
    label = (
        "Seed 42"
        if task == "binary"
        else ("Mean of seeds " if data.Seed.nunique() > 1 else "Seed ") + seeds
    )
    fig.suptitle(
        f"ISOT | {task.title()} classification | Test {METRICS[metric]} | {label}",
        fontsize=16,
        y=0.98,
    )
    fig.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in zip(
                COLORS,
                [
                    "Central, no defense (C)",
                    "FedAvg (FA)",
                    "FedProx (FP)",
                    "SCAFFOLD (SC)",
                ],
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.947),
        ncol=4 if len(models) > 2 else 2,
        frameon=False,
        fontsize=10,
    )
    for i, t in enumerate(TESTS):
        for j, m in enumerate(models):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(m, weight="bold")
            if j == 0:
                ax.set_ylabel(t + " test\n" + METRICS[metric])
            vals = [mean[m, "Central", "None", t]] + [
                mean[m, h, b, t] for b in DEFENSES for h in METHODS[1:]
            ]
            for k, (c, l) in enumerate(
                zip(
                    ["#ededed", "#fff3dc", "#fce8e6"],
                    ["No defense", "AT-FGSM", "AT-PGD"],
                )
            ):
                ax.axvspan(0.5 + 3 * k, 3.5 + 3 * k, color=c)
                ax.text(2 + 3 * k, 1.113, l, ha="center", fontsize=9)
            ax.axhline(vals[0], ls="--", lw=0.85, color="#666", zorder=1)
            bars = ax.bar(range(10), vals, color=COLORS + COLORS[1:] * 2, zorder=2)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
            ax.set_xticks(range(10), ["C"] + ["FA", "FP", "SC"] * 3, fontsize=9)
            low = (
                0.5
                if mean.min() >= 0.5 and task == "binary" and metric == "Accuracy"
                else 0
            )
            ax.set(
                ylim=(low, 1.17),
                xlim=(-0.55, 9.55),
                yticks=np.arange(low, 1.01, 0.1 if low else 0.2),
            )
            ax.grid(axis="y", alpha=0.2)
    return fig


def detail(data, task, model):
    """Show all central controls alongside the federated methods."""
    if task == "binary":
        data = data[data.Seed == 42]
    multi_seed = task != "binary" and data.Seed.nunique() > 1
    agg = data[data.Model == model].groupby(["Test", "Defense", "Method"])[
        list(METRICS)
    ]
    means = agg.mean()
    errors = agg.std().fillna(0)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True, layout="constrained")
    fig.suptitle(
        f"{task.title()} | {model} | "
        + ("Mean ± sample SD" if multi_seed else "Seed 42"),
        size=16,
    )
    for i, metric in enumerate(METRICS):
        for j, test in enumerate(TESTS):
            ax = axes[i, j]
            for h, method in enumerate(METHODS):
                series = (
                    means.loc[test, metric].xs(method, level="Method").reindex(DEFENSES)
                )
                err = (
                    errors.loc[test, metric]
                    .xs(method, level="Method")
                    .reindex(DEFENSES)
                )
                ax.bar(
                    np.arange(3) + (h - 1.5) * 0.21,
                    series,
                    width=0.2,
                    label=method,
                    color=COLORS[h],
                    yerr=err if multi_seed else None,
                    capsize=2,
                )
            ax.set(
                xticks=range(3),
                xticklabels=["No defense", "AT-FGSM", "AT-PGD"],
                ylim=(0, 1.18),
            )
            if not j:
                ax.set_ylabel(METRICS[metric])
            if not i:
                ax.set_title(test + " test")
    axes[0, 1].legend(ncol=4, fontsize=8, loc="upper center", frameon=False)
    return fig


def export(task):
    folder = ROOT / "results" / task
    data = pd.read_csv(folder / "scores.csv", keep_default_na=False)
    if task == "binary":
        data = data[data.Seed == 42]
    dest = ROOT / "figures"
    sub = dest / "details" / task
    sub.mkdir(parents=True, exist_ok=True)
    keys = ["Model", "Method", "Defense", "Test"]
    table = data.groupby(keys)[list(METRICS)].agg(["mean", "std", "count"])
    table.columns = ["_".join(k) for k in table.columns]
    table.to_csv(folder / "summary.csv")
    for metric in METRICS:
        fig = panel(data, task, metric)
        for ext in ["png", "pdf"]:
            fig.savefig(dest / f"{task}_{metric.lower()}.{ext}", dpi=150)
        plt.close(fig)
        if task == "binary":
            fig = panel(data, task, metric)
            fig.savefig(sub / f"seed_42_{metric.lower()}.png", dpi=140)
            plt.close(fig)
    for model in MODELS:
        fig = detail(data, task, model)
        fig.savefig(sub / f"{model}.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    for task in ["binary", "multiclass"]:
        export(task)
