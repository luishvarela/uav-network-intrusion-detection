"""Generate supplementary paper figures and summary tables from seed-42 CSVs."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import figures as F

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TOP3_MODELS = ["MLP", "CNN", "RNN"]
ALL_MODELS = ["MLP", "CNN", "RNN", "GRU", "LSTM"]
METHODS = F.METHODS  # ["Central", "FedAvg", "FedProx", "SCAFFOLD"]
FED_METHODS = METHODS[1:]  # ["FedAvg", "FedProx", "SCAFFOLD"]
DEFENSES = F.DEFENSES  # ["None", "AT-FGSM", "AT-PGD"]
DEFENSE_LABELS = {"None": "No defense", "AT-FGSM": "AT-FGSM", "AT-PGD": "AT-PGD"}
TESTS = F.TESTS  # ["Clean", "FGSM", "PGD"]
COLORS = F.COLORS  # ["#868686", "#242424", "#287eb4", "#329844"]
DEFENSE_COLORS = ["#868686", "#287eb4", "#329844"]
METRICS = F.METRICS  # {"Accuracy": "Accuracy", "Macro_F1": "Macro-F1"}
METRIC_SLUGS = {"Accuracy": "accuracy", "Macro_F1": "macrof1"}


def load_scores(task):
    df = pd.read_csv(ROOT / "results" / task / "scores.csv", keep_default_na=False)
    df = df[df.Seed == SEED].copy()
    if len(df) != 180:
        raise ValueError(f"Expected 180 seed-42 rows for {task}, got {len(df)}")
    return df


def load_validation(task):
    df = pd.read_csv(ROOT / "results" / task / "validation.csv", keep_default_na=False)
    df = df[df.Seed == SEED].copy()
    if len(df) != 600:
        raise ValueError(
            f"Expected 600 seed-42 validation rows for {task}, got {len(df)}"
        )
    return df


def panel_subset(data, task, metric, models=TOP3_MODELS):
    """Same comparison panel layout as figures.panel(), restricted to a model subset."""
    subset = data[(data.Seed == SEED) & (data.Model.isin(models))].copy()
    keys = ["Model", "Method", "Defense", "Test"]
    if subset.duplicated(keys).any() or len(subset) != len(models) * 36:
        raise ValueError("Subset panel requires the full method/defense grid for seed 42.")
    mean = subset.groupby(keys)[metric].mean()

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
    fig.suptitle(
        f"ISOT | {task.title()} classification | Test {METRICS[metric]} | Seed {SEED}",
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
        ncol=4,
        frameon=False,
        fontsize=10,
    )

    low = (
        0.5
        if mean.min() >= 0.5 and task == "binary" and metric == "Accuracy"
        else 0
    )
    for i, t in enumerate(TESTS):
        for j, m in enumerate(models):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(m, weight="bold")
            if j == 0:
                ax.set_ylabel(t + " test\n" + METRICS[metric])
            vals = [mean[m, "Central", "None", t]] + [
                mean[m, h, b, t] for b in DEFENSES for h in FED_METHODS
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
            ax.set(
                ylim=(low, 1.17),
                xlim=(-0.55, 9.55),
                yticks=np.arange(low, 1.01, 0.1 if low else 0.2),
            )
            ax.grid(axis="y", alpha=0.2)
    return fig


def validation_curves(val_df, task, metric):
    """3 (Defenses) x 5 (Models) grid of validation curves across rounds 1..10."""
    fig, axes = plt.subplots(
        len(DEFENSES),
        len(ALL_MODELS),
        figsize=(16.5, 8.8),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.065, right=0.99, top=0.855, bottom=0.075, wspace=0.08, hspace=0.14
    )

    styles = {
        "Central": dict(color=COLORS[0], ls="--", marker="D", ms=3.8, lw=1.8, zorder=4),
        "FedAvg": dict(color=COLORS[1], ls="-", marker="o", ms=3.8, lw=1.7, zorder=3),
        "FedProx": dict(color=COLORS[2], ls="-", marker="s", ms=3.8, lw=1.7, zorder=3),
        "SCAFFOLD": dict(color=COLORS[3], ls="-", marker="^", ms=4.2, lw=1.7, zorder=3),
    }

    y_min_val = float(val_df[metric].min())
    y_low = max(0.0, np.floor(y_min_val * 10) / 10 - 0.05)
    y_high = 1.02

    for i, defense in enumerate(DEFENSES):
        for j, model in enumerate(ALL_MODELS):
            ax = axes[i, j]
            sub = val_df[(val_df.Defense == defense) & (val_df.Model == model)]
            for method in METHODS:
                m_sub = sub[sub.Method == method].sort_values("Round")
                ax.plot(
                    m_sub["Round"],
                    m_sub[metric],
                    label=method,
                    **styles[method],
                )
            if i == 0:
                ax.set_title(model, weight="bold", fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{DEFENSE_LABELS[defense]}\n{METRICS[metric]}", fontsize=10)
            if i == len(DEFENSES) - 1:
                ax.set_xlabel("Round", fontsize=9.5)
            ax.set_xlim(0.7, 10.3)
            ax.set_xticks(range(1, 11))
            ax.set_ylim(y_low, y_high)
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(
        f"ISOT | {task.title()} classification | Validation {METRICS[metric]} (Rounds 1–10) | Seed {SEED}",
        fontsize=15,
        y=0.965,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.922),
        ncol=4,
        frameon=False,
        fontsize=10.5,
    )
    return fig


def federated_drop_table(scores_df, task):
    """Compute federated-mean metrics and Clean -> Attack drops (in p.p.) for a task."""
    fed = scores_df[(scores_df.Seed == SEED) & (scores_df.Method.isin(FED_METHODS))]
    piv_acc = fed.pivot(index=["Model", "Method", "Defense"], columns="Test", values="Accuracy")
    piv_f1 = fed.pivot(index=["Model", "Method", "Defense"], columns="Test", values="Macro_F1")

    per_run = pd.DataFrame(index=piv_acc.index)
    for t in TESTS:
        per_run[f"Accuracy_{t}"] = piv_acc[t]
    per_run["Drop_Accuracy_FGSM_pp"] = (piv_acc["Clean"] - piv_acc["FGSM"]) * 100.0
    per_run["Drop_Accuracy_PGD_pp"] = (piv_acc["Clean"] - piv_acc["PGD"]) * 100.0
    for t in TESTS:
        per_run[f"Macro_F1_{t}"] = piv_f1[t]
    per_run["Drop_Macro_F1_FGSM_pp"] = (piv_f1["Clean"] - piv_f1["FGSM"]) * 100.0
    per_run["Drop_Macro_F1_PGD_pp"] = (piv_f1["Clean"] - piv_f1["PGD"]) * 100.0
    per_run = per_run.reset_index()

    metric_cols = [
        "Accuracy_Clean",
        "Accuracy_FGSM",
        "Accuracy_PGD",
        "Drop_Accuracy_FGSM_pp",
        "Drop_Accuracy_PGD_pp",
        "Macro_F1_Clean",
        "Macro_F1_FGSM",
        "Macro_F1_PGD",
        "Drop_Macro_F1_FGSM_pp",
        "Drop_Macro_F1_PGD_pp",
    ]

    by_model_def = (
        per_run.groupby(["Model", "Defense"], as_index=False)[metric_cols]
        .mean()
        .assign(Task=task, Seed=SEED)
    )
    by_model_def["Model"] = pd.Categorical(
        by_model_def["Model"], categories=ALL_MODELS, ordered=True
    )
    by_model_def["Defense"] = pd.Categorical(
        by_model_def["Defense"], categories=DEFENSES, ordered=True
    )
    by_model_def = by_model_def.sort_values(["Model", "Defense"]).reset_index(drop=True)
    by_model_def = by_model_def[["Task", "Seed", "Model", "Defense"] + metric_cols]

    by_def = (
        per_run.groupby(["Defense"], as_index=False)[metric_cols]
        .mean()
        .assign(Task=task, Seed=SEED)
    )
    by_def["Defense"] = pd.Categorical(
        by_def["Defense"], categories=DEFENSES, ordered=True
    )
    by_def = by_def.sort_values(["Defense"]).reset_index(drop=True)
    by_def = by_def[["Task", "Seed", "Defense"] + metric_cols]

    return by_def, by_model_def


def consolidated_accuracy_drop(tables_by_model_def):
    """2x2 grouped bar chart of federated mean accuracy drop (p.p.) under FGSM and PGD-20."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), sharey=True)
    fig.subplots_adjust(
        left=0.07, right=0.985, top=0.805, bottom=0.075, wspace=0.08, hspace=0.24
    )

    panels = [
        (0, 0, "binary", "Drop_Accuracy_FGSM_pp", "Binary | Clean → FGSM"),
        (0, 1, "binary", "Drop_Accuracy_PGD_pp", "Binary | Clean → PGD-20"),
        (1, 0, "multiclass", "Drop_Accuracy_FGSM_pp", "Multiclass | Clean → FGSM"),
        (1, 1, "multiclass", "Drop_Accuracy_PGD_pp", "Multiclass | Clean → PGD-20"),
    ]

    all_vals = []
    for _, _, task, col, _ in panels:
        all_vals.extend(tables_by_model_def[task][col].tolist())
    y_max = max(all_vals)
    y_top = np.ceil((y_max + 3.5) / 5.0) * 5.0

    x = np.arange(len(ALL_MODELS))
    width = 0.25

    for r, c, task, col, title in panels:
        ax = axes[r, c]
        df = tables_by_model_def[task]
        for k, defense in enumerate(DEFENSES):
            sub = (
                df[df.Defense == defense]
                .set_index("Model")
                .reindex(ALL_MODELS)[col]
                .to_numpy()
            )
            bars = ax.bar(
                x + (k - 1) * width,
                sub,
                width=width,
                color=DEFENSE_COLORS[k],
                label=DEFENSE_LABELS[defense],
                zorder=2,
            )
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)

        ax.set_title(title, weight="bold", fontsize=11.5)
        ax.set_xticks(x, ALL_MODELS, fontsize=10)
        if c == 0:
            ax.set_ylabel("Mean accuracy drop (p.p.)", fontsize=10.5)
        ax.axhline(0, color="#444", lw=0.8, zorder=1)
        ax.set_ylim(0, y_top)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"ISOT | Federated Mean Accuracy Drop Under Adversarial Attacks (Δ p.p.) | Seed {SEED}",
        fontsize=14.5,
        y=0.965,
    )
    fig.text(
        0.5,
        0.922,
        "Mean across FedAvg, FedProx, and SCAFFOLD (Clean − Attack, percentage points)",
        ha="center",
        fontsize=10,
        color="#444",
    )
    fig.legend(
        handles=[
            Patch(color=DEFENSE_COLORS[k], label=DEFENSE_LABELS[d])
            for k, d in enumerate(DEFENSES)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.895),
        ncol=3,
        frameon=False,
        fontsize=10.5,
    )
    return fig


def round_table(df):
    out = df.copy()
    for col in out.columns:
        if col.startswith(("Accuracy_", "Macro_F1_")):
            out[col] = out[col].round(4)
        elif col.startswith("Drop_"):
            out[col] = out[col].round(2)
    return out


def main():
    fig_dir = ROOT / "figures"
    tbl_dir = fig_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    tables_by_model_def = {}

    for task in ("binary", "multiclass"):
        scores = load_scores(task)
        val = load_validation(task)

        # 1. Top-3 subset bar panels (MLP, CNN, RNN)
        for metric, slug in METRIC_SLUGS.items():
            fig = panel_subset(scores, task, metric, models=TOP3_MODELS)
            out_path = fig_dir / f"panel_{task}_{slug}_top3.png"
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            print("Saved", out_path.relative_to(ROOT))

        # 2. Validation curves across rounds 1..10 (Macro-F1 and Accuracy if present)
        for metric, slug in METRIC_SLUGS.items():
            if metric in val.columns:
                fig = validation_curves(val, task, metric)
                out_path = fig_dir / f"curves_{task}_val_{slug}.png"
                fig.savefig(out_path, dpi=150)
                plt.close(fig)
                print("Saved", out_path.relative_to(ROOT))

        # 4. Summary CSV tables (federated mean by Defense and by Model x Defense)
        by_def, by_model_def = federated_drop_table(scores, task)
        tables_by_model_def[task] = by_model_def

        p_def = tbl_dir / f"{task}_federated_by_defense.csv"
        p_mod = tbl_dir / f"{task}_federated_by_model_defense.csv"
        round_table(by_def).to_csv(p_def, index=False)
        round_table(by_model_def).to_csv(p_mod, index=False)
        print("Saved", p_def.relative_to(ROOT))
        print("Saved", p_mod.relative_to(ROOT))

    # 3. Consolidated 2x2 accuracy drop chart
    fig = consolidated_accuracy_drop(tables_by_model_def)
    out_drop = fig_dir / "consolidated_accuracy_drop.png"
    fig.savefig(out_drop, dpi=150)
    plt.close(fig)
    print("Saved", out_drop.relative_to(ROOT))


if __name__ == "__main__":
    main()
