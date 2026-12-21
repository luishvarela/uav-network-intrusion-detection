"""Keep the original study immutable. Write new runs into a separate workspace."""

from pathlib import Path
import hashlib
import itertools
import os
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import engine as E

ROOT = E.ROOT
MODELS = ("MLP", "RNN", "CNN", "GRU", "LSTM")
METHODS = ("Central", "FedAvg", "FedProx", "SCAFFOLD")
DEFENSES = ("None", "AT-FGSM", "AT-PGD")
TESTS = ("Clean", "FGSM", "PGD")


def write(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def fingerprint():
    """Code and data changes get fresh caches. Adding seeds reuses prior runs."""
    digest = hashlib.sha256()
    for name in [
        "src/models.py",
        "src/engine.py",
        "src/workflow.py",
        "data/data.csv.gz",
    ]:
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def tune(name):
    """Reproduce the original round-ten selection on clean validation data."""
    records = []
    previous = E.out
    E.out = previous / "tuning"
    E.out.mkdir(exist_ok=True)
    # Binary RNN tuning preceded the clipped recovery run.
    E.L.CLIP_RNN = not E.binary
    try:
        for lr in (0.01, 0.05, 0.1, 0.2):
            try:
                _, history = E.fit(name, "FedAvg", "None", 42, lr)
                records.append(dict(LR=lr, **history[-1]))
            except FloatingPointError:
                records.append(dict(LR=lr, Macro_F1=np.nan))
        table = pd.DataFrame(records)
        write(table, E.out / f"{name}.csv")
        ranked = table.dropna(subset=["Macro_F1"]).sort_values(
            ["Macro_F1", "LR"], ascending=[False, True]
        )
        if ranked.empty:
            raise RuntimeError(f"No stable rate for {name}")
        return float(ranked.LR.iloc[0])
    finally:
        E.L.CLIP_RNN = True
        E.out = previous


def load_archive(task, name, method, defense, seed, lr):
    """Restore a supplied model after init(). Missing files never trigger training."""
    file = ROOT / "checkpoints" / task / f"{name}_{method}_{defense}_{seed}_{lr}.pt"
    obj = E.torch.load(file, map_location=E.dev, weights_only=True)
    return E.restore(E.build(name, seed), obj).eval()


def run(
    task,
    mode="saved",
    models=MODELS,
    seeds=(42,),
    methods=METHODS,
    defenses=DEFENSES,
    rates=None,
):
    """saved, extend, evaluate, smoke, train or tune. Run one task per process."""
    if mode not in ("saved", "extend", "evaluate", "smoke", "train", "tune"):
        raise ValueError(mode)
    if task not in ("binary", "multiclass"):
        raise ValueError(task)
    for values, allowed in [
        (models, MODELS),
        (methods, METHODS),
        (defenses, DEFENSES),
        (seeds, seeds),
    ]:
        if (
            not values
            or len(set(values)) != len(values)
            or not set(values) <= set(allowed)
        ):
            raise ValueError(values)
    archive = pd.read_csv(ROOT / "results" / task / "scores.csv", keep_default_na=False)
    chosen = archive.groupby("Model").LR.first().to_dict()
    if rates:
        if mode != "train":
            raise ValueError("Rate overrides require train mode")
        chosen.update(rates)
    # if (
    #     mode in ("extend", "evaluate")
    #     and fingerprint() != (ROOT / "results/protocol.sha256").read_text().strip()
    # ):
    #     raise ValueError(
    #         "Source or data changed. Restore the study files or use train mode."
    #     )
    if mode != "saved":
        folder = ROOT / "runs" / task / mode / fingerprint()[:16]
        E.init(task, folder, mode == "smoke")
        E.L.LOCAL_EPOCHS = E.epochs
    rows = []
    for name in models:
        lr = tune(name) if mode == "tune" else chosen[name]
        for seed, method, defense in itertools.product(seeds, methods, defenses):
            saved = archive.query(
                "Model==@name and Seed==@seed and Method==@method and Defense==@defense"
            )
            if mode in ("saved", "extend") and len(saved) == 3:
                rows.append(saved)
                continue
            if mode == "saved" or (mode == "evaluate" and len(saved) != 3):
                raise ValueError(
                    f"Missing archived run for {name}, {seed}, {method}, {defense}"
                )
            tag = f"{name}_{method}_{defense}_{seed}_{lr}"
            path = folder / (tag + "_scores.csv")
            if path.exists() and mode != "evaluate":
                rows.append(pd.read_csv(path, keep_default_na=False))
                continue
            model = (
                load_archive(task, name, method, defense, seed, lr)
                if mode == "evaluate"
                else E.fit(name, method, defense, seed, lr)[0]
            )
            records = []
            diagnostics = []
            for test in TESTS:
                scores, pred = E.score(model, name, 2, test, seed)
                truth = E.data[2][1].cpu().numpy()
                cm = confusion_matrix(truth, pred, labels=range(len(E.classes)))
                write(
                    pd.DataFrame(cm, columns=E.classes).assign(True_class=E.classes),
                    folder / f"{tag}_{test}.csv",
                )
                # Keep family diagnostics separate from the main score denominator.
                if E.binary:
                    scores["PredAttack"] = 1 - scores.pop("PredRegular")
                    if test == "Clean":
                        clean = pred
                    scores.update(
                        TN=cm[0, 0],
                        TP=cm[1, 1],
                        Changed=np.mean(clean != pred),
                        Broken=((clean == truth) & (pred != truth)).sum(),
                        Fixed=((clean != truth) & (pred == truth)).sum(),
                    )
                    _, external = E.score(model, name, 3, test, seed)
                    for idx, prediction in [(2, pred), (3, external)]:
                        frame = E.data[idx][2]
                        for cap, group in frame.groupby("capture"):
                            diagnostics.append(
                                dict(
                                    Test=test,
                                    Capture=cap,
                                    Family=group.family.iloc[0],
                                    Split=group.split.iloc[0],
                                    N=len(group),
                                    Correct=(
                                        prediction[group.index]
                                        == group.attack.to_numpy()
                                    ).sum(),
                                )
                            )
                else:
                    precision, recall, f1, support = precision_recall_fscore_support(
                        truth, pred, labels=range(len(E.classes)), zero_division=0
                    )
                    for i, label in enumerate(E.classes):
                        diagnostics.append(
                            dict(
                                Test=test,
                                Family=label,
                                Precision=precision[i],
                                Recall=recall[i],
                                F1=f1[i],
                                Support=support[i],
                                Predicted=cm[:, i].sum(),
                            )
                        )
                records.append(
                    dict(
                        Model=name,
                        Method=method,
                        Defense=defense,
                        Seed=seed,
                        LR=lr,
                        Test=test,
                        **scores,
                    )
                )
            chunk = pd.DataFrame(records)
            write(
                pd.DataFrame(diagnostics).assign(
                    Model=name, Method=method, Defense=defense, Seed=seed, LR=lr
                ),
                folder / f"{tag}_details.csv",
            )
            write(chunk, path)
            rows.append(chunk)
    result = pd.concat(rows, ignore_index=True)
    if mode != "saved":
        write(result, folder / "latest.csv")
    return result
