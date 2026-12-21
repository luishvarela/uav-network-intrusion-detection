"""Capture-level splits, training-only scaling, federated rounds and test metrics."""

from pathlib import Path
import hashlib, copy, os
import numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import models as L

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
dev = L.DEVICE
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
B = 256
EPS = 0.05


def init(task, folder, smoke=False):
    global binary
    assert task in ("binary", "multiclass")
    binary = task == "binary"
    global data, cols, out, epochs, rounds, classes
    d = pd.read_csv(ROOT / "data/data.csv.gz")
    cols = list(d.columns[5:])
    assert len(cols) == 50 and d.groupby("capture").split.nunique().max() == 1
    assert (
        not d[cols].astype("float32").duplicated().any()
        and np.isfinite(d[cols]).all().all()
    )
    splits = ["train", "validation", "test", "external"]
    frames = [d[d.split == s].reset_index(drop=True) for s in splits]
    assert [len(a) for a in frames] == [67500, 7500, 25000, 6000]
    for frame in frames[:3]:
        assert frame.attack.mean() == 0.5
        pd.testing.assert_series_equal(
            frame.family.value_counts(normalize=True).sort_index(),
            frames[0].family.value_counts(normalize=True).sort_index(),
        )
    classes = ["Regular"] + sorted(set(frames[0].family) - {"Regular"})
    assert len(classes) == 11 and not set(classes).intersection(frames[3].family)
    if not binary:
        frames = frames[:3]
    for f in frames:
        if binary:
            f["target"] = f.attack
            continue
        f["target"] = pd.Categorical(f.family, categories=classes).codes.astype("int64")
        assert set(f.target) == set(range(len(classes)))
        assert ((f.target != 0) == f.attack).all()
    if binary:
        classes = ["Regular", "Attack"]
    if smoke:
        frames = [f.groupby("family").head(5).reset_index(drop=True) for f in frames]
    # Fit only on training rows. The external split never enters optimization.
    sc = StandardScaler().fit(frames[0][cols])
    data = [
        (
            torch.tensor(sc.transform(f[cols]), device=dev, dtype=torch.float32),
            torch.tensor(f.target.values, device=dev),
            f,
        )
        for f in frames
    ]
    assert all(torch.isfinite(x).all() for x, _, _ in data)
    epochs, rounds = (1, 1) if smoke else (5, 10)
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(dict(feature=cols, mean=sc.mean_, scale=sc.scale_)).to_csv(
        out / "scale.csv", index=False
    )
    print(out, dev, flush=True)


def build(name, seed):
    torch.manual_seed(seed)
    return L.build_model(name, len(cols), len(classes), name != "MLP").to(dev)


def logits(m, x, name):
    p = L.forward(m, x, name, name != "MLP")
    return p.flatten() if binary else p


def perturb(m, x, y, name, kind, train=False):
    m.eval()
    if kind == "Clean":
        return x
    if kind == "FGSM":
        return L.fgsm(m, x, y, name, name != "MLP", binary, EPS)
    assert kind == "PGD"
    return L.pgd(
    m, x, y, name, name != "MLP", binary, EPS,
    5 if train else 20,
    0.025 if train else 0.005
    )


def score(m, name, idx, kind, seed):
    torch.manual_seed(seed + 2100)
    x, y, frame = data[idx]
    m.eval()
    pred = []
    distance = []
    for a, b in zip(x.split(512), y.split(512)):
        z = perturb(m, a, b, name, kind)
        # Float32 addition at large standardized values can overshoot by part of an ULP.
        # Move only overshooting coordinates one representable step towards the input.
        z = (a.double() + (z.double() - a.double()).clamp(-EPS, EPS)).float()
        over = (z.double() - a.double()).abs() > EPS
        z = torch.where(over, torch.nextafter(z, a), z)
        assert (z.double() - a.double()).abs().max() <= EPS
        with torch.no_grad():
            p = logits(m, z, name)
            if not torch.isfinite(p).all():
                raise FloatingPointError("nonfinite prediction")
            if binary:
                p = torch.stack([torch.zeros_like(p), p], dim=1)
            assert p.shape == (len(a), len(classes))
            pred.append(p.argmax(1))
            distance.append((z - a).abs().amax(1))
    dist = torch.cat(distance).cpu().numpy()
    assert np.isfinite(dist).all() and dist.max() <= EPS + 1e-5
    p = torch.cat(pred).cpu().numpy().astype(int)
    y = y.cpu().numpy()
    return (
        dict(
            Accuracy=accuracy_score(y, p),
            Macro_F1=f1_score(
                y, p, average="macro", labels=range(len(classes)), zero_division=0
            ),
            PredRegular=(p == 0).mean(),
            Linf=dist.mean(),
            Unchanged=(dist == 0).mean(),
        ),
        p,
    )


def save(path, obj):
    """Replace the last completed round atomically, including SCAFFOLD controls."""
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(name, method, defense, seed, lr):
    tag = f"{name}_{method}_{defense}_{seed}_{lr}"
    path = out / (tag + ".pt")
    m = build(name, seed)
    hist = []
    state = None
    if path.exists():
        obj = torch.load(path, map_location=dev, weights_only=True)
        restore(m, obj)
        hist = obj["history"]
        state = obj["controls"]
        if len(hist) == rounds:
            return m, hist
    x, y, f = data[0]
    ids = [np.arange(len(f))]
    if method != "Central":
        ids = L.partition_clients(f.family.values, 5, seed)
        assert len(np.unique(np.concatenate(ids))) == len(f)
        counts = np.stack(
            [f.family.iloc[i].value_counts().sort_index().values for i in ids]
        )
        assert (counts == counts[0]).all()
    parts = [(x[i], y[i]) for i in ids]
    if state is None and method == "SCAFFOLD":
        state = [[torch.zeros_like(p) for p in m.parameters()] for _ in ids]
    local = copy.deepcopy(m)
    # Every client starts from the same global weights each round.
    for r in range(len(hist) + 1, rounds + 1):
        # Accumulate the sample-weighted mean and retain client controls.
        base = [p.detach().clone() for p in m.parameters()]
        avg = [torch.zeros_like(p) for p in base]
        cg = [torch.stack(q).mean(0) for q in zip(*state)] if state else None
        for i, (a, b) in enumerate(parts):
            torch.manual_seed(seed + r * 1000 + i)
            local.load_state_dict(m.state_dict())
            ci = state[i] if state else None
            steps, _ = L.train_client(
                local,
                a,
                b,
                method,
                defense,
                base,
                cg,
                ci,
                name,
                name != "MLP",
                binary,
                lr,
            )
            with torch.no_grad():
                for j, p in enumerate(local.parameters()):
                    avg[j].add_(p, alpha=len(a) / len(x))
                    if ci:
                        ci[j] = ci[j] - cg[j] + (base[j] - p) / (steps * lr)
        with torch.no_grad():
            for p, z in zip(m.parameters(), avg):
                p.copy_(z)
        if not all(torch.isfinite(p).all() for p in m.parameters()):
            raise FloatingPointError(tag)
        if state and not all(
            torch.isfinite(p).all() for controls in state for p in controls
        ):
            raise FloatingPointError(tag)
        metrics, _ = score(m, name, 1, "Clean", seed)
        hist.append(dict(Round=r, **{k: float(v) for k, v in metrics.items()}))
        save(path, dict(weights=m.state_dict(), history=hist, controls=state))
        pd.DataFrame(hist).to_csv(out / (tag + ".csv"), index=False)
        print(tag, r, round(metrics["Macro_F1"], 4), flush=True)
    return m, hist


def restore(model, obj):
    """Read original PyTorch layer names as well as new English checkpoints."""
    aliases = {
        "camadas": "layers",
        "rede": "network",
        "saida": "head",
        "pool_global": "pool",
    }
    model.load_state_dict(
        {
            ".".join(aliases.get(part, part) for part in key.split(".")): v
            for key, v in obj["weights"].items()
        }
    )
    return model
