"""Allocate whole captures before sampling fixed family quotas without replacement."""

import pandas as pd, numpy as np

x = pd.read_pickle("merged.pkl")
m = pd.read_csv("capacity.csv")
ok = np.load("ok.npy")
exclude = [
    "ts",
    "max_duration",
    "min_duration",
    "sum_duration",
    "average_duration",
    "flow_idle_time",
    "Sequence number",
    "Drone_port",
    "urg_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "CoAP",
]
F = [c for c in x.columns[:-2] if c not in exclude]
assert len(F) == 50
rng = np.random.default_rng(42)
sets = []
m["split"] = "external"
for family, g in m.groupby("family"):
    if len(g) < 3:
        continue
    size = {"Regular": 250, "DoS": 60, "UDP_Flood": 60, "MITM": 50, "Video": 50}.get(
        family, 5
    )
    for attempt in range(10000):
        p = rng.permutation(g.index)
        a = max(1, round(len(g) * 0.25))
        b = max(1, round(len(g) * 0.075))
        groups = [
            ("test", p[:a], 50),
            ("validation", p[a : a + b], 15),
            ("train", p[a + b :], 135),
        ]
        if all(m.eligible[ids].sum() >= n * size for _, ids, n in groups):
            break
    else:
        raise ValueError(family)
    for part, ids, n in groups:
        m.loc[ids, "split"] = part
for family, g in m.groupby("family"):
    for part, h in g.groupby("split"):
        quota = {
            "Regular": 250,
            "DoS": 60,
            "UDP_Flood": 60,
            "MITM": 50,
            "Video": 50,
        }.get(family, 5)
        n = quota * dict(train=135, validation=15, test=50).get(part, 0) or 2000
        pool = np.flatnonzero(ok & x.capture.isin(h.index).values)
        sets.append(rng.choice(pool, n, replace=False))
idx = rng.permutation(np.concatenate(sets))
d = x.loc[idx, ["capture", "row"] + F].copy()
for c in ["family", "split"]:
    d[c] = d.capture.map(m[c])
d["attack"] = (d.family != "Regular").astype(int)
d = d[["capture", "row", "family", "split", "attack"] + F]
assert np.isfinite(d[F]).all().all() and not d[F].astype("float32").duplicated().any()
assert d.groupby("capture").split.nunique().max() == 1
r = pd.crosstab(d.family, d.split)
print(r)
r.to_csv("counts.csv")
m.to_csv("manifest.csv", index=False)
d[F] = d[F].astype("float32")
d.to_csv("data.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
