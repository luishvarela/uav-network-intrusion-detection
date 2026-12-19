"""Read capture CSVs in stable order and keep original row identifiers."""

from pathlib import Path
import zipfile, numpy as np, pandas as pd, sys

z = zipfile.ZipFile(sys.argv[1])
files = sorted(n for n in z.namelist() if n.endswith(".csv"))
A = Path("audit")
A.mkdir(exist_ok=True)
parts = []
meta = []
for i, n in enumerate(files):
    d = pd.read_csv(z.open(n), low_memory=False)
    if i == 0:
        cols = list(d)
    assert set(d) == set(cols), n
    d = d[cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    bad = ~np.isfinite(d)
    meta.append(
        [i, n, n.split("/")[-2], len(d), bad.any(axis=1).sum(), d.ts.min(), d.ts.max()]
    )
    d["capture"] = i
    d["row"] = np.arange(len(d))
    parts.append(d)
m = pd.DataFrame(
    meta, columns=["capture", "file", "label", "rows", "invalid", "start", "end"]
)
m.to_csv(A / "files.csv", index=False)
print(m.groupby("label").rows.agg(["sum", "size"]), flush=True)
x = pd.concat(parts, ignore_index=True)
del parts
print(x.shape, flush=True)
x.to_pickle("merged.pkl")
