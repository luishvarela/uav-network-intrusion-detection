"""Exclude all copies of repeated feature vectors and count eligible records."""

import pandas as pd, numpy as np
from pathlib import Path

A = Path("audit")
m = pd.read_csv(A / "files.csv")
x = pd.read_pickle("merged.pkl")
exclude = [
    "ts",
    "max_duration",
    "min_duration",
    "average_duration",
    "sum_duration",
    "Drone_port",
    "Sequence number",
    "flow_idle_time",
    "urg_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "CoAP",
]
cols = [c for c in x.columns[:-2] if c not in exclude]
k = pd.util.hash_pandas_object(x[cols].astype("float32"), index=False)
ok = ~k.duplicated(False) & np.isfinite(x.IAT) & np.isfinite(x.Var_Payload)
m["eligible"] = x.capture[ok].value_counts()
m["family"] = m.label
for token in ["UDP_Flood", "hulk", "slowhttptest", "slowloris"]:
    m.loc[m.file.str.contains(token), "family"] = token
print(m.groupby("family").eligible.apply(list).to_string(), flush=True)
m.to_csv("capacity.csv", index=False)
np.save("ok.npy", ok)
