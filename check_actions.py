import numpy as np

p = r"dataset/raw/videos/MineRLNavigate-v0/v3_absolute_grape_changeling-12_2293-4124/rendered.npz"

d = np.load(p)

keys = [
    "action$forward",
    "action$back",
    "action$left",
    "action$right"
]

for k in keys:
    values, counts = np.unique(d[k], return_counts=True)
    print(k, dict(zip(values.tolist(), counts.tolist())))
