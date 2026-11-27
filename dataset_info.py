"""Export metadata of every dataset used (train/test size, length, channels, classes).

  python dataset_info.py            -> dataset_info.csv
"""
import csv

import numpy as np

from bnft.data import ALL_DATASETS, TRANSFER_PAIRS, domain_of, load_dataset

names = sorted(set(ALL_DATASETS) | {d for p in TRANSFER_PAIRS for d in p})
rows = []
for n in names:
    d = load_dataset(n)
    counts = np.bincount(d["y_train"].numpy(), minlength=d["n_classes"])
    rows.append(dict(dataset=n, domain=domain_of(n), n_train=len(d["y_train"]), n_test=len(d["y_test"]),
                     length=d["seq_len"], channels=d["n_channels"], classes=d["n_classes"],
                     min_class_train=int(counts.min())))
    print(rows[-1])
with open("dataset_info.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("saved dataset_info.csv")
