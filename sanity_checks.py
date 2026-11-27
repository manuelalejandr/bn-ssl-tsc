"""Offline sanity checks (synthetic data, no download, ~1-2 min on a laptop).

Verifies, for every architecture and strategy:
   - the optimizer is non-empty,
   - SSL pre-training changes the encoder and leaves non-default BN stats,
   - the pre-trained weights are really loaded into the classifier,
   - running stats stay fixed under BN-F/BN-P and move under BN-U/BN-LR,
   - backbone weights move under every strategy.
Exit code 1 if any check fails.
"""
import sys

import numpy as np
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore", message=".*padding='same'.*")

from bnft.data import make_dataset
from bnft.models import ARCHITECTURES, Classifier, build_encoder
from bnft.ssl import pretrain
from bnft.strategies import OPTIONAL_STRATEGIES, STRATEGIES
from bnft.train import finetune
from bnft.utils import get_device, set_seed

FAIL = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def synthetic(n=120, L=96, C=2, k=3, seed=0):
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, L)
    X, y = [], []
    for i in range(n):
        c = i % k
        base = np.sin(2 * np.pi * (c + 1) * 2 * t + rng.rand())
        X.append(np.stack([base + 0.3 * rng.randn(L) for _ in range(C)]))
        y.append(c)
    X, y = np.array(X, np.float32), np.array(y)
    return make_dataset("synthetic", X[:90], y[:90], X[90:], y[90:])


def main():
    device = get_device("cpu" if "--cpu" in sys.argv else "auto")
    print(f"Sanity checks (device={device})")
    d = synthetic()
    for arch in ARCHITECTURES:
        print(f"-- {arch}")
        set_seed(0)
        enc = build_encoder(arch, d["n_channels"])
        w_init = {k: v.clone() for k, v in enc.state_dict().items()}
        log = pretrain(enc, d["X_train"], "tnc", epochs=3, device=device)
        state = {k: v.detach().cpu() for k, v in enc.state_dict().items()}
        changed = any(not torch.equal(w_init[k], state[k]) for k in state if "num_batches" not in k)
        check(changed, "SSL pre-training modifies encoder")
        rm = [v for k, v in state.items() if k.endswith("running_mean")]
        check(float(torch.cat(rm).abs().mean()) > 1e-3, "pre-trained BN running_mean is not the default 0")

        for st in STRATEGIES + OPTIONAL_STRATEGIES:
            e2 = build_encoder(arch, d["n_channels"])
            e2.load_state_dict(state)
            same = all(torch.equal(e2.state_dict()[k], state[k]) for k in state)
            model = Classifier(e2, d["n_classes"])
            r = finetune(model, st, d["X_train"], d["y_train"], d["X_test"], d["y_test"], device,
                         X_unlabeled=d["X_train"], epochs=8, batch_size=16, patience=50)
            ok = (same and r["n_opt_params"] > 0 and r["enc_rel_change"] > 1e-6)
            if st in ("BN-F", "BN-P"):
                ok &= r["bn_mean_drift_rms"] == 0.0
            if st in ("BN-U", "BN-LR", "BN-LRM"):
                ok &= r["bn_mean_drift_rms"] > 0.0
            check(ok, f"{st:8s} opt_params={r['n_opt_params']:>8d} enc_change={r['enc_rel_change']:.4f} "
                      f"bn_drift={r['bn_mean_drift_rms']:.4f} f1={r['f1']:.3f}")
    print(f"\n{'ALL CHECKS PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
