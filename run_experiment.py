"""Main experiment: SSL pre-training of the real backbone + BN fine-tuning strategies.

Two settings:
  in-domain  pre-train and fine-tune on the same dataset (no distribution shift)
  transfer   pre-train on a source dataset, fine-tune on a different target
             (same modality, different conditions/cohort) -> BN statistics shift

Resumable: finished runs are read from <out>/raw_results.jsonl and skipped.
Pre-trained encoders are cached in <ckpt_dir>/ and shared across profiles.

Examples
  python run_experiment.py --profile smoke       # minutes, checks everything works
  python run_experiment.py --profile transfer    # 8 source->target pairs
  python run_experiment.py --profile benchmark   # 31 datasets, in-domain
  python run_experiment.py --profile benchmark --seeds 42 7   # lighter
"""
import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from bnft.data import (ALL_DATASETS, REPRESENTATIVE, TRANSFER_PAIRS, domain_of, labeled_subset,
                       load_dataset, split_validation)
from bnft.models import ARCHITECTURES, Classifier, build_encoder
from bnft.ssl import SSL_METHODS, pretrain
from bnft.strategies import OPTIONAL_STRATEGIES, STRATEGIES
from bnft.train import finetune
from bnft.utils import get_device, set_seed

MAIN_ARCHS = ["FCN", "ResNet1D", "InceptionTime"]          # LSTM-FCN behaved like FCN in the pilot
LABELS = ["5shot", "10shot", "full"]
COMMON = dict(batch_sizes=[64], pretrain_epochs=20, finetune_epochs=20, patience=10,
              pretrain_min_steps=2000, finetune_min_steps=1000)

PROFILES = {
    "smoke": dict(COMMON, datasets=["GunPoint", "BasicMotions"], pairs=[], archs=["FCN"],
                  ssl=["tnc", "contrastive", "none"], labels=["10shot"], seeds=[42],
                  pretrain_min_steps=200, finetune_min_steps=100),
    "audit": dict(COMMON, datasets=REPRESENTATIVE, pairs=[], archs=ARCHITECTURES, ssl=["tnc", "none"],
                  labels=["0.05", "0.2", "1.0"], seeds=[42, 7, 123]),
    "transfer": dict(COMMON, datasets=[], pairs=TRANSFER_PAIRS, archs=MAIN_ARCHS,
                     ssl=["tnc", "contrastive", "none"], labels=LABELS, seeds=[42, 7, 123]),
    "benchmark": dict(COMMON, datasets=ALL_DATASETS, pairs=[], archs=MAIN_ARCHS,
                      ssl=["tnc", "contrastive", "none"], labels=LABELS, seeds=[42, 7, 123]),
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, default="smoke")
    ap.add_argument("--datasets", nargs="+", help="in-domain datasets")
    ap.add_argument("--pairs", nargs="+", help="transfer pairs as SOURCE:TARGET")
    ap.add_argument("--archs", nargs="+", choices=ARCHITECTURES)
    ap.add_argument("--ssl", nargs="+", choices=SSL_METHODS + ["none"],
                    help="'none' = supervised from random init (reference baseline)")
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES + OPTIONAL_STRATEGIES, default=STRATEGIES)
    ap.add_argument("--none-all-strategies", action="store_true",
                    help="with ssl=none run all 6 strategies (default: only BN-U = standard supervised)")
    ap.add_argument("--labels", nargs="+", help="label regimes: 5shot, 10shot, full, or a ratio such as 0.2")
    ap.add_argument("--batch-sizes", nargs="+", type=int)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--pretrain-epochs", type=int)
    ap.add_argument("--finetune-epochs", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--pretrain-min-steps", type=int,
                    help="minimum SSL optimizer steps (epochs are increased for small datasets)")
    ap.add_argument("--finetune-min-steps", type=int,
                    help="minimum fine-tuning optimizer steps (epochs are increased for small labeled sets)")
    ap.add_argument("--pretrain-seed", type=int, default=0)
    ap.add_argument("--es", choices=["none", "train", "val"], default="none",
                    help="none = fixed step budget, evaluate final model (default); "
                         "val = early stopping on 20%% of the labeled set; train = on training loss")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="default: results_<profile>")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    a = ap.parse_args()
    for k, v in PROFILES[a.profile].items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    a.pairs = [tuple(p.split(":")) if isinstance(p, str) else tuple(p) for p in a.pairs]
    a.out = a.out or f"results_{a.profile}"
    return a


def run_key(r):
    return (r.get("source", r["dataset"]), r["dataset"], r["ssl_method"], r["architecture"], r["bn_strategy"],
            str(r.get("label_spec", r.get("label_ratio"))), int(r["batch_size"]), int(r["seed"]))


def get_encoder(args, data, arch, ssl, device):
    """Random encoder (ssl=none) or SSL pre-trained encoder (cached)."""
    set_seed(args.pretrain_seed)
    enc = build_encoder(arch, data["n_channels"])
    if ssl == "none":
        return enc.state_dict(), {}
    path = Path(args.ckpt_dir) / f"{data['name']}_{arch}_{ssl}_e{args.pretrain_epochs}_m{args.pretrain_min_steps}_s{args.pretrain_seed}.pt"
    if path.exists():
        blob = torch.load(path, map_location="cpu")
        return blob["state"], blob["log"]
    t0 = time.time()
    log = pretrain(enc, data["X_train"], ssl, args.pretrain_epochs, device, min_steps=args.pretrain_min_steps)
    log["pretrain_seconds"] = round(time.time() - t0, 1)
    state = {k: v.detach().cpu() for k, v in enc.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": state, "log": log}, path)
    return state, log


class DataCache:
    def __init__(self, max_items=3):
        self.items, self.max = {}, max_items

    def __call__(self, name):
        if name not in self.items:
            if len(self.items) >= self.max:
                self.items.pop(next(iter(self.items)))
            self.items[name] = load_dataset(name)
        return self.items[name]


def main():
    args = parse()
    device = get_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rfile = out / "raw_results.jsonl"
    done = set()
    if rfile.exists():
        for line in rfile.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add(run_key(r))
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    settings = [(d, d) for d in args.datasets] + [tuple(p) for p in args.pairs]
    jobs = []
    for src, tgt in settings:
        for ssl in args.ssl:
            strats = args.strategies if (ssl != "none" or args.none_all_strategies) else ["BN-U"]
            for arch in args.archs:
                for lab in args.labels:
                    for bs in args.batch_sizes:
                        for seed in args.seeds:
                            for st in strats:
                                jobs.append((src, tgt, ssl, arch, st, str(lab), int(bs), int(seed)))
    todo = [j for j in jobs if j not in done]
    print(f"device={device} | runs total={len(jobs)} pending={len(todo)} | results -> {rfile}")

    data_of, enc_cache = DataCache(), {}
    for (src, tgt, ssl, arch, st, lab, bs, seed) in tqdm(todo, unit="run"):
        try:
            data = data_of(tgt)
            sdata = data_of(src)
            if sdata["n_channels"] != data["n_channels"]:
                raise ValueError(f"channel mismatch {src}->{tgt}")
            key = (src, arch, ssl)
            if key not in enc_cache:
                if len(enc_cache) > 12:
                    enc_cache.clear()
                enc_cache[key] = get_encoder(args, sdata, arch, ssl, device)
            state, plog = enc_cache[key]

            set_seed(seed)
            idx = labeled_subset(data["y_train"], lab, seed)
            X_val = y_val = None
            fit_idx = idx
            if args.es == "val":
                sp = split_validation(data["y_train"], idx, 0.2, seed)
                if sp is not None:
                    fit_idx, val_idx = sp
                    X_val, y_val = data["X_train"][val_idx], data["y_train"][val_idx]
            enc = build_encoder(arch, data["n_channels"])
            enc.load_state_dict(state)
            model = Classifier(enc, data["n_classes"])
            m = finetune(model, st, data["X_train"][fit_idx], data["y_train"][fit_idx],
                         data["X_test"], data["y_test"], device,
                         X_unlabeled=data["X_train"], X_val=X_val, y_val=y_val,
                         epochs=args.finetune_epochs, batch_size=bs, lr=args.lr, patience=args.patience,
                         min_steps=args.finetune_min_steps, early_stopping=args.es != "none")
            row = dict(setting="in-domain" if src == tgt else "transfer", source=src, dataset=tgt,
                       domain=domain_of(tgt), ssl_method=ssl, architecture=arch, bn_strategy=st,
                       label_spec=lab, label_ratio=len(idx) / len(data["y_train"]), batch_size=bs,
                       seed=seed, n_labeled=int(len(idx)), **plog, **m)
        except Exception as e:  # keep going, but record the failure
            row = dict(source=src, dataset=tgt, ssl_method=ssl, architecture=arch, bn_strategy=st,
                       label_spec=lab, batch_size=bs, seed=seed, error=repr(e))
            tqdm.write(f"ERROR {src}->{tgt} {ssl} {arch} {st}: {e!r}")
        with open(rfile, "a") as f:
            f.write(json.dumps(row) + "\n")
    print("done.")


if __name__ == "__main__":
    main()
