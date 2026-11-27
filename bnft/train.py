"""Fine-tuning loop with built-in diagnostics (optimizer size, backbone change,
BN statistics drift, representation similarity)."""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from .strategies import bn_layers, configure, set_bn_eval
from .utils import count_optimizer_elements


def _non_bn_weights(model):
    """Encoder conv/linear/LSTM weights (excludes norm layers)."""
    out = {}
    for mname, m in model.encoder.named_modules():
        if isinstance(m, (nn.Conv1d, nn.Linear, nn.LSTM)):
            for pname, p in m.named_parameters(recurse=False):
                out[f"{mname}.{pname}"] = p.detach().clone()
    return out


def _bn_stats(model):
    return [(m.running_mean.detach().clone(), m.running_var.detach().clone()) for m in bn_layers(model)]


@torch.no_grad()
def encoder_features(model, X, device, max_n=1000, batch_size=256):
    model.eval()
    X = X[:max_n]
    feats = [model.encoder(xb.to(device)).float().cpu() for (xb,) in DataLoader(TensorDataset(X), batch_size=batch_size)]
    return torch.cat(feats)


def linear_cka(A: torch.Tensor, B: torch.Tensor) -> float:
    A = A.double() - A.double().mean(0, keepdim=True)
    B = B.double() - B.double().mean(0, keepdim=True)
    num = (A.T @ B).norm() ** 2
    den = (A.T @ A).norm() * (B.T @ B).norm()
    return float(num / den) if den > 0 else float("nan")


@torch.no_grad()
def predict(model, X, device, batch_size=256):
    model.eval()
    return torch.cat([model(xb.to(device)).argmax(1).cpu()
                      for (xb,) in DataLoader(TensorDataset(X), batch_size=batch_size)]).numpy()


@torch.no_grad()
def _loss_on(model, X, y, device, crit):
    model.eval()
    return float(crit(model(X.to(device)), y.to(device)))


def finetune(model, strategy, X_fit, y_fit, X_test, y_test, device, *,
             X_unlabeled=None, X_val=None, y_val=None, epochs=100, batch_size=64,
             lr=1e-3, patience=10, min_steps=0, max_epochs=5000, early_stopping=True) -> dict:
    """`model` must already contain the (pre-trained or random) encoder and a
    fresh head. The number of epochs is max(epochs, ceil(min_steps / steps_per_epoch))
    so that tiny labeled sets still receive enough optimizer steps.
    early_stopping=False: fixed budget, the final model is evaluated.
    early_stopping=True: validation loss if X_val is given, else training loss.
    Test data is never used for selection."""
    model = model.to(device)
    w0 = _non_bn_weights(model)
    stats_pre = _bn_stats(model)
    bn_absmean = float(np.mean([s[0].abs().mean().item() for s in stats_pre])) if stats_pre else float("nan")
    bn_var_dev = float(np.mean([(s[1] - 1).abs().mean().item() for s in stats_pre])) if stats_pre else float("nan")

    cfg = configure(model, strategy, lr, X_unlabeled=X_unlabeled, device=device)
    stats0 = _bn_stats(model)                      # after AdaBN recalibration / BN->IN swap
    feats0 = encoder_features(model, X_test, device)

    opt = torch.optim.Adam(cfg.param_groups, lr=lr, weight_decay=1e-4)
    n_opt = count_optimizer_elements(opt)
    crit = nn.CrossEntropyLoss()
    bs = max(2, min(batch_size, len(X_fit)))
    loader = DataLoader(TensorDataset(X_fit, y_fit), batch_size=bs, shuffle=True,
                        drop_last=len(X_fit) > bs and len(X_fit) % bs == 1)
    spe = max(1, len(loader))
    epochs = int(min(max_epochs, max(epochs, -(-min_steps // spe))))
    warmup = 0
    if cfg.warmup_head_only:                      # 5% of the budget, at least 1 epoch
        warmup = max(1, int(round(0.05 * epochs)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    head_ids = {id(p) for p in model.head.parameters()}
    trainable_ids = {id(p) for g in cfg.param_groups for p in g["params"]}
    best, best_state, wait, ep_run, hist = float("inf"), None, 0, 0, []
    for ep in range(epochs):
        warm = ep < warmup
        for p in model.parameters():
            if id(p) in trainable_ids:
                p.requires_grad_(not warm or id(p) in head_ids)
        model.train()
        if cfg.bn_eval:
            set_bn_eval(model)
        tot, nb = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        ep_run = ep + 1
        if not early_stopping:
            continue
        crit_val = _loss_on(model, X_val, y_val, device, crit) if X_val is not None else tot / max(nb, 1)
        hist.append(crit_val)
        if crit_val < best - 1e-4:
            best, best_state, wait = crit_val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience and not warm:
                break
    def rel_change(w):
        num = sum(((w[k] - w0[k]) ** 2).sum().item() for k in w0)
        den = sum((w0[k] ** 2).sum().item() for k in w0)
        return (num ** 0.5) / max(den ** 0.5, 1e-12)

    change_trained = rel_change(_non_bn_weights(model))      # last epoch, before restoring best
    if best_state is not None:
        model.load_state_dict(best_state)

    preds = predict(model, X_test, device)
    yt = y_test.numpy()
    stats1 = _bn_stats(model)
    if stats0 and len(stats0) == len(stats1):
        mean_drift = float(np.mean([(a[0] - b[0]).pow(2).mean().sqrt().item() for a, b in zip(stats1, stats0)]))
        var_drift = float(np.mean([(a[1] - b[1]).pow(2).mean().sqrt().item() for a, b in zip(stats1, stats0)]))
    else:
        mean_drift = var_drift = float("nan")
    return {
        "accuracy": accuracy_score(yt, preds),
        "f1": f1_score(yt, preds, average="macro", zero_division=0),
        "precision": precision_score(yt, preds, average="macro", zero_division=0),
        "recall": recall_score(yt, preds, average="macro", zero_division=0),
        "epochs_run": ep_run,
        "n_steps": ep_run * spe,
        "es_criterion": ("val" if X_val is not None else "train") if early_stopping else "none",
        "best_es_loss": best,
        # diagnostics
        "n_opt_params": n_opt,
        "enc_rel_change": change_trained,                      # did the backbone train at all?
        "enc_rel_change_selected": rel_change(_non_bn_weights(model)),  # checkpoint actually evaluated
        "bn_absmean_start": bn_absmean,
        "bn_vardev_start": bn_var_dev,
        "bn_mean_drift_rms": mean_drift,
        "bn_var_drift_rms": var_drift,
        "cka_start_end": linear_cka(feats0, encoder_features(model, X_test, device)),
    }
