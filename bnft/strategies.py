"""Batch-Normalization handling strategies for fine-tuning.

All parameter groups are built as lists, and `configure()` asserts that the
optimizer is never empty.

Definitions (classifier head is always trainable):
  BN-U     all weights trainable, BN in train mode (stats updated, momentum 0.1).
  BN-F     BN in eval mode (pre-trained stats kept), gamma/beta frozen;
           conv/LSTM weights trainable.
  BN-P     BN in eval mode (pre-trained stats kept), gamma/beta trainable;
           conv/LSTM weights trainable.
  AdaBN    stats re-estimated on unlabeled target data (cumulative average over
           the whole set), then BN in eval mode; head-only warm-up for 5% of the budget,
           then everything trainable (Li et al., 2018 style).
  IN-Adapt every BatchNorm1d replaced by InstanceNorm1d(affine) initialised with
           the pre-trained gamma/beta; all weights trainable.
  BN-LR    BN in train mode; gamma/beta at lr x 0.1. NOTE: this does NOT slow
           the running-statistics update, which is governed by `momentum`
           (0.1, unchanged). Describe it in the paper as "low LR on the BN
           affine parameters".
  BN-LRM   (optional, not in the default set) BN-LR + running-stat momentum
           0.01, i.e. genuinely slow statistics. With few updates the stats lag
           behind the weights, so expect it to hurt in low-label regimes.
"""
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

STRATEGIES = ["BN-F", "BN-U", "BN-P", "AdaBN", "IN-Adapt", "BN-LR"]
OPTIONAL_STRATEGIES = ["BN-LRM"]


@dataclass
class StrategyConfig:
    name: str
    bn_eval: bool = False            # keep every BN layer in eval mode during training
    warmup_head_only: int = 0        # epochs training only the head
    param_groups: List[dict] = field(default_factory=list)


def bn_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]


def set_bn_eval(model: nn.Module):
    for m in bn_layers(model):
        m.eval()


def replace_bn_with_in(module: nn.Module):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm1d):
            new = nn.InstanceNorm1d(child.num_features, affine=True, track_running_stats=False)
            new.weight = nn.Parameter(child.weight.detach().clone())
            new.bias = nn.Parameter(child.bias.detach().clone())
            setattr(module, name, new.to(child.weight.device))
        else:
            replace_bn_with_in(child)


@torch.no_grad()
def recalibrate_bn(model: nn.Module, X: torch.Tensor, device, batch_size: int = 64):
    """AdaBN: exact (cumulative) re-estimation of BN statistics on X."""
    layers = bn_layers(model)
    old_m = [m.momentum for m in layers]
    model.eval()
    for m in layers:
        m.reset_running_stats()
        m.momentum = None            # cumulative moving average
        m.train()
    for (xb,) in DataLoader(TensorDataset(X), batch_size=batch_size):
        if xb.size(0) > 1:
            model(xb.to(device))
    for m, mom in zip(layers, old_m):
        m.momentum = mom
        m.eval()


def configure(model: nn.Module, strategy: str, lr: float, X_unlabeled=None, device="cpu") -> StrategyConfig:
    """Mutates `model` in place according to `strategy` and returns its config."""
    cfg = StrategyConfig(strategy)
    for p in model.parameters():
        p.requires_grad_(True)

    if strategy == "IN-Adapt":
        replace_bn_with_in(model)
    bn = bn_layers(model)
    bn_param_ids = {id(p) for m in bn for p in m.parameters()}

    if strategy == "BN-U":
        pass
    elif strategy == "BN-F":
        cfg.bn_eval = True
        for m in bn:
            for p in m.parameters():
                p.requires_grad_(False)
    elif strategy == "BN-P":
        cfg.bn_eval = True
    elif strategy == "AdaBN":
        if X_unlabeled is None:
            raise ValueError("AdaBN needs unlabeled target data")
        recalibrate_bn(model, X_unlabeled, device)
        cfg.bn_eval = True
        cfg.warmup_head_only = 5
    elif strategy == "IN-Adapt":
        pass
    elif strategy == "BN-LR":
        pass
    elif strategy == "BN-LRM":
        for m in bn:
            m.momentum = 0.01
    else:
        raise ValueError(f"Unknown strategy {strategy}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if strategy in ("BN-LR", "BN-LRM"):
        cfg.param_groups = [
            {"params": [p for p in trainable if id(p) not in bn_param_ids], "lr": lr},
            {"params": [p for p in trainable if id(p) in bn_param_ids], "lr": lr * 0.1},
        ]
    else:
        cfg.param_groups = [{"params": trainable, "lr": lr}]
    cfg.param_groups = [g for g in cfg.param_groups if len(g["params"]) > 0]

    n = sum(p.numel() for g in cfg.param_groups for p in g["params"])
    assert n > 0, f"{strategy}: optimizer would be empty"
    return cfg
