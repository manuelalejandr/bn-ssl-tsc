"""Analysis of <results>/raw_results.jsonl -> tables, statistics and figures.

  python analyze.py --results results_transfer
  python analyze.py --results results_benchmark results_transfer   # combined
Outputs go to <first results dir>/analysis/.

Statistical unit ("block"): a dataset (in-domain) or a source->target pair
(transfer); metrics are first averaged over architectures, label regimes and seeds
within each block (Demsar, 2006). Run-level tests are NOT reported because runs
sharing a dataset are not independent.
"""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ORDER = ["BN-U", "BN-LR", "BN-F", "BN-P", "AdaBN", "IN-Adapt", "BN-LRM"]
LABEL_ORDER = ["5shot", "10shot", "full", "0.05", "0.2", "1.0"]
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}   # Demsar (2006)


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def load(dirs):
    rows = []
    for d in dirs:
        for line in (Path(d) / "raw_results.jsonl").read_text().splitlines():
            rows.append(json.loads(line))
    errs = [r for r in rows if "error" in r]
    df = pd.DataFrame([r for r in rows if "error" not in r])
    if "source" not in df:
        df["source"] = df["dataset"]
    df["source"] = df["source"].fillna(df["dataset"])
    if "setting" not in df:
        df["setting"] = "in-domain"
    df["setting"] = df["setting"].fillna("in-domain")
    if "label_spec" not in df:
        df["label_spec"] = df["label_ratio"].astype(str)
    df["label_spec"] = df["label_spec"].astype(str)
    df["block"] = np.where(df["setting"] == "transfer", df["source"] + "->" + df["dataset"], df["dataset"])
    df = df.drop_duplicates(["source", "dataset", "ssl_method", "architecture", "bn_strategy",
                             "label_spec", "batch_size", "seed"], keep="last")
    return df, errs


def integrity(df, errs):
    L = ["# Integrity report", "", f"- valid runs: {len(df)}; failed runs: {len(errs)}"]
    L.append(f"- runs with empty optimizer: {int((df['n_opt_params'] <= 0).sum())}")
    L.append(f"- runs whose backbone did not change: {int((df['enc_rel_change'] < 1e-6).sum())}")
    ssl = df[df["ssl_method"] != "none"]
    L.append(f"- SSL runs starting from default BN stats: {int((ssl['bn_absmean_start'] < 1e-3).sum())}")
    pre = ssl.drop_duplicates(["source", "architecture", "ssl_method"])
    weak = pre[pre["pretrain_loss_last"] > 0.9 * pre["pretrain_loss_first"]]
    L.append(f"- pre-trainings whose loss fell by less than 10%: {len(weak)} of {len(pre)}")
    if len(weak):
        L.append("  " + ", ".join(f"{r.source}/{r.architecture}/{r.ssl_method}" for r in weak.itertuples()))
    if errs:
        L.append("- first errors: " + "; ".join(f"{e.get('source')}->{e.get('dataset')} {e['error'][:80]}"
                                                 for e in errs[:5]))
    return "\n".join(L)


def friedman_block(df, title):
    """Friedman + Nemenyi CD + pairwise Wilcoxon-Holm over blocks for one setting/ssl."""
    piv = df.pivot_table(values="f1", index="block", columns="bn_strategy", aggfunc="mean").dropna()
    strats = [s for s in ORDER if s in piv.columns]
    piv = piv[strats]
    rep = [f"### {title}: {len(piv)} blocks x {len(strats)} strategies"]
    if len(piv) < 3 or len(strats) < 3:
        return "\n".join(rep + ["not enough blocks for Friedman"]), None
    chi2, p = friedmanchisquare(*[piv[s].values for s in strats])
    ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
    k, n = len(strats), len(piv)
    cd = Q05.get(k, float("nan")) * math.sqrt(k * (k + 1) / (6 * n))
    rep += [f"Friedman chi2={chi2:.3f}, p={p:.3g}; Nemenyi CD(0.05)={cd:.3f}", "Mean rank / mean macro-F1:"]
    rep += [f"  {s:9s} {r:.2f} / {piv[s].mean():.4f}" for s, r in ranks.items()]
    pairs = list(combinations(strats, 2))
    pv = [1.0 if np.allclose(piv[a], piv[b]) else wilcoxon(piv[a], piv[b]).pvalue for a, b in pairs]
    rep.append("Pairwise Wilcoxon signed-rank over blocks (Holm):")
    rep += [f"  {a} vs {b}: diff={float((piv[a] - piv[b]).mean()):+.4f} p_holm={q:.3g}"
            for (a, b), q in zip(pairs, holm(np.array(pv)))]
    return "\n".join(rep), (ranks, cd)


def gain_vs_scratch(df):
    """Per block x arch x label x seed: SSL F1 minus supervised-from-scratch F1 (same target)."""
    ref = (df[df["ssl_method"] == "none"]
           .groupby(["dataset", "architecture", "label_spec", "seed"])["f1"].mean().rename("f1_scratch"))
    ssl = df[df["ssl_method"] != "none"].join(ref, on=["dataset", "architecture", "label_spec", "seed"])
    ssl["gain"] = ssl["f1"] - ssl["f1_scratch"]
    per_block = ssl.groupby(["setting", "ssl_method", "bn_strategy", "label_spec", "block"])["gain"].mean()
    tab = per_block.groupby(["setting", "ssl_method", "bn_strategy", "label_spec"]).agg(
        mean_gain="mean", blocks_positive=lambda s: int((s > 0).sum()), blocks=lambda s: int(s.size))
    return tab.round(4), per_block


def plot_ranks(ranks, cd, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(ranks) + 1.2))
    ax.barh(ranks.index, ranks.values, color="#4C78A8")
    ax.axvline(ranks.values[0] + cd, ls="--", c="crimson", label=f"best + CD ({cd:.2f})")
    ax.invert_yaxis(); ax.set_xlabel("Mean rank (lower is better)"); ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_labels(df, path, title):
    piv = df.pivot_table(values="f1", index="label_spec", columns="cfg", aggfunc="mean")
    piv = piv.loc[[l for l in LABEL_ORDER if l in piv.index]]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c in piv.columns:
        ax.plot(piv.index, piv[c], marker="o", label=c, ls="--" if c.startswith("none") else "-")
    ax.set_xlabel("Labels"); ax.set_ylabel("Macro-F1"); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"])
    a = ap.parse_args()
    out = Path(a.results[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df, errs = load(a.results)
    report = [integrity(df, errs)]
    print(report[0])

    tab = (df.groupby(["setting", "ssl_method", "bn_strategy", "label_spec"])["f1"]
           .agg(["mean", "std", "count"]).round(4))
    tab.to_csv(out / "table_f1.csv")
    report += ["", "# Macro-F1 (mean over runs)", "```", tab.to_string(), "```"]

    if "none" in df["ssl_method"].values:
        g, per_block = gain_vs_scratch(df)
        g.to_csv(out / "table_gain_vs_scratch.csv")
        per_block.to_csv(out / "gain_vs_scratch_per_block.csv")
        report += ["", "# SSL gain over supervised-from-scratch (per-block mean; blocks with gain > 0)",
                   "```", g.to_string(), "```"]

    diag = (df.groupby(["setting", "ssl_method", "bn_strategy"])
            [["n_steps", "enc_rel_change", "bn_mean_drift_rms", "bn_var_drift_rms", "cka_start_end"]]
            .mean().round(4))
    diag.to_csv(out / "table_diagnostics.csv")
    report += ["", "# Diagnostics", "```", diag.to_string(), "```", "", "# Statistical tests over blocks"]

    for setting in sorted(df["setting"].unique()):
        for ssl in sorted(s for s in df["ssl_method"].unique() if s != "none"):
            sub = df[(df["setting"] == setting) & (df["ssl_method"] == ssl)]
            if sub.empty:
                continue
            for lab in [None] + [l for l in LABEL_ORDER if l in sub["label_spec"].unique()]:
                part = sub if lab is None else sub[sub["label_spec"] == lab]
                title = f"{setting} / {ssl} / {'all labels' if lab is None else lab}"
                txt, res = friedman_block(part, title)
                report += ["", txt]
                if res is not None and lab is None:
                    plot_ranks(*res, title, out / f"ranks_{setting}_{ssl}.png")
            both = df[df["setting"] == setting].copy()
            both["cfg"] = both["ssl_method"] + "/" + both["bn_strategy"]
            plot_labels(both[both["ssl_method"].isin([ssl, "none"])], out / f"f1_vs_labels_{setting}_{ssl}.png",
                        f"Macro-F1 vs labels - {setting} - {ssl}")

    blk = df.copy()
    blk["cfg"] = blk["ssl_method"] + "/" + blk["bn_strategy"]
    blk.pivot_table(values="f1", index=["setting", "block"], columns="cfg", aggfunc="mean").round(4) \
        .to_csv(out / "table_f1_per_block.csv")
    (out / "report.md").write_text("\n".join(report) + "\n")
    df.to_csv(out / "all_results.csv", index=False)
    print("\n".join(report[1:]))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
