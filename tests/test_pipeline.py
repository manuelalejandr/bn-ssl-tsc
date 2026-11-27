"""End-to-end test with synthetic data (no download): in-domain + transfer, resume, analysis."""
import json
import sys

import analyze
import run_experiment
from sanity_checks import synthetic


def fake_load(name):
    seed = {"Src": 1, "Tgt": 2}.get(name, 0)
    return {**synthetic(seed=seed), "name": name}


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "load_dataset", fake_load)
    out = tmp_path / "res"
    argv = ["run_experiment.py", "--profile", "smoke", "--datasets", "GunPoint", "--pairs", "Src:Tgt",
            "--archs", "FCN", "--ssl", "tnc", "contrastive", "none", "--labels", "5shot", "full",
            "--device", "cpu", "--out", str(out), "--ckpt-dir", str(tmp_path / "ck"),
            "--finetune-min-steps", "20", "--pretrain-min-steps", "20"]
    monkeypatch.setattr(sys, "argv", argv)
    run_experiment.main()
    rows = [json.loads(l) for l in (out / "raw_results.jsonl").read_text().splitlines()]
    # 2 settings x 2 labels x (6 + 6 + 1)
    assert len(rows) == 52 and not any("error" in r for r in rows), [r.get("error") for r in rows][:3]
    assert {r["setting"] for r in rows} == {"in-domain", "transfer"}
    assert all(r["n_opt_params"] > 0 and r["enc_rel_change"] > 0 for r in rows)
    assert all(r["bn_absmean_start"] > 1e-3 for r in rows if r["ssl_method"] != "none")
    assert {r["n_labeled"] for r in rows if r["label_spec"] == "5shot"} == {15}   # 3 classes x 5
    run_experiment.main()                                                          # resume: nothing new
    assert len((out / "raw_results.jsonl").read_text().splitlines()) == 52
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--results", str(out)])
    analyze.main()
    assert (out / "analysis" / "report.md").exists()
