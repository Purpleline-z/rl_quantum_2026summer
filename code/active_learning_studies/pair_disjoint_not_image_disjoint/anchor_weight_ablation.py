#!/usr/bin/env python3
"""Why do correct pair labels not raise ideal-image accuracy above anchors alone?  Diagnostic: vary the weight of the reference-anchor loss (default 0.25)
for initial-only and all-pool training, and add anchors-only as reference.  Exploratory; uses the frozen recipe (lr 3e-3, 3000 steps) otherwise.
Usage: PAIR_STUDY_SEEDS=202,303 python3 anchor_weight_ablation.py"""
import os
os.environ.setdefault("JU_RESULTS", "relabeled_v18_anchor_ablation")
import json, tempfile
from pathlib import Path
import torch
import relabeled_main_study as rms   # sets data/split switches and the patched Context.evaluate
import judgment_unit_study as jus
import frozen_encoder_reward_head as frozen

WEIGHTS = tuple(float(x) for x in os.environ.get("ABL_WEIGHTS", "0.25,1,4,16").split(","))  # 0 = pairs only (no reference-anchor loss)

def main():
    torch.set_num_threads(1); out = jus.OUT / "cells"; out.mkdir(parents=True, exist_ok=True)
    sched = json.loads((jus.single_study.OUT / "schedule.json").read_text()); lr, steps = sched["learning_rate"], sched["steps"]
    cache = frozen.load_feature_cache(jus.single_study.CACHE, jus.single_study.DATA)
    with tempfile.TemporaryDirectory() as scratch:
        for seed in jus.single_study.seeds():
            ctx = jus.Context(seed, Path(scratch), cache, "B", "groups", lr, steps); all_j = ctx.initial + ctx.pool
            for w in WEIGHTS:
                runs = {"anchors_only": jus.rows_of(ctx.exp, []), "initial_only": jus.rows_of(ctx.exp, ctx.initial), "full_pool": jus.rows_of(ctx.exp, all_j)}
                for name, rows in runs.items():
                    if w == 0 and name == "anchors_only": continue  # nothing but the bad-image term would train
                    f = out / f"seed{seed}_{name}_w{w}.json"
                    if f.exists(): continue
                    model = frozen.train_model(ctx.exp, ctx.features, [], lr, steps, rows=rows, anchor_weight=w)
                    r = ctx.evaluate(model); f.write_text(json.dumps({"seed": seed, "condition": name, "anchor_weight": w, **{k: r[k] for k in ("ideal_accuracy", "test_decisive_auc", "test_decisive_accuracy", "test_decisive_log_loss")}}))
            print("seed", seed, flush=True)

if __name__ == "__main__": main()
