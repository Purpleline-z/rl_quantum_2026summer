#!/usr/bin/env python3
"""Main study on the relabeled v1.8 data (judgment unit, sequential rounds of 10 judgments, split B, 88 reference / 56 ideal-test images, no validation set).

Thin wrapper over judgment_unit_study.py: sets the data/split switches, adds the ideal-image classification accuracy next to the held-out preference
metrics, restricts the strategies to Random (5 replicates) + Uncertainty, Core-set, Cluster-Margin, Fisher D-optimal and records budgets 10..60.
Usage:  PAIR_STUDY_SEEDS=202,303 python3 relabeled_main_study.py          (needs results/relabeled_v18/schedule.json with learning_rate and steps)
        RELABELED_CONDITIONS=1 ... python3 relabeled_main_study.py          (reference conditions instead: anchors only, all pool labels, shuffled labels)
"""
import os
for k, v in {"RHEED_DATASET_VERSION": "v1.8-relabeled", "RHEED_IDEAL_TEST_FRACTION": "0.4", "RHEED_IDEAL_UTILITY_FRACTION": "0", "JU_SPLIT": "B", "JU_MODE": "sequential",
             "PAIR_STUDY_RESULTS": "relabeled_v18", "JU_RESULTS": "relabeled_v18_main", "JU_THREADS": "1", "JU_OUT": "B_groups"}.items():
    os.environ.setdefault(k, v)
import json, random, tempfile
from pathlib import Path
import numpy as np
import torch
import frozen_encoder_reward_head as frozen
import judgment_unit_study as jus
import judgment_unit_strategies as ju

jus.BUDGETS = (10, 20, 30, 40, 50, 60)
jus.ROUND = int(os.environ.get("RELABELED_ROUND", jus.ROUND))  # sensitivity check: rounds of 5 judgments instead of 10
MAIN = ("uncertainty", "core_set", "cluster_margin_pairwise", "fisher_dopt")
# Random replicates 0 and 1 first (replicate 1 vs 0 is the Random-vs-Random check); replicates 2-4 only on request (RELABELED_EXTRA_RANDOM=1)
jus.strategy_names = lambda: (["random", "random_r1"] + list(MAIN)) if not os.environ.get("RELABELED_EXTRA_RANDOM") else ["random_r2", "random_r3", "random_r4"]
if os.environ.get("RELABELED_STRATEGIES"):  # explicit strategy list (e.g. the rules that were significant in the earlier study); Random replicates 0 and 1 are always included
    jus.strategy_names = lambda: ["random", "random_r1"] + os.environ["RELABELED_STRATEGIES"].split(",")
if os.environ.get("RELABELED_ANCHOR_WEIGHT"):  # robustness check: weight of the reference-anchor loss in every fit (default 0.25)
    _orig_train = frozen.train_model
    frozen.train_model = lambda *a, **k: _orig_train(*a, **{**k, "anchor_weight": float(os.environ["RELABELED_ANCHOR_WEIGHT"])})
_orig_evaluate = jus.Context.evaluate
def _evaluate(self, model):
    out = _orig_evaluate(self, model); r = frozen.evaluate_model(self.exp, self.features, model)
    out.update({"ideal_accuracy": r["test_accuracy"], "ideal_correct": r["test_correct"], "ideal_total": r["test_total"], "ideal_by_class": r["by_class"]}); return out
jus.Context.evaluate = _evaluate


def conditions() -> None:
    """Reference points per seed: no pair labels, initial only, every pool judgment, every pool judgment with winners shuffled within type."""
    run_dir = jus.OUT / os.environ["JU_OUT"] / "conditions"; run_dir.mkdir(parents=True, exist_ok=True); torch.set_num_threads(1)
    sched = json.loads((jus.single_study.OUT / "schedule.json").read_text()); lr, steps = sched["learning_rate"], sched["steps"]
    cache = frozen.load_feature_cache(jus.single_study.CACHE, jus.single_study.DATA)
    with tempfile.TemporaryDirectory() as scratch:
        for seed in jus.single_study.seeds():
            ctx = jus.Context(seed, Path(scratch), cache, "B", "groups", lr, steps)
            all_j = ctx.initial + ctx.pool; rows = jus.rows_of(ctx.exp, all_j).copy()
            shuffled = rows.copy(); rng = random.Random(seed * 17 + 5)
            for t in shuffled.type_idx.unique():  # permute winners among rows of the same type (keeps type-wise label rates, destroys pair-label relation)
                idx = shuffled.index[shuffled.type_idx == t]; vals = shuffled.loc[idx, "Winner"].tolist(); rng.shuffle(vals); shuffled.loc[idx, "Winner"] = vals
            cells = {"anchors_only": frozen.train_model(ctx.exp, ctx.features, [], lr, steps, rows=jus.rows_of(ctx.exp, [])),
                     "initial_only": ctx.fit(ctx.initial), "full_pool": ctx.fit(all_j),
                     "full_pool_shuffled": frozen.train_model(ctx.exp, ctx.features, [], lr, steps, rows=shuffled)}
            for name, model in cells.items():
                (run_dir / f"seed{seed}_{name}.json").write_text(json.dumps({"seed": seed, "condition": name, "pool_judgments": len(ctx.pool), **ctx.evaluate(model)}))
            print("conditions seed", seed, flush=True)


if __name__ == "__main__":
    conditions() if os.environ.get("RELABELED_CONDITIONS") else jus.main()
