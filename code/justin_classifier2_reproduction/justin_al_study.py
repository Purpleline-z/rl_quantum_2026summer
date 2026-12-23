#!/usr/bin/env python3
"""Active learning with Justin's Classifier2 recipe (frozen SimCLR encoder, K=32 augmentation bank) in the EXISTING judgment-unit framework.

Nothing of the framework is re-implemented: judgment_unit_study.py (Context, run_single, trajectory, choose, metrics_for), judgment_unit_strategies.py (all five
acquisition rules), frozen_encoder_reward_head.evaluate_model and pair_preference_endpoint.evaluate_full (the metrics) are imported and used as they are.
Only two methods are replaced:
  Context.fit      -> trains the head with Justin's unmodified train() through frozen_adapter.train_justin_frozen (from scratch at EVERY fit, same
                      initialisation/sampler seed = the study seed, exactly as the old head fits restarted from the same initial head), on the revealed judgments.
  Context.evaluate -> the old metrics + ideal_accuracy (as in relabeled_main_study.py) + confusion matrix and the training record of the fit.
Acquisition features: ctx.features is filled from the Justin bank's CLEAN features (eval transform, frozen encoder), so uncertainty / Fisher / core-set /
cluster-margin read the same features the classifier is evaluated on, and the CURRENT trained head (copied into a BTModel shell).
"""
from __future__ import annotations
import copy, json, os, resource, shutil, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for k, v in {"RHEED_DATASET_VERSION": "v1.8-relabeled", "RHEED_IDEAL_TEST_FRACTION": "0.4", "RHEED_IDEAL_UTILITY_FRACTION": "0", "JU_SPLIT": "B", "PAIR_STUDY_RESULTS": "relabeled_v18",
             "JU_RESULTS": "relabeled_v18_justin_frozen_al", "JU_OUT": "B_groups", "FEATURE_CACHE": "justin_bank (set only so that FrozenFeatures refuses to compute features itself)"}.items():
    os.environ.setdefault(k, v)
import numpy as np, torch
import frozen_adapter as A
import frozen_encoder_reward_head as frozen
import judgment_unit_study as jus
import judgment_unit_strategies as ju

jus.BUDGETS = (10, 20, 30, 40, 50, 60)        # as relabeled_main_study.py (the original main-study checkpoints)
MAIN = ("uncertainty", "core_set", "cluster_margin_pairwise", "fisher_dopt")
RANDOMS = ["random"] + [f"random_r{r}" for r in range(1, 5)]            # five Random replicates
jus.strategy_names = lambda: RANDOMS + list(MAIN)
EPOCHS = int(os.environ.get("JR_EPOCHS", 30))   # 30 = Justin original; the convergence-adjusted recipe changes only this number (and with it the cosine period)
BANK = A.Bank(os.environ.get("JR_BANK", str(HERE / "results" / "feature_bank_K32.pt")))
CACHE = {p: BANK.clean[i] for p, i in BANK.index.items()}               # clean features, keys = resolved paths (same keys as resolved_img1/2)

_orig_init = jus.Context.__init__
def _init(self, seed, scratch, cache, split, initial_mode, lr, steps, schedule=None):
    _orig_init(self, seed, scratch, CACHE, split, initial_mode, lr, steps, schedule)
    self.jdata = A.SeedData(seed, Path(scratch), exp=self.exp, split=(self.initial_groups, self.pool_groups, self.test))
    leaky = set(self.jdata.groups_with_sha_overlap)                       # byte-identical copies of held-out images: removed for EVERY strategy alike
    self.removed_sha_groups = sorted(leaky)
    self.initial = [j for j in self.initial if j[0] not in leaky]; self.pool = [j for j in self.pool if j[0] not in leaky]
    self.pool_index = {j: i for i, j in enumerate(self.pool)}
    held = self.jdata.held_out_sha
    for j in self.initial + self.pool: assert A.sha256(self.info[j]["img1"]) not in held and A.sha256(self.info[j]["img2"]) not in held
    self.fit_log = []
jus.Context.__init__ = _init

def _fit(self, judgments, head_seed=None):
    rows = jus.rows_of(self.exp, judgments); work = Path(tempfile.mkdtemp(prefix="jal_"))
    try: mj, info = A.train_justin_frozen(rows.reset_index(drop=True) if len(rows) else rows, self.jdata, BANK, self.seed if head_seed is None else head_seed, work, epochs=EPOCHS)
    finally: shutil.rmtree(work, ignore_errors=True)
    model = copy.deepcopy(self.features.base_model); model.reward_head = copy.deepcopy(mj.reward_head); model.eval()
    model.justin_model, model.justin_info = mj, {**info, "n_training_judgments": int(len(rows))}
    return model
jus.Context.fit = _fit

def _evaluate(self, model):
    out = endpoint_eval(self, model); r = frozen.evaluate_model(self.exp, self.features, model)
    full = A.evaluate(model.justin_model, self.jdata, BANK)
    assert abs(full["ideal_accuracy"] - r["test_accuracy"]) < 1e-12, "adapter evaluation disagrees with the original ideal-image evaluation"
    assert abs(full["pref_auc"] - out["test_decisive_auc"]) < 1e-9, "adapter AUC disagrees with the original preference AUC"
    info = model.justin_info
    out.update({"ideal_accuracy": r["test_accuracy"], "ideal_correct": r["test_correct"], "ideal_total": r["test_total"], "ideal_by_class": r["by_class"],
                "confusion": full["confusion"], "confusion_classes": full["classes"], "justin_holdout_accuracy": full["justin_holdout_accuracy"],
                "train": {"epoch_loss": [e["loss"] for e in info["epochs"]], "epoch_loss_pairwise": [e["loss_pairwise"] for e in info["epochs"]],
                          "epoch_loss_ideal": [e["loss_ideal"] for e in info["epochs"]], "epoch_loss_bad": [e["loss_bad"] for e in info["epochs"]],
                          "epoch_lr": [e["lr_after_step"] for e in info["epochs"]], "optimizer_updates": info["optimizer_updates"],
                          "source_proportions": info["source_proportions"], "seconds": info["train_seconds"], "n_training_judgments": info["n_training_judgments"]}})
    return out
endpoint_eval = jus.Context.evaluate
jus.Context.evaluate = _evaluate


def main() -> None:
    torch.set_num_threads(1)
    run_dir = jus.OUT / os.environ["JU_OUT"]; run_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("single", "sequential"): (run_dir / kind).mkdir(exist_ok=True)
    names = jus.strategy_names(); mode = os.environ.get("JU_MODE", "both")
    if os.environ.get("JU_ONLY"): names = [n for n in names if jus.family_of(n) in set(os.environ["JU_ONLY"].split(",")) or n in os.environ["JU_ONLY"].split(",")]
    config = {"upstream_commit": A.UPSTREAM_COMMIT, "budgets": list(jus.BUDGETS), "round": jus.ROUND, "strategies": names, "recipe": "Justin train_unified.train() unmodified; frozen encoder; K=32 augmented-view bank",
              "fit": "from scratch at every fit (fresh head init, seed = study seed; no warm start)", "epochs": EPOCHS, "samples_per_epoch": 500, "batch_size": 16, "lr": 1e-4, "weight_decay": 1e-4,
              "acquisition_features": "clean (eval-transform) features of the frozen encoder = bank['clean']", "bank_checkpoint_sha256": BANK.meta["checkpoint_sha256"]}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    with tempfile.TemporaryDirectory() as scratch:
        for seed in jus.single_study.seeds():
            started = time.monotonic(); ctx = jus.Context(seed, Path(scratch), None, "B", "groups", 0.0, 0)
            man = run_dir / f"manifest_seed{seed}.json"
            if not man.exists(): man.write_text(json.dumps({**ctx.manifest(), "removed_sha_overlap_groups": ctx.removed_sha_groups, "audit": ctx.jdata.audit(jus.rows_of(ctx.exp, ctx.initial + ctx.pool)),
                                                              "data_manifest": ctx.jdata.manifest()}, separators=(",", ":")))
            cell = run_dir / "single" / f"seed{seed}_initial_only.json"
            if not cell.exists(): cell.write_text(json.dumps({"seed": seed, "strategy": "initial_only", "pool_judgments": len(ctx.pool), "initial_judgments": len(ctx.initial), **ctx.evaluate(ctx.fit(ctx.initial))}))
            if mode in ("single", "both"): jus.run_single(ctx, names, run_dir / "single")
            if mode in ("sequential", "both"): jus.run_sequential(ctx, names, run_dir / "sequential")
            print(f"seed {seed}: pool {len(ctx.pool)} judgments; finished in {time.monotonic() - started:.0f}s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)

if __name__ == "__main__": main()
