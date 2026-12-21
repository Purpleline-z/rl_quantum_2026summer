#!/usr/bin/env python3
"""Convergence check for the frozen-feature reward head (run BEFORE any strategy comparison).

Question: with the recipe used for every round (full-batch AdamW), after how many steps does the training loss stop changing,
and do the held-out metrics stop changing too?  Uses development seeds only; chooses nothing from held-out numbers (diagnostic only).
For each development seed, label count and learning rate one run of MAX_STEPS steps is recorded; training is deterministic, so a run of N steps
is exactly the first N steps of a longer run.  Output: results/relabeled_v18_convergence/convergence.csv
"""
import os, sys, tempfile, random
from pathlib import Path
import numpy as np, pandas as pd, torch
import frozen_encoder_reward_head as frozen
import pair_preference_endpoint as endpoint
import run_frozen_encoder_task3 as harness
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; DATA = HERE.parents[2] / "data"; CACHE = Path(os.environ["FEATURE_CACHE"]) if os.environ.get("FEATURE_CACHE") else harness.OUT / "simclr_feature_cache.pt"
OUT = HERE / "results" / os.environ.get("CONVERGENCE_RESULTS", "relabeled_v18_convergence"); MAX_STEPS = 6000; CHECK = (100, 300, 1000, 2000, 3000, 4500, 6000)
LRS = (1e-3, 3e-3, 1e-2); EXTRA_GROUPS = (0, 10, 40, 100)  # groups added to the 10 initial ones (100 ~ nearly the whole pool)

class Wrap:  # evaluate_* only need .reward_head
    def __init__(self, head): self.reward_head = head

def main(seed: int) -> None:
    torch.set_num_threads(1); scratch = Path(tempfile.mkdtemp()); cache = frozen.load_feature_cache(CACHE, DATA)
    exp = harness.make_experiment(seed, str(DATA), scratch); initial, candidates = exp.load_and_split(); features = frozen.FrozenFeatures(exp, cache)
    initial, pool, _, heldout = endpoint.split_classifier2_style(exp, initial, candidates)
    order = harness.reference_batch(pool, seed, len(pool)); rows = []
    for extra in EXTRA_GROUPS:
        ids = initial + order[:extra]
        for lr in LRS:
            log = {}; losses = []
            def hook(step, loss, head):
                losses.append(loss)
                if step + 1 in CHECK:
                    m = Wrap(head); pe = endpoint.evaluate_preferences(exp, features, m, heldout); acc = frozen.evaluate_model(exp, features, m)["test_accuracy"]
                    log[step + 1] = (pe["decisive_accuracy"], pe["decisive_log_loss"], acc)
            frozen.train_model(exp, features, ids, lr, MAX_STEPS, on_step=hook)
            for s in CHECK:
                window = losses[int(.9 * s):s]; rel = (np.mean(losses[int(.8 * s):int(.9 * s)]) - np.mean(window)) / max(abs(np.mean(window)), 1e-9) if s >= 100 else float("nan")
                pa, pl, acc = log[s]
                rows.append({"seed": seed, "groups": len(ids), "lr": lr, "steps": s, "train_loss": float(np.mean(window)), "rel_loss_drop_last_10pct": float(rel),
                             "heldout_pref_accuracy": pa, "heldout_pref_log_loss": pl, "ideal_accuracy": acc})
        print(f"seed {seed} groups {len(ids)} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(OUT / f"convergence_seed{seed}.csv", index=False)

if __name__ == "__main__": main(int(sys.argv[1]))
