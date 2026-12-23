#!/usr/bin/env python3
"""Training-only convergence study on dev seeds (see CONVERGENCE_CRITERION.md).  No held-out metric is computed here.
Usage: convergence_study.py OUT_DIR EPOCHS[,EPOCHS...]"""
import json, random, sys, tempfile
from pathlib import Path
import numpy as np, torch
import frozen_adapter as A

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); ladder = [int(x) for x in sys.argv[2].split(",")]
bank = A.Bank(str(A.HERE / "results" / "feature_bank_K32.pt")); torch.set_num_threads(1)
import os
for seed in [int(x) for x in os.environ.get("CS_SEEDS", "42,79,123").split(",")]:
    d = A.SeedData(seed, Path(tempfile.mkdtemp()))
    init_pairs = set(d.initial); rows = d.train_rows; is_init = rows.pair_id.isin(init_pairs).to_numpy()
    initial, pool = rows[is_init].reset_index(drop=True), rows[~is_init].reset_index(drop=True)
    levels = {"0": initial, "full_pool": rows.reset_index(drop=True)}
    for k in (10, 30, 60):                                   # randomly revealed pool judgments (fixed draw per seed and budget)
        idx = sorted(random.Random(seed * 100 + k).sample(range(len(pool)), k)); levels[str(k)] = A.pd.concat([initial, pool.iloc[idx]], ignore_index=True)
    for level, lr_rows in levels.items():
        for E in ladder:
            f = out / f"seed{seed}_level{level}_E{E}.json"
            if f.exists(): continue
            _, info = A.train_justin_frozen(lr_rows, d, bank, seed, Path(tempfile.mkdtemp()), epochs=E, diag_n=1500)
            f.write_text(json.dumps({"seed": seed, "level": level, "epochs": E, "n_training_judgments": int(len(lr_rows)), "train_seconds": info["train_seconds"],
                                     "source_proportions": info["source_proportions"], "optimizer_updates": info["optimizer_updates"], "epoch_loss_noisy": [e["loss"] for e in info["epochs"]],
                                     "lr": [e["lr_after_step"] for e in info["epochs"]], "diagnostic": info["diagnostic"]}, separators=(",", ":")))
            print(f"seed {seed} level {level} E {E}: {info['train_seconds']:.0f}s", flush=True)
