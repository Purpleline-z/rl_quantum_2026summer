#!/usr/bin/env python3
"""Pre-flight checks for the Justin AL study (dev seeds). Usage: al_preflight.py consistency | masking | cells DIR"""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch
import justin_al_study as S                       # patches the framework exactly as in the formal run
import frozen_adapter as A
import judgment_unit_study as jus, judgment_unit_strategies as ju

def consistency():
    out = {}
    # 1. vendored upstream files == files at the recorded commit
    for f in ("train_unified.py", "evaluate.py"):
        up = subprocess.run(["git", "-C", "/home/user/ymeng3/quantum", "show", f"{A.UPSTREAM_COMMIT}:Classifier2/{f}"], capture_output=True).stdout
        out[f"upstream_{f}_identical"] = hashlib.sha256(up).hexdigest() == hashlib.sha256((A.HERE / "upstream" / f).read_bytes()).hexdigest()
    out["adapter_calls_unmodified_train"] = A.U.train.__module__ == "train_unified" and A.U.train.__code__.co_filename.endswith("upstream/train_unified.py")
    # 2. acquisition/evaluation features == Justin bank clean features == fresh recomputation with BOTH encoders
    d = A.SeedData(42, Path(tempfile.mkdtemp())); exp = d.exp; model = exp.make_model().eval(); tf = A.harness.frozen.transform() if hasattr(A.harness.frozen, "transform") else None
    import pairwise_active_learning_pipeline as P
    from PIL import Image
    rng = np.random.RandomState(0); paths = [p for p in rng.choice(sorted(S.BANK.index), 60, replace=False)]
    with torch.no_grad():
        ours = torch.stack([model.encoder(P.transform()(Image.open(p).convert("L")).unsqueeze(0))[0] for p in paths])
        jm = A.U.BradleyTerryModel(pretrained_encoder_path=str(A.CKPT)).eval()
        theirs = torch.stack([jm.encoder(A.U.get_transform(False)(Image.open(p).convert("L")).unsqueeze(0)).flatten(1)[0] for p in paths])
    bank = torch.stack([S.CACHE[p] for p in paths])
    out["max_abs_diff_bank_vs_framework_encoder"] = float((bank - ours).abs().max()); out["max_abs_diff_bank_vs_justin_encoder"] = float((bank - theirs).abs().max())
    out["encoder_weights_identical(framework vs Justin)"] = all(torch.equal(a, b) for a, b in zip(model.encoder.state_dict().values(), jm.encoder.state_dict().values()))
    out["max_abs_diff_framework_vs_justin_features"] = float((ours - theirs).abs().max())
    # 3. recipe constants as executed
    import inspect; src = inspect.getsource(A.U.train)
    out["recipe_in_train_source"] = {k: (k in src) for k in ("AdamW(model.parameters(), lr=lr, weight_decay=1e-4)", "CosineAnnealingLR(optimizer, T_max=epochs)", "clip_grad_norm_(model.parameters(), max_norm=1.0)", "batch_size=16", "samples_per_epoch=500", "epochs=30")}
    out["dropout_p"] = [m.p for m in jm.reward_head if isinstance(m, torch.nn.Dropout)]
    print(json.dumps(out, indent=1)); return out

def masking():
    """Unrevealed outcomes must not influence acquisition: same selections after permuting/flipping the hidden winners of all pool judgments (info AND exp.groups)."""
    res = {}
    for seed in (42, 79, 123):
        ctx = jus.Context(seed, Path(tempfile.mkdtemp()), None, "B", "groups", 0.0, 0); base = ctx.fit(ctx.initial)
        def picks(label):
            out = {}
            for name in S.MAIN:
                sel = None if name in ju.ENSEMBLE else ju.make_selector(name, ctx.exp)
                state = {"cands": jus.make_candidates(ctx, ctx.pool, ctx.initial, base, ctx.seed)}
                out[name] = {b: sorted(jus.choose(ctx, name, sel, ctx.pool, ctx.initial, base, b, ctx.seed, state)) for b in (10, 30, 60)}
            return out
        p1, p1b = picks("orig"), picks("orig-again")
        saved_info = {j: dict(ctx.info[j]) for j in ctx.pool}; saved_w = {g: ctx.exp.groups[g].Winner.copy() for g in {j[0] for j in ctx.pool}}
        rng = np.random.RandomState(seed)
        for mode in ("permute", "flip"):
            winners = [ctx.info[j]["winner"] for j in ctx.pool]
            new = list(rng.permutation(winners)) if mode == "permute" else [{"1": "2", "2": "1", "tie": "1", "not_apply": "2"}[w] for w in winners]
            for j, w in zip(ctx.pool, new):
                ctx.info[j]["winner"] = w; ctx.info[j]["decisive"] = w in ("1", "2"); ctx.exp.groups[j[0]].loc[j[1], "Winner"] = w
            p2 = picks(mode)
            for name in S.MAIN:
                for b in (10, 30, 60):
                    res[f"seed{seed}/{mode}/{name}/{b}"] = {"deterministic": p1[name][b] == p1b[name][b], "unchanged_under_hidden_outcome_change": p1[name][b] == p2[name][b]}
            for j in ctx.pool: ctx.info[j] = dict(saved_info[j])
            for g, w in saved_w.items(): ctx.exp.groups[g]["Winner"] = w
        # positive control: changing REVEALED labels (initial set) must be able to change selections
        rows_changed = 0
        orig_rows = jus.rows_of; init_rows = ctx.exp.rows_for(sorted({j[0] for j in ctx.initial}))
        for g in {j[0] for j in ctx.initial}: ctx.exp.groups[g]["Winner"] = ctx.exp.groups[g].Winner.map({"1": "2", "2": "1", "tie": "1", "not_apply": "2"})
        base2 = ctx.fit(ctx.initial)
        for name in ("uncertainty", "fisher_dopt", "cluster_margin_pairwise", "core_set"):
            sel = ju.make_selector(name, ctx.exp); state = {"cands": jus.make_candidates(ctx, ctx.pool, ctx.initial, base2, ctx.seed)}
            q = sorted(jus.choose(ctx, name, sel, ctx.pool, ctx.initial, base2, 30, ctx.seed, state))
            res[f"seed{seed}/positive_control_revealed_labels_flipped/{name}/30"] = {"selection_changed": q != p1[name][30]}
        del ctx
    bad = {k: v for k, v in res.items() if ("unchanged_under_hidden_outcome_change" in v and not (v["unchanged_under_hidden_outcome_change"] and v["deterministic"]))}
    print(json.dumps(res, indent=0)); print("MASKING TEST:", "PASS" if not bad else f"FAIL {bad}"); return res

def cells(d):
    d = Path(d); problems = []; rows = []; updates = 32 * json.load(open(d / "config.json"))["epochs"] if (d / "config.json").exists() else 960
    for seed in sorted({int(f.name.split("_")[0][4:]) for f in (d / "single").glob("seed*_*.json")}):
        man = json.load(open(d / f"manifest_seed{seed}.json")); init = [tuple(x) for x in man["initial"]]; npool = len(man["pool"])
        for kind in ("single", "sequential"):
            prev = {}
            for f in sorted((d / kind).glob(f"seed{seed}_*.json")):
                c = json.load(open(f)); 
                if "checkpoints" not in c: continue
                if c["initial_judgments"] != len(init) or c["pool_judgments"] != npool: problems.append((f.name, "initial/pool size differs from manifest"))
                last = None
                for b, m in c["checkpoints"].items():
                    sel = m["selected"]; ok = len(sel) == int(b) and len(set(sel)) == int(b) and all(0 <= x < npool for x in sel) and m["n_revealed"] == int(b) and m["train"]["n_training_judgments"] == len(init) + int(b) and m["train"]["optimizer_updates"] == updates
                    if not ok: problems.append((f.name, b, "budget/selection/updates"))
                    if kind == "sequential" and last is not None and not set(last) <= set(sel): problems.append((f.name, b, "not nested"))
                    last = sel
                    rows.append({"seed": seed, "kind": kind, "strategy": c["strategy"], "budget": int(b), "loss_last5": float(np.mean(m["train"]["epoch_loss"][-5:])), "loss_first5": float(np.mean(m["train"]["epoch_loss"][:5])),
                                 "pairwise": float(np.nanmean([x for x in m["train"]["epoch_loss_pairwise"][-5:] if x is not None] or [np.nan])), "ideal": float(np.mean(m["train"]["epoch_loss_ideal"][-5:])), "bad": float(np.mean(m["train"]["epoch_loss_bad"][-5:])), "sec": m["train"]["seconds"]})
    import pandas as pd; df = pd.DataFrame(rows)
    print("problems:", problems or "none"); print(df.groupby(["kind", "budget"])[["loss_first5", "loss_last5", "pairwise", "ideal", "bad", "sec"]].mean().round(3).to_string()); df.to_csv(d / "convergence_by_budget.csv", index=False)

if __name__ == "__main__":
    {"consistency": consistency, "masking": masking, "cells": lambda: cells(sys.argv[2])}[sys.argv[1]]()
