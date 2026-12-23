#!/usr/bin/env python3
"""Validate the K=32 augmentation-bank approximation against exact per-draw live augmentation (frozen encoder, BatchNorm eval, condition-A rows,
Justin's original 30-epoch recipe).  Per dev seed s: bank and live each trained with two different training seeds (s, s+1000), so the
bank-vs-live difference can be read against the run-to-run (training-seed) difference that exists within ONE method.  Resumable; one JSON per run.
usage: bank_validation.py SEED[,SEED..] [OUTDIR]  (env BV_EPOCHS, default 30)"""
import json, os, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import torch
import frozen_adapter as A

seeds = [int(x) for x in sys.argv[1].split(",")]
out = Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "results" / "bank_validation_dev"); out.mkdir(parents=True, exist_ok=True)
E = int(os.environ.get("BV_EPOCHS", 30))
bank = A.Bank(str(HERE / "results" / "feature_bank_K32.pt")); pix = A.PixelSource()
for s in seeds:
    data = A.SeedData(s, Path(tempfile.mkdtemp()))
    for method, mode, src in (("bank", "frozen_bank", bank), ("live", "frozen_pixels", pix)):
        for hs in (s, s + 1000):
            f = out / f"{method}_seed{s}_head{hs}.json"
            if f.exists(): continue
            t0 = time.time(); work = Path(tempfile.mkdtemp(prefix="bv_"))
            model, info = A.train_justin_frozen(data.train_rows, data, src, hs, work, epochs=E, mode=mode, diag_n=1000)
            res = A.evaluate(model, data, src)
            # evaluation always from the same clean (non-augmented) images; live model is scored on pixels, bank model on cached clean features
            res.update({"seed": s, "method": method, "head_seed": hs, "training": info, "wall_seconds": time.time() - t0, "epochs": E})
            f.with_suffix(".tmp").write_text(json.dumps(res, separators=(",", ":"))); f.with_suffix(".tmp").replace(f)
            print(f"seed {s} {method} head{hs}: acc {res['ideal_accuracy']:.3f} AUC {res['pref_auc']:.3f} final loss {info['epochs'][-1]['loss']:.3f} "
                  f"enc_change {info['encoder_max_abs_change_vs_checkpoint']} {res['wall_seconds']/60:.1f} min", flush=True)
