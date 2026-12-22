#!/usr/bin/env python3
"""Run Justin's Classifier2 recipe (his unmodified train()/UnifiedDataset/compute_loss) on the relabeled v1.8 Split-B data.

Modes
  --mode end_to_end : conditions A (all human pairs), B (no human pairs), C (labels shuffled within type): encoder trained end-to-end on real images with
                      his live augmentation; D: same recipe with the encoder FROZEN (BatchNorm eval), real images + live augmentation.  Use a GPU.
  --mode bank       : same recipe with frozen encoder and cached features (K augmented views per image).  CPU only.
Results: one JSON per (seed, condition) in --out, written atomically right after the run; existing files are skipped (safe to restart).
"""
from __future__ import annotations
import argparse, json, os, platform, shutil, subprocess, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import frozen_adapter as A

SEED_SETS = {"dev": [42, 79, 123], "discovery": [202, 303] + list(range(400, 430)), "confirmation": list(range(430, 462))}


def parse_seeds(spec: str, allow_confirmation: bool) -> list[int]:
    out = []
    for part in spec.split(","):
        if part in SEED_SETS: out += SEED_SETS[part]
        elif "-" in part: a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else: out.append(int(part))
    if any(430 <= s <= 461 for s in out) and not allow_confirmation: sys.exit("seeds 430-461 are the reserved confirmation seeds; pass --allow-confirmation to use them")
    return list(dict.fromkeys(out))


def write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, separators=(",", ":"))); tmp.replace(path)


def dir_gb(p: Path) -> float: return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["end_to_end", "bank"], required=True)
    ap.add_argument("--seeds", default="dev"); ap.add_argument("--conditions", default="A,B,C,D")
    ap.add_argument("--out", required=True); ap.add_argument("--bank", default=str(HERE / "results" / "feature_bank_K32.pt"))
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--order", choices=["seed-major", "condition-major"], default="seed-major")
    ap.add_argument("--save-final-models", action="store_true", help="also keep each run's final_model.pth (~45 MB each) in <out>/models")
    ap.add_argument("--allow-confirmation", action="store_true"); ap.add_argument("--max-drive-gb", type=float, default=12.0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds, conds = parse_seeds(a.seeds, a.allow_confirmation), a.conditions.split(",")
    if a.mode == "end_to_end":
        src = A.PixelSource(); mode_of = {"A": "end_to_end", "B": "end_to_end", "C": "end_to_end", "D": "frozen_pixels"}
        if not torch.cuda.is_available(): print("WARNING: no GPU found - end-to-end training will be extremely slow on CPU", flush=True)
    else:
        src = A.Bank(a.bank); mode_of = {c: "frozen_bank" for c in "ABC"}
        conds = [c for c in conds if c in "ABC"]
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    config = {"upstream_commit": A.UPSTREAM_COMMIT, "this_repo_commit": commit, "mode": a.mode, "epochs": a.epochs, "samples_per_epoch": a.samples, "batch_size": 16, "lr": 1e-4,
              "weight_decay": 1e-4, "scheduler": "CosineAnnealingLR(T_max=epochs), stepped per epoch", "grad_clip": 1.0, "dropout": 0.1, "sampling": "60/25/15 (Justin UnifiedDataset)",
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "python": platform.python_version(),
              "encoder_checkpoint_sha256": A.sha256(A.CKPT), "primary_model": "model after the last epoch (as returned by Justin's train())",
              "conditions": {"A": "all allowed human pairwise judgments", "B": "no human pairwise judgments (ideal + bad supervision only; sampler falls back to ~85/15)",
                              "C": "human pairwise judgments with outcomes shuffled within reconstruction type", "D": "as A with frozen encoder"}}
    write_json(out / f"config_{a.mode}.json", config)
    jobs = [(s, c) for s in seeds for c in conds] if a.order == "seed-major" else [(s, c) for c in conds for s in seeds]
    todo = [(s, c) for s, c in jobs if not (out / f"{a.mode}_seed{s}_{c}.json").exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to do; GPU={config['gpu']}", flush=True)
    datas: dict[int, A.SeedData] = {}; t_start = time.time(); done = 0
    for s, c in todo:
        if s not in datas:
            datas = {s: A.SeedData(s, Path(tempfile.mkdtemp()))}          # keep one seed in memory
            d = datas[s]; write_json(out / f"manifest_seed{s}.json", d.manifest()); write_json(out / f"audit_seed{s}.json", d.audit(d.train_rows))
        d = datas[s]; t0 = time.time(); work = Path(tempfile.mkdtemp(prefix="jr_"))
        try:
            res = A.run_condition(d, src, c, work, epochs=a.epochs, samples_per_epoch=a.samples, mode=mode_of[c])
        finally:
            fm = work / "artifacts" / "final_model.pth"
            if a.save_final_models and fm.exists(): (out / "models").mkdir(exist_ok=True); shutil.copy(fm, out / "models" / f"{a.mode}_seed{s}_{c}.pth")
            shutil.rmtree(work, ignore_errors=True)               # Justin's train() writes 2 x 45 MB checkpoints per run: not kept (see README)
        res["wall_seconds"] = time.time() - t0; res["config_file"] = f"config_{a.mode}.json"
        write_json(out / f"{a.mode}_seed{s}_{c}.json", res); done += 1
        el = time.time() - t_start; eta = el / done * (len(todo) - done)
        print(f"[{done}/{len(todo)}] seed {s} cond {c}: ideal acc {res['ideal_accuracy']:.3f}  pref AUC {res['pref_auc']:.3f}  final loss {res['training']['epochs'][-1]['loss']:.3f}  "
              f"{res['wall_seconds']/60:.1f} min  | elapsed {el/3600:.2f} h, ETA {eta/3600:.2f} h | out dir {dir_gb(out):.3f} GB", flush=True)
        if dir_gb(out) > a.max_drive_gb: sys.exit(f"STOP: output folder exceeds {a.max_drive_gb} GB")
    print("ALL DONE", flush=True)

if __name__ == "__main__": main()
