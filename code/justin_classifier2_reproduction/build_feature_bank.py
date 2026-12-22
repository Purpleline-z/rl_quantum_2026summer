#!/usr/bin/env python3
"""Feature bank for the FROZEN-encoder reproduction of Justin's Classifier2.

The SimCLR encoder is frozen (BatchNorm in eval mode), so for a given image and a given augmentation draw the 512-d feature is a deterministic
function of the pixels.  Justin's training transform is random (RandomAffine + ColorJitter); to keep his augmentation while caching, every image is
encoded once with the eval transform ("clean") and K times with his *unmodified* training transform ("views").  Training later draws one random
view per image use.  This is an approximation of fresh augmentation per draw (finite bank of K views per image) and is documented as such.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path
import torch
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "upstream"))
import train_unified as U  # Justin's file, unmodified

DATA = ROOT / "data" / "original data"
CKPT = ROOT / "code" / "classifier2" / "simclr_encoder_checkpoint" / "simclr_resnet18_encoder.pth"
K = int(os.environ.get("JR_BANK_VIEWS", 32))
OUT = Path(os.environ.get("JR_BANK_OUT", HERE / "results" / f"feature_bank_K{K}.pt"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def all_paths() -> list[Path]:
    paths = set()
    for d in ("STO_ideal_1x1", "STO_ideal_c6x2", "STO_ideal_RT13", "STO_ideal_HTR", "STO_ideal_Twinned2x1"):
        for ext in ("*.png", "*.bmp", "*.jpg", "*.jpeg"): paths |= {p.resolve() for p in (DATA / d).glob(ext)}
    for d in ("2022-02-04", "2022-02-06", "2022-04-11"): paths |= {p.resolve() for p in (DATA / "Trajectories" / d).glob("*.bmp")}
    for csv in ("Quantum Label Data - Pairwise_Comparisonv1.8-relabeled.csv", "Quantum Label Data - Pairwise_Comparisonv1.8.csv"):
        df = pd.read_csv(DATA / csv)
        for col in ("Image1_Path", "Image2_Path"): paths |= {(DATA / p).resolve() for p in df[col].dropna().astype(str)}
    for csv in ("Quantum Label Data - Absolute_Scoringv1.8 (1).csv", "Quantum Label Data - Absolute_Scoring (1).csv"):
        df = pd.read_csv(DATA / csv); df = df[df["Reconstruction"].astype(str).str.contains("Bad", na=False)]
        paths |= {(DATA / p).resolve() for p in df["File_Path"].dropna().astype(str)}
    return sorted(p for p in paths if p.is_file())


def main():
    torch.set_num_threads(int(os.environ.get("JR_THREADS", 4)))
    model = U.BradleyTerryModel(pretrained_encoder_path=str(CKPT))
    state = torch.load(CKPT, map_location="cpu")
    assert set(state) == set(model.encoder.state_dict()) and all(torch.equal(state[k], v) for k, v in model.encoder.state_dict().items()), "SimCLR checkpoint not fully loaded"
    enc = model.encoder.eval()
    paths = all_paths(); print(f"{len(paths)} images, K={K}", flush=True)
    clean_tf, train_tf = U.get_transform(False), U.get_transform(True)
    torch.manual_seed(20260101)
    clean = torch.zeros(len(paths), 512); views = torch.zeros(len(paths), K, 512); t0 = time.time()
    with torch.no_grad():
        for i, p in enumerate(paths):
            with Image.open(p) as im: img = im.convert("L")
            batch = torch.stack([clean_tf(img)] + [train_tf(img) for _ in range(K)])
            f = enc(batch).flatten(1); clean[i] = f[0]; views[i] = f[1:]
            if i % 100 == 0: print(f"{i}/{len(paths)} {time.time()-t0:.0f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"paths": [str(p) for p in paths], "clean": clean, "views": views, "K": K,
                "meta": {"checkpoint_sha256": sha256(CKPT), "upstream_commit": "bc19e167586da25ac314b5aa7c116e8d48141723", "augmentation_seed": 20260101,
                         "train_transform": str(train_tf), "eval_transform": str(clean_tf), "encoder_mode": "eval (frozen, BN running stats fixed)"}}, OUT)
    print("saved", OUT, f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__": main()
