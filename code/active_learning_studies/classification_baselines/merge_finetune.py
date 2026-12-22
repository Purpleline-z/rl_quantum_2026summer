#!/usr/bin/env python3
"""Merge the fine-tuning result folders (seeds split over parallel processes) into results/relabeled_v18_finetune_all and print mean accuracy per model."""
import glob, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent / "results"
dirs = [R / "relabeled_v18_finetune"] + sorted(R.glob("relabeled_v18_finetune_part*")) + [R / "relabeled_v18_finetune_vit"] + sorted(R.glob("relabeled_v18_finetune_vit_part*"))
out = R / "relabeled_v18_finetune_all"; out.mkdir(exist_ok=True)
for name in ("metrics", "predictions"):
    df = pd.concat([pd.read_csv(d / f"{name}.csv") for d in dirs if (d / f"{name}.csv").exists()], ignore_index=True)
    df = df.drop_duplicates(subset=["seed", "extractor"] + (["image"] if name == "predictions" else [])); df.to_csv(out / f"{name}.csv", index=False)
m = pd.read_csv(out / "metrics.csv"); g = m.groupby("extractor").accuracy.agg(["count", "mean", "std"]); g["se"] = g["std"] / g["count"] ** .5; print(g.round(3).to_string())
