#!/usr/bin/env python3
"""End-to-end check in the style of Justin's Classifier2 training (ymeng3/Quantum, Classifier2/train_unified.py).

The main study freezes the encoder and trains only the reward head on cached features. Justin trains the whole network (SimCLR ResNet-18 + reward head),
with image augmentation, a mixed sampler (60% labelled pairs, 25% reference-image anchors, 15% bad-image anchors), AdamW lr 1e-4, weight decay 1e-4,
cosine schedule over 30 epochs of 500 samples, batch 16, gradient clipping 1.0.  This script trains that way on label sets taken from the main study
(same seed, same splits, same data) and evaluates with the same endpoints (ideal-image accuracy by win-rate against the 88 reference images; preference AUC on the test groups).

Label sets (per seed): anchors_only (no pair labels), initial_only, full_pool, random_60 / random_r1_60 / fisher_dopt_60 / uncertainty_60 ... = initial + the 60 judgments
that the main study's sequential run selected for that strategy (the selection itself was made with the frozen-head model; only the final training is end-to-end).

Deviations from Justin's script (all stated, none hidden): confidence weights are 1 (Confidence ignored); trajectory images used as opponents exclude every image of the
validation/test groups; Twinned has no reference images (excluded) but keeps its output unit as in the original 5-output head; one fixed epoch count, no validation set.

Usage (from this directory):  PAIR_STUDY_SEEDS=202 JS_CONDITIONS=anchors_only,initial_only python3 justin_style_check.py
Env: JS_EPOCHS (30), JS_SAMPLES (500), JS_THREADS (4), JS_CONDITIONS (all), JS_OUT (relabeled_v18_justin).
"""
import os
for k, v in {"RHEED_DATASET_VERSION": "v1.8-relabeled", "RHEED_IDEAL_TEST_FRACTION": "0.4", "RHEED_IDEAL_UTILITY_FRACTION": "0", "JU_SPLIT": "B",
             "PAIR_STUDY_RESULTS": "relabeled_v18", "JU_THREADS": "1"}.items():
    os.environ.setdefault(k, v)
import json, random, tempfile, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score
import frozen_encoder_reward_head as frozen
import judgment_unit_study as jus
from pairwise_active_learning_pipeline import TYPE_ORDER, TYPE_TO_INDEX

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / os.environ.get("JS_OUT", "relabeled_v18_justin")
EPOCHS, SAMPLES, BATCH = int(os.environ.get("JS_EPOCHS", 30)), int(os.environ.get("JS_SAMPLES", 500)), 16
WINNER = {"1": 0, "2": 1, "tie": 2, "not_apply": 3}
NORM = T.Normalize(mean=[0.5] * 3, std=[0.25] * 3)
TRAIN_TF = T.Compose([T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)), T.ColorJitter(brightness=0.2, contrast=0.2),
                      T.ToTensor(), T.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x), NORM])


class Sampler:
    """Justin's UnifiedDataset logic over an in-memory image cache."""
    def __init__(self, exp, rows, trajectories, rng):
        self.exp, self.rng, self.traj = exp, rng, trajectories
        self.pairs = [] if rows is None or len(rows) == 0 else [(str(r.resolved_img1), str(r.resolved_img2), int(r.type_idx), str(r.Winner)) for r in rows.itertuples() if str(r.Winner) in WINNER]
        self.ideal = {t: [str(p) for p in ps] for t, ps in exp.references.items() if ps}
        self.bad = [str(p) for p in exp.bad_paths]; self.images: dict[str, Image.Image] = {}

    def load(self, path):
        if path not in self.images: self.images[path] = Image.open(path).convert("L").resize((224, 224))
        return TRAIN_TF(self.images[path])

    def sample(self):
        r = self.rng.random()
        if r < 0.60 and self.pairs: return self.pair()
        if r < 0.85 and self.ideal: return self.ideal_anchor()
        if self.bad: return self.bad_anchor()
        return self.pair() if self.pairs else self.ideal_anchor()

    def pair(self):
        a, b, typ, w = self.rng.choice(self.pairs)
        if self.rng.random() < 0.5: a, b = b, a; w = {"1": "2", "2": "1"}.get(w, w)
        return self.load(a), self.load(b), typ, WINNER[w]

    def ideal_anchor(self):
        t = self.rng.choice(list(self.ideal)); ideal = self.rng.choice(self.ideal[t])
        others = [x for x in self.ideal if x != t]
        other = self.rng.choice(self.traj) if (self.rng.random() < 0.7 or not others) else self.rng.choice(self.ideal[self.rng.choice(others)])
        first = self.rng.random() < 0.5
        return (self.load(ideal), self.load(other), TYPE_TO_INDEX[t], 0) if first else (self.load(other), self.load(ideal), TYPE_TO_INDEX[t], 1)

    def bad_anchor(self):
        bad, traj = self.rng.choice(self.bad), self.rng.choice(self.traj); typ = self.rng.randrange(len(TYPE_ORDER))
        return (self.load(bad), self.load(traj), typ, 1) if self.rng.random() < 0.5 else (self.load(traj), self.load(bad), typ, 0)


def justin_loss(model, a, b, typ, winner):
    ix = torch.arange(len(typ)); r1, r2 = model(a)[ix, typ], model(b)[ix, typ]; n = len(typ); loss = torch.tensor(0.0)
    for code, term in ((0, lambda: -F.logsigmoid(r1 - r2)), (1, lambda: -F.logsigmoid(r2 - r1)), (2, lambda: (r1 - r2).abs()), (3, lambda: F.relu(r1) + F.relu(r2))):
        m = winner == code
        if m.any(): loss = loss + term()[m].mean() * m.sum() / n
    return loss


def train(exp, rows, trajectories, seed):
    rng = random.Random(seed * 7919 + 13); torch.manual_seed(seed)
    model = exp.make_model(); sampler = Sampler(exp, rows, trajectories, rng)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS)
    model.train(); started = time.monotonic(); losses = []
    for epoch in range(EPOCHS):
        for start in range(0, SAMPLES, BATCH):
            items = [sampler.sample() for _ in range(min(BATCH, SAMPLES - start))]
            a, b = torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items]); typ, w = torch.tensor([x[2] for x in items]), torch.tensor([x[3] for x in items])
            loss = justin_loss(model, a, b, typ, w); optim.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optim.step(); losses.append(float(loss))
        sched.step()
        if epoch % 5 == 4: print(f"    epoch {epoch + 1}/{EPOCHS} loss {np.mean(losses[-(SAMPLES // BATCH):]):.3f} ({time.monotonic() - started:.0f}s)", flush=True)
    return model.eval(), {"final_loss": float(np.mean(losses[-(SAMPLES // BATCH):])), "train_seconds": time.monotonic() - started}


@torch.no_grad()
def preference_auc(exp, model, groups):
    rows = exp.rows_for(groups); rows = rows[rows.Winner.isin(["1", "2"])]
    paths = sorted({str(p) for p in list(rows.resolved_img1) + list(rows.resolved_img2)}); scores = dict(zip(paths, exp._score_paths(model, [Path(p) for p in paths])))
    d = np.array([scores[str(r.resolved_img1)][int(r.type_idx)] - scores[str(r.resolved_img2)][int(r.type_idx)] for r in rows.itertuples()]); y = (rows.Winner == "1").to_numpy()
    return {"test_decisive_auc": float(roc_auc_score(y, d)) if len(set(y)) == 2 else float("nan"), "test_decisive_accuracy": float(((d > 0) == y).mean()), "test_decisive_rows": int(len(rows))}


def label_sets(ctx, seed):
    sets = {"anchors_only": [], "initial_only": list(ctx.initial), "full_pool": list(ctx.initial) + list(ctx.pool)}
    for name in ("random", "random_r1", "fisher_dopt", "uncertainty", "core_set", "cluster_margin_pairwise"):
        cell = HERE / "results" / "relabeled_v18_main" / "B_groups" / "sequential" / f"seed{seed}_{name}.json"
        if cell.exists(): sets[f"{name}_60"] = list(ctx.initial) + [ctx.pool[i] for i in json.loads(cell.read_text())["checkpoints"]["60"]["selected"]]
    return sets


def main():
    OUT.mkdir(parents=True, exist_ok=True); torch.set_num_threads(int(os.environ.get("JS_THREADS", 4)))
    wanted = os.environ.get("JS_CONDITIONS"); cache = frozen.load_feature_cache(jus.single_study.CACHE, jus.single_study.DATA)
    for seed in jus.single_study.seeds():
        with tempfile.TemporaryDirectory() as scratch:
            ctx = jus.Context(seed, Path(scratch), cache, "B", "groups", 3e-3, 3000)
            held = {str(x) for g in list(ctx.validation) + list(ctx.test) for r in ctx.exp.groups[g].itertuples() for x in (r.resolved_img1, r.resolved_img2)}
            traj_root = jus.single_study.DATA / "original data" / "Trajectories"
            traj = sorted(str(p) for p in traj_root.rglob("*.bmp") if str(p.resolve()) not in held and str(p) not in held)
            assert traj, f"no trajectory images under {traj_root}"
            for name, judgments in label_sets(ctx, seed).items():
                if wanted and name not in wanted.split(","): continue
                target = OUT / f"seed{seed}_{name}.json"
                if target.exists(): continue
                print(f"seed {seed} {name}: {len(judgments)} judgments", flush=True)
                model, info = train(ctx.exp, jus.rows_of(ctx.exp, judgments), traj, seed)
                res = ctx.exp.evaluate(model); out = {"seed": seed, "condition": name, "n_judgments": len(judgments), "epochs": EPOCHS, "samples_per_epoch": SAMPLES, **info,
                                                      "ideal_accuracy": res["test_accuracy"], "ideal_correct": res["test_correct"], "ideal_total": res["test_total"], **preference_auc(ctx.exp, model, ctx.test)}
                target.write_text(json.dumps(out)); print(f"  -> ideal accuracy {out['ideal_accuracy']:.3f}  preference AUC {out['test_decisive_auc']:.3f}  ({info['train_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
