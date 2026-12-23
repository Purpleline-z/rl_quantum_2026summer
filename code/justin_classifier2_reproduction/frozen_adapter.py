#!/usr/bin/env python3
"""Adapter: run Justin's UNMODIFIED Classifier2 training code (upstream/train_unified.py: train(), UnifiedDataset, compute_loss, BradleyTerryModel)
with a FROZEN SimCLR encoder on this project's Split-B data.

What is Justin's code (unchanged): train() loop (AdamW lr 1e-4 wd 1e-4, CosineAnnealingLR per epoch, clip_grad_norm_ 1.0, batch 16, 30 epochs x 500 samples),
UnifiedDataset sampling (60% pairwise / 25% ideal anchoring (70% vs trajectory, 30% vs other-type ideal) / 15% bad-vs-trajectory), compute_loss (four
outcome losses), BradleyTerryModel head (Linear 512-256, ReLU, Dropout 0.1, Linear 256-5), evaluate.compute_win_rate (win-rate classification).

What the adapter changes (all documented in README.md):
  * load_data()            -> returns OUR Split-B training rows / reference ideals / bad images / trajectory images (Confidence column absent => weight 1).
  * UnifiedDataset._load_image -> returns a cached 512-d encoder feature of a random one of K augmented views (Justin's own training transform) instead of pixels.
  * BradleyTerryModel.forward  -> reward_head(feature); the frozen encoder is bypassed (its output was cached), parameters frozen, loaded & verified from the checkpoint.
  * evaluate_pairwise_holdout  -> disabled (we evaluate on our own held-out sets); torch.save of the 45 MB encoder -> head only.
"""
from __future__ import annotations
import contextlib, hashlib, io, json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "code" / "active_learning_studies" / "pair_disjoint_not_image_disjoint"
for p in (HERE / "upstream", STUDY, ROOT / "code" / "active_learning_program"): sys.path.insert(0, str(p))
for k, v in {"RHEED_DATASET_VERSION": "v1.8-relabeled", "RHEED_IDEAL_TEST_FRACTION": "0.4", "RHEED_IDEAL_UTILITY_FRACTION": "0", "PAIR_STUDY_SPLIT": "classifier2"}.items():
    assert os.environ.setdefault(k, v) == v, f"{k} must be {v}"
import warnings; warnings.filterwarnings("ignore")
import train_unified as U          # Justin's file, unmodified
import evaluate as E               # Justin's file, unmodified
import run_frozen_encoder_task3 as harness
import pair_preference_endpoint as endpoint
from sklearn.metrics import roc_auc_score

UPSTREAM_COMMIT = "bc19e167586da25ac314b5aa7c116e8d48141723"
CKPT = ROOT / "code" / "classifier2" / "simclr_encoder_checkpoint" / "simclr_resnet18_encoder.pth"
DATA = ROOT / "data"
TYPES = U.RECONSTRUCTION_TYPES
ACTIVE = [t for t in TYPES if "Twinned" not in t]
SHA_CACHE: dict[str, str] = {}


def sha256(path) -> str:
    p = str(Path(path).resolve())
    if p not in SHA_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
        SHA_CACHE[p] = h.hexdigest()
    return SHA_CACHE[p]


# ---------------------------------------------------------------------------------------------- feature bank
class Bank:
    def __init__(self, path):
        d = torch.load(path, map_location="cpu"); self.meta = d["meta"]; self.K = d["K"]
        self.index = {p: i for i, p in enumerate(d["paths"])}; self.clean, self.views = d["clean"], d["views"]
        assert self.meta["checkpoint_sha256"] == sha256(CKPT), "feature bank was built with a different encoder checkpoint"
        assert self.meta["upstream_commit"] == UPSTREAM_COMMIT
        self.rng = random.Random(0)
    def i(self, path) -> int:
        k = str(path); j = self.index.get(k)          # fast path: paths are already resolved strings; fall back to resolving (no change in result)
        return j if j is not None else self.index[str(Path(path).resolve())]
    def view(self, path): return self.views[self.i(path), self.rng.randrange(self.K)]
    def clean_of(self, paths): return self.clean[[self.i(p) for p in paths]]
    kind = "bank"
    def scores(self, model, paths):
        with torch.no_grad(): return model(self.clean_of(paths)).numpy()


class PixelSource:
    """End-to-end / live-augmentation mode: scores real images (Justin's eval transform) with the model on its own device."""
    kind = "pixels"
    def scores(self, model, paths, batch=64):
        from PIL import Image
        tf = U.get_transform(training=False); dev = next(model.parameters()).device; out = []
        with torch.no_grad():
            for i in range(0, len(paths), batch):
                xs = []
                for p in paths[i:i + batch]:
                    with Image.open(p) as im: xs.append(tf(im.convert("L")))
                out.append(model(torch.stack(xs).to(dev)).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, len(TYPES)))


# ---------------------------------------------------------------------------------------------- per-seed data
class SeedData:
    """Split-B data of one seed, built from the SAME Experiment/split code as every earlier study (same seed-specific manifests)."""
    def __init__(self, seed: int, scratch: Path, exp=None, split=None):
        """``exp``/``split`` (initial_groups, pool_groups, test_groups) let the active-learning wrapper reuse the Context's own experiment and split."""
        self.seed = seed
        if exp is None:
            exp = harness.make_experiment(seed, str(DATA), scratch)
            initial, candidates = exp.load_and_split()
            self.initial, self.pool, validation, self.test = endpoint.split_classifier2_style(exp, initial, candidates)
            assert validation == []
        else: self.initial, self.pool, self.test = split
        self.exp = exp
        assert sum(len(v) for v in exp.references.values()) == 88 and sum(len(v) for v in exp.test_images.values()) == 56, "unexpected ideal split"
        train_rows = exp.rows_for(self.initial + self.pool)           # all allowed training judgments (initial + pool groups)
        self.test_rows = exp.rows_for(self.test)
        self.held_out_paths = {str(Path(p).resolve()) for ps in exp.test_images.values() for p in ps} | set(self.test_rows.resolved_img1) | set(self.test_rows.resolved_img2)
        self.held_out_sha = {sha256(p) for p in self.held_out_paths}
        # The existing Split B removes training groups that share a PATH with a test group.  A byte-identical copy under another path is not caught
        # (SHA-256 audit); such judgments are dropped from Justin-recipe training only.  The split itself (groups, manifests) is unchanged.
        leaky = train_rows.resolved_img1.map(sha256).isin(self.held_out_sha) | train_rows.resolved_img2.map(sha256).isin(self.held_out_sha)
        self.rows_removed_sha_overlap = int(leaky.sum()); self.groups_with_sha_overlap = sorted(set(train_rows[leaky].pair_id))
        self.train_rows = train_rows[~leaky].reset_index(drop=True)
        self.ideal = {t: [str(Path(p).resolve()) for p in exp.references.get(t, [])] for t in TYPES}
        traj_all = [str(p.resolve()) for d in ("2022-02-04", "2022-02-06", "2022-04-11") for p in sorted((exp.data_root / "Trajectories" / d).glob("*.bmp"))]  # Justin's definition
        bad_all = [str(Path(p).resolve()) for p in exp.bad_paths]
        keep = lambda p: str(Path(p).resolve()) not in self.held_out_paths and sha256(p) not in self.held_out_sha
        self.traj, self.bad = [p for p in traj_all if keep(p)], [p for p in bad_all if keep(p)]
        self.filtered = {"trajectory_total": len(traj_all), "trajectory_removed_overlap_with_held_out": len(traj_all) - len(self.traj),
                         "bad_total": len(bad_all), "bad_removed_overlap_with_held_out": len(bad_all) - len(self.bad)}

    def manifest(self) -> dict:
        rel = lambda p: str(Path(p).resolve()).split("original data/")[-1]
        return {"seed": self.seed, "initial_groups": self.initial, "pool_groups": self.pool, "test_groups": self.test,
                "train_judgments": [[r.pair_id, r.canonical_type, r.Winner, rel(r.resolved_img1), rel(r.resolved_img2)] for r in self.train_rows.itertuples()],
                "test_judgments": [[r.pair_id, r.canonical_type, r.Winner] for r in self.test_rows.itertuples()],
                "reference_ideals": {t: [[rel(p), sha256(p)] for p in v] for t, v in self.ideal.items()},
                "test_ideals": {t: [[rel(p), sha256(p)] for p in v] for t, v in self.exp.test_images.items()},
                "bad_images": [[rel(p), sha256(p)] for p in self.bad], "trajectory_images": len(self.traj), "source_filters": self.filtered,
                "trajectory_sha256_list_digest": hashlib.sha256("".join(sorted(sha256(p) for p in self.traj)).encode()).hexdigest()}

    def audit(self, rows: pd.DataFrame) -> dict:
        """Overlap of every training data source with held-out test images, by path and by SHA-256 (must all be 0)."""
        def stats(paths):
            paths = {str(Path(p).resolve()) for p in paths}
            return {"images": len(paths), "path_overlap": len(paths & self.held_out_paths), "sha256_overlap": len({sha256(p) for p in paths} & self.held_out_sha)}
        out = {"human_pairwise": stats(list(rows.resolved_img1) + list(rows.resolved_img2)),
               "ideal_references": stats([p for v in self.ideal.values() for p in v]),
               "trajectory": stats(self.traj), "bad": stats(self.bad), "held_out_images": len(self.held_out_paths), "held_out_sha256": len(self.held_out_sha),
               "source_filters": self.filtered, "training_judgments_removed_for_sha256_overlap": self.rows_removed_sha_overlap, "groups_with_sha256_overlap": self.groups_with_sha_overlap, "training_judgments_used": int(len(rows))}
        for k in ("human_pairwise", "ideal_references", "trajectory", "bad"):
            assert out[k]["path_overlap"] == 0 and out[k]["sha256_overlap"] == 0, (k, out[k])
        return out


def justin_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows in the column layout of Justin's pairwise CSV (no Confidence column => every weight is 1.0)."""
    return pd.DataFrame({"Image1_Path": rows.resolved_img1.to_numpy(), "Image2_Path": rows.resolved_img2.to_numpy(),
                         "Reconstruction_Type": rows.canonical_type.to_numpy(), "Winner": rows.Winner.astype(str).to_numpy()})


def shuffle_within_type(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = rows.copy(); rng = np.random.RandomState(seed * 131 + 7)
    for t, idx in rows.groupby("canonical_type").indices.items():
        rows.iloc[idx, rows.columns.get_loc("Winner")] = rng.permutation(rows.Winner.to_numpy()[idx])
    return rows


# ---------------------------------------------------------------------------------------------- training with Justin's train()
def per_sample_loss(r1, r2, type_idx, winner):
    a, b = r1[torch.arange(len(winner)), type_idx], r2[torch.arange(len(winner)), type_idx]
    l = torch.zeros(len(winner))
    m = winner == 0; l[m] = -torch.nn.functional.logsigmoid(a[m] - b[m])
    m = winner == 1; l[m] = -torch.nn.functional.logsigmoid(b[m] - a[m])
    m = winner == 2; l[m] = (a[m] - b[m]).abs()
    m = winner == 3; l[m] = torch.relu(a[m]) + torch.relu(b[m])
    return l


def train_justin_frozen(rows: pd.DataFrame, data: SeedData, bank, seed: int, workdir: Path, epochs=30, samples_per_epoch=500, batch_size=16, lr=1e-4,
                        use_views=True, mode="frozen_bank", diag_n=0, diag_seed=987654) -> tuple[torch.nn.Module, dict]:
    """Justin's train() on (rows, our ideal references, bad, trajectory) with cached frozen features.  ``rows`` empty => condition B."""
    train_df = justin_frame(rows) if len(rows) else pd.DataFrame(columns=["Image1_Path", "Image2_Path", "Reconstruction_Type", "Winner"])
    workdir.mkdir(parents=True, exist_ok=True)
    rec: list = []; log = {"steps": []}; state = {"fwd": []}

    assert mode in ("frozen_bank", "frozen_pixels", "end_to_end")
    freeze = mode != "end_to_end"; use_bank = mode == "frozen_bank"

    class Model(U.BradleyTerryModel):
        def __init__(self, pretrained_encoder_path=None, hidden_dim=256):
            super().__init__(pretrained_encoder_path=pretrained_encoder_path, hidden_dim=hidden_dim)
            assert pretrained_encoder_path and os.path.exists(pretrained_encoder_path), "SimCLR checkpoint missing -> would be random init"
            ck = torch.load(pretrained_encoder_path, map_location="cpu"); enc = self.encoder.state_dict()
            assert set(ck) == set(enc) and all(torch.equal(ck[k], enc[k]) for k in enc), "encoder not fully loaded from SimCLR checkpoint"
            self.encoder_verified = True
            if freeze:
                for q in self.encoder.parameters(): q.requires_grad_(False)
            self.register_forward_hook(lambda m, i, o: state["fwd"].append(o.detach().cpu()))
        def train(self, mode=True):
            super().train(mode)
            if freeze: self.encoder.eval()          # frozen encoder: BatchNorm running statistics must not move
            return self
        def forward(self, x):
            if use_bank: assert x.shape[-1] == 512; return self.reward_head(x)
            return super().forward(x)
        def state_dict(self, *a, **k):
            if use_bank and not a and not k: return self.reward_head.state_dict()     # bank mode: head only (the encoder is not used)
            return super().state_dict(*a, **k)
    FrozenModel = Model

    orig_compute = U.compute_loss
    SRC = ("pairwise", "ideal", "bad"); diag = {"set": None, "epochs": [], "grad_norm": []}; counter = {"n": 0}
    nb_epoch = math.ceil(samples_per_epoch / batch_size)

    def diag_eval(model):
        """Per-source mean loss of the CURRENT model (eval mode, dropout off) on the fixed training-only diagnostic samples."""
        ds_ = diag["set"]; was = model.training; model.eval()
        with torch.no_grad(): r1, r2 = model(ds_["image1"]), model(ds_["image2"])
        model.train(was)
        l = per_sample_loss(r1, r2, ds_["reconstruction_type"], ds_["winner"]) * ds_["weight"]
        return {s: (float(l[ds_["src"] == i].mean()) if (ds_["src"] == i).any() else None) for i, s in enumerate(SRC)}

    def compute(model, batch, device):
        if diag["set"] is not None and counter["n"] % nb_epoch == 0: diag["epochs"].append({"epoch": counter["n"] // nb_epoch, **diag_eval(model)})
        counter["n"] += 1
        state["fwd"].clear(); loss = orig_compute(model, batch, device)
        r1, r2 = state["fwd"][0], state["fwd"][1]; w = batch["winner"]; typ = batch["reconstruction_type"]
        l = per_sample_loss(r1, r2, typ, w) * batch["weight"].float()
        assert abs(float(l.sum()) / len(w) - float(loss)) < 1e-3, "diagnostic loss decomposition disagrees with Justin's compute_loss"
        st = np.array(batch["type"]); rec_ = {"loss": float(loss)}
        for sname in SRC:
            m_ = torch.from_numpy(st == sname); rec_[f"n_{sname}"] = int(m_.sum()); rec_[f"sum_{sname}"] = float(l[m_].sum())
        log["steps"].append(rec_)
        return loss

    def load_image(self, path):
        p = Path(path)
        return bank.view(p) if use_views else bank.clean[bank.i(p)]

    saved = {k: getattr(U, k) for k in ("load_data", "evaluate_pairwise_holdout", "CLASSIFIER2_ROOT", "PRETRAINED_ENCODER", "BradleyTerryModel", "compute_loss")}
    saved_load = U.UnifiedDataset._load_image
    U.load_data = lambda *a, **k: (train_df, train_df.iloc[0:0], data.ideal, data.bad, data.traj)
    U.evaluate_pairwise_holdout = lambda *a, **k: None
    U.CLASSIFIER2_ROOT = workdir; U.PRETRAINED_ENCODER = CKPT; U.BradleyTerryModel = FrozenModel; U.compute_loss = compute
    if use_bank: U.UnifiedDataset._load_image = load_image
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if use_bank: bank.rng = random.Random(seed + 17)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    buf = io.StringIO(); t0 = time.time(); orig_clip = torch.nn.utils.clip_grad_norm_
    def clip(params, max_norm, *a, **k):
        n = orig_clip(params, max_norm, *a, **k); diag["grad_norm"].append(float(n)); return n          # records the pre-clipping norm; returns it unchanged
    try:
        with contextlib.redirect_stdout(buf):
            if diag_n:
                # fixed training-only diagnostic samples: Justin's own sampler, fixed RNG, drawn once per run BEFORE training; global RNG states restored/reseeded below
                ds0 = U.UnifiedDataset(train_df, data.ideal, data.bad, data.traj, transform=None, samples_per_epoch=diag_n)
                st_py = random.getstate(); random.seed(diag_seed); torch.manual_seed(diag_seed)
                if use_bank: bank.rng = random.Random(diag_seed + 1)
                smp = [ds0[0] for _ in range(diag_n)]; random.setstate(st_py)
                diag["set"] = {"image1": torch.stack([x["image1"] for x in smp]), "image2": torch.stack([x["image2"] for x in smp]),
                               "reconstruction_type": torch.tensor([x["reconstruction_type"] for x in smp]), "winner": torch.tensor([x["winner"] for x in smp]),
                               "weight": torch.tensor([x["weight"] for x in smp]).float(), "src": torch.tensor([SRC.index(x["type"]) for x in smp])}
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                if use_bank: bank.rng = random.Random(seed + 17)
            torch.nn.utils.clip_grad_norm_ = clip
            model = U.train(epochs=epochs, batch_size=batch_size, lr=lr, samples_per_epoch=samples_per_epoch)
    finally:
        torch.nn.utils.clip_grad_norm_ = orig_clip
        for k, v in saved.items(): setattr(U, k, v)
        U.UnifiedDataset._load_image = saved_load
    if diag["set"] is not None: diag["epochs"].append({"epoch": epochs, **diag_eval(model)})
    text = buf.getvalue()
    enc_change = None
    if mode != "frozen_bank":
        ck = torch.load(CKPT, map_location="cpu"); cur = model.encoder.state_dict()
        enc_change = max(float((cur[k].float().cpu() - ck[k].float()).abs().max()) for k in ck)
        assert (enc_change == 0.0) == freeze, f"encoder change {enc_change} inconsistent with mode {mode}"
    epochs_log = [{"epoch": int(m[1]), "loss": float(m[2]), "best": float(m[3]), "lr_after_step": float(m[4])} for m in re.finditer(r"Epoch\s+(\d+)/\d+ \| Loss: ([\d.]+) \| Best: ([\d.]+) \| LR: ([\d.]+)", text)]
    nb = math.ceil(samples_per_epoch / batch_size); steps = log["steps"]
    for e in epochs_log:
        chunk = steps[(e["epoch"] - 1) * nb: e["epoch"] * nb]
        for s in ("pairwise", "ideal", "bad"):
            n = sum(c[f"n_{s}"] for c in chunk); e[f"n_{s}"] = n; e[f"loss_{s}"] = sum(c[f"sum_{s}"] for c in chunk) / n if n else None
    tot = {s: sum(c[f"n_{s}"] for c in steps) for s in ("pairwise", "ideal", "bad")}
    info = {"mode": mode, "encoder_max_abs_change_vs_checkpoint": enc_change, "device": str(next(model.parameters()).device), "epochs": epochs_log, "optimizer_updates": len(steps), "samples_by_source": tot, "source_proportions": {s: tot[s] / max(1, sum(tot.values())) for s in tot},
            "train_seconds": time.time() - t0, "justin_stdout_head": text.splitlines()[:14],
            "valid_pairwise_entries": len(rows)}
    if diag["set"] is not None:
        info["diagnostic"] = {"n": diag_n, "per_epoch": diag["epochs"], "grad_norm": diag["grad_norm"], "source_counts": {s: int((diag["set"]["src"] == i).sum()) for i, s in enumerate(SRC)}}
    return model.eval(), info


# ---------------------------------------------------------------------------------------------- evaluation (Justin's win-rate rule; our held-out sets)
def scores(model, src, paths) -> np.ndarray:
    return src.scores(model, list(paths))


def evaluate(model, data: SeedData, bank: Bank) -> dict:
    model.eval(); refs = {t: scores(model, bank, v) for t, v in data.exp.references.items()}
    classes = [t for t in ACTIVE if t in refs]; conf = np.zeros((len(classes), len(classes)), int); per = {}; preds = []
    for gt, paths in data.exp.test_images.items():
        ok = 0
        for p, sc in zip(paths, scores(model, bank, paths)):
            wr = {}
            for t in classes:
                opp = [s for o in classes if o != t for s in refs[o]]            # Justin: other-type references are the opponents
                wr[t] = E.compute_win_rate(sc, opp, U.TYPE_TO_IDX[t])           # his sigmoid-then-mean
            pred = max(wr, key=wr.get); conf[classes.index(gt), classes.index(pred)] += 1; ok += pred == gt
            preds.append({"path": str(p), "truth": gt, "pred": pred})
        per[gt] = {"correct": ok, "total": len(paths), "accuracy": ok / len(paths)}
    total = int(conf.sum()); correct = int(np.trace(conf))
    out = {"ideal_accuracy": correct / total, "correct": correct, "total": total, "per_class": per, "classes": classes, "confusion": conf.tolist(), "predictions": preds}
    r = data.test_rows; ra, rb = scores(model, bank, r.resolved_img1), scores(model, bank, r.resolved_img2); ix = r.type_idx.to_numpy()
    d = (ra - rb)[np.arange(len(r)), ix]; dec = r.Winner.isin(["1", "2"]).to_numpy(); y = (r.Winner == "1").to_numpy()
    dd, yy = d[dec], y[dec]
    out.update({"pref_auc": float(roc_auc_score(yy, dd)) if len(set(yy)) == 2 else float("nan"), "pref_accuracy": float(((dd > 0) == yy).mean()),
                "pref_log_loss": float(np.logaddexp(0, -np.where(yy, 1, -1) * dd).mean()), "pref_decisive_rows": int(dec.sum()), "pref_all_rows": int(len(r))})
    # Justin's own holdout rule (evaluate_pairwise_holdout): ties |r1-r2|<0.5, not_apply both < 0
    r1, r2 = ra[np.arange(len(r)), ix], rb[np.arange(len(r)), ix]; w = r.Winner.astype(str).to_numpy()
    okj = np.where(w == "1", r1 > r2, np.where(w == "2", r2 > r1, np.where(w == "tie", np.abs(r1 - r2) < .5, (r1 < 0) & (r2 < 0))))
    out["justin_holdout_accuracy"] = float(okj.mean()); out["justin_holdout_by_winner"] = {k: float(okj[w == k].mean()) for k in ("1", "2", "tie", "not_apply") if (w == k).any()}
    return out


def run_condition(data: SeedData, bank, cond: str, workdir: Path, **kw) -> dict:
    rows = {"A": data.train_rows, "B": data.train_rows.iloc[0:0], "C": None, "D": data.train_rows}[cond]
    if cond == "C": rows = shuffle_within_type(data.train_rows, data.seed)
    model, info = train_justin_frozen(rows, data, bank, data.seed, workdir, **kw)
    res = evaluate(model, data, bank); res["justin_final_model"] = True
    return {"seed": data.seed, "condition": cond, "upstream_commit": UPSTREAM_COMMIT, "training": info, **res}
