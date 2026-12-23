#!/usr/bin/env python3
"""CPU benchmark of Justin's end-to-end classifier (condition A) and of frozen-encoder + live augmentation (D): real data, original transforms, batch 16, original architecture.
Measures hardware, data-loading vs compute time, thread-setting effect (math unchanged), time/epoch, time/update, peak RAM, CPU utilisation, extrapolated cost."""
import json, os, platform, resource, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
import frozen_adapter as A

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); res = {}
res["hardware"] = {"cpu_count": os.cpu_count(), "torch_threads_default": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(), "torch": torch.__version__,
                   "platform": platform.platform(), "cpu_model": [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0],
                   "mem_total_gb": int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]) / 1e6}
d = A.SeedData(42, Path(tempfile.mkdtemp()))
# --- 1. data loading alone (Justin's UnifiedDataset + DataLoader, batch 16, num_workers=0 as in his train())
from torch.utils.data import DataLoader
ds = A.U.UnifiedDataset(A.justin_frame(d.train_rows), d.ideal, d.bad, d.traj, transform=A.U.get_transform(True), samples_per_epoch=500)
it = iter(DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)); next(it); t = time.perf_counter(); batches = [next(it) for _ in range(12)]; load = (time.perf_counter() - t) / 12
res["data_loading_seconds_per_batch_16_pairs(32_images)"] = load
# --- 2. compute per optimizer update on a fixed real batch, by thread setting
batch = batches[0]; ck = str(A.CKPT)
def step_time(mode, threads, n=4):
    torch.set_num_threads(threads); m = A.U.BradleyTerryModel(pretrained_encoder_path=ck); m.train()
    if mode == "frozen_pixels":
        for q in m.encoder.parameters(): q.requires_grad_(False)
        m.encoder.eval()
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=1e-4, weight_decay=1e-4); ts = []
    for i in range(n + 1):
        t = time.perf_counter(); loss = A.U.compute_loss(m, batch, torch.device("cpu")); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); ts.append(time.perf_counter() - t)
    return float(np.mean(ts[1:]))
res["compute_seconds_per_update_by_threads"] = {mode: {str(th): step_time(mode, th) for th in (1, 2, 4)} for mode in ("end_to_end", "frozen_pixels")}
print(json.dumps(res, indent=1), flush=True)
# --- 3. real runs through the actual pipeline (3 epochs x 500 samples = 96 updates), default threads (4)
torch.set_num_threads(4)
for cond, mode in (("A", "end_to_end"), ("D", "frozen_pixels")):
    t0 = time.perf_counter(); c0 = os.times(); r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    r = A.run_condition(d, A.PixelSource(), cond, Path(tempfile.mkdtemp()), epochs=3, samples_per_epoch=500, mode=mode)
    wall = time.perf_counter() - t0; c1 = os.times(); cpu = (c1.user - c0.user) + (c1.system - c0.system)
    tr = r["training"]; per_update = tr["train_seconds"] / tr["optimizer_updates"]
    res[f"real_run_{cond}_{mode}"] = {"epochs": 3, "updates": tr["optimizer_updates"], "train_seconds": tr["train_seconds"], "seconds_per_epoch": tr["train_seconds"] / 3, "seconds_per_update": per_update,
        "eval_seconds": wall - tr["train_seconds"], "cpu_utilisation_cores": cpu / wall, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "estimate_30_epochs_minutes (960 updates; training only, +eval)": per_update * 960 / 60, "estimate_per_seed_3_conditions_hours": 3 * (per_update * 960 + (wall - tr["train_seconds"])) / 3600,
        "estimate_32_seeds_A_B_C_hours": 32 * 3 * (per_update * 960 + (wall - tr["train_seconds"])) / 3600, "estimate_32_seeds_A_only_hours": 32 * (per_update * 960 + (wall - tr["train_seconds"])) / 3600}
    print(cond, json.dumps(res[f"real_run_{cond}_{mode}"], indent=1), flush=True)
(OUT / "cpu_benchmark.json").write_text(json.dumps(res, indent=1))
