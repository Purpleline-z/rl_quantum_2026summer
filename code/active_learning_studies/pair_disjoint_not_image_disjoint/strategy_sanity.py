#!/usr/bin/env python3
"""Strategy sanity check (plan stage 5): asking each strategy for as many judgments as the pool holds must return exactly the pool (no duplicates, nothing outside it),
so with the whole pool revealed every strategy trains on the same data.  Also checks that two draws never repeat an initial judgment."""
import os, json, tempfile
from pathlib import Path
import torch
import relabeled_main_study as rms
import judgment_unit_study as jus
import judgment_unit_strategies as ju
import frozen_encoder_reward_head as frozen

def main():
    torch.set_num_threads(1); sched = json.loads((jus.single_study.OUT / "schedule.json").read_text()); lr, steps = sched["learning_rate"], sched["steps"]
    cache = frozen.load_feature_cache(jus.single_study.CACHE, jus.single_study.DATA); report = []
    with tempfile.TemporaryDirectory() as scratch:
        for seed in jus.single_study.seeds():
            ctx = jus.Context(seed, Path(scratch), cache, "B", "groups", lr, steps); baseline = ctx.fit(ctx.initial)
            state = {"cands": jus.make_candidates(ctx, ctx.pool, ctx.initial, baseline, seed)}
            for name in rms.MAIN:
                sel = ju.make_selector(name, ctx.exp)
                picks = jus.choose(ctx, name, sel, ctx.pool, ctx.initial, baseline, len(ctx.pool), seed, state)
                ok = set(picks) == set(ctx.pool) and len(picks) == len(set(picks)) and not (set(picks) & set(ctx.initial))
                report.append({"seed": seed, "strategy": name, "pool": len(ctx.pool), "returned": len(picks), "equals_pool": bool(ok)}); print(report[-1], flush=True)
    out = jus.OUT / "strategy_sanity.json"; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, indent=1)); assert all(r["equals_pool"] for r in report), "a strategy did not return the whole pool"
if __name__ == "__main__": main()
