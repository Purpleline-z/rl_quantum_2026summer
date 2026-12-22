#!/usr/bin/env python3
"""Systematic leakage audit: every training data source x every held-out test source, by PATH and by SHA-256, for every seed.

Training sources: human pairwise training images (all initial+pool groups, raw and after the SHA filter used by the Justin runs), the 88 ideal reference images,
trajectory images used in anchoring (raw 'Justin list' and after filtering), bad images (raw and filtered).
Test sources: the 56 held-out ideal test images, the images of the held-out test pair groups.
'used' rows must be zero everywhere; 'raw' rows document what the filters removed."""
import json, sys, tempfile
from pathlib import Path
import frozen_adapter as A

def key(p): return str(Path(p).resolve())

def audit_seed(seed):
    d = A.SeedData(seed, Path(tempfile.mkdtemp())); exp = d.exp
    raw_rows = exp.rows_for(d.initial + d.pool)
    pair_raw = {key(p) for p in list(raw_rows.resolved_img1) + list(raw_rows.resolved_img2)}
    pair_used = {key(p) for p in list(d.train_rows.resolved_img1) + list(d.train_rows.resolved_img2)}
    traj_raw = {key(p) for dd in ("2022-02-04", "2022-02-06", "2022-04-11") for p in (exp.data_root / "Trajectories" / dd).glob("*.bmp")}
    bad_raw = {key(p) for p in exp.bad_paths}
    tests = {"ideal_test": {key(p) for ps in exp.test_images.values() for p in ps},
             "pair_test": {key(p) for p in list(d.test_rows.resolved_img1) + list(d.test_rows.resolved_img2)}}
    sources = {"human_pairwise_raw": pair_raw, "human_pairwise_used": pair_used, "ideal_references": {key(p) for v in d.ideal.values() for p in v},
               "trajectory_raw": traj_raw, "trajectory_used": {key(p) for p in d.traj}, "bad_raw": bad_raw, "bad_used": {key(p) for p in d.bad}}
    out = {}
    for s, paths in sources.items():
        sh = {A.sha256(p) for p in paths}
        for t, tp in tests.items():
            tsh = {A.sha256(p) for p in tp}
            out[f"{s} x {t}"] = {"path": len(paths & tp), "sha256": len(sh & tsh)}
    out["_sizes"] = {s: len(v) for s, v in sources.items()} | {t: len(v) for t, v in tests.items()}
    out["_ideal_test_x_pair_test"] = {"path": len(tests["ideal_test"] & tests["pair_test"]), "sha256": len({A.sha256(p) for p in tests["ideal_test"]} & {A.sha256(p) for p in tests["pair_test"]})}
    return out

if __name__ == "__main__":
    seeds = [42, 79, 123, 202, 303] + list(range(400, 430)) if len(sys.argv) < 2 else [int(x) for x in sys.argv[2].split(",")]
    res = {s: audit_seed(s) for s in seeds}
    Path(sys.argv[1] if len(sys.argv) > 1 else "results/leakage_audit_all_seeds.json").write_text(json.dumps(res, indent=1))
    names = [k for k in res[seeds[0]] if not k.startswith("_")]
    lines = [f"# Leakage audit, {len(seeds)} seeds ({seeds}); numbers = images shared with the held-out set (path / SHA-256): seeds affected, max over seeds\n", "| training source x test source | seeds with path overlap | seeds with SHA-256 overlap | max path | max SHA-256 |", "|---|---|---|---|---|"]
    for n in names: lines.append(f"| {n} | {sum(res[s][n]['path']>0 for s in seeds)} | {sum(res[s][n]['sha256']>0 for s in seeds)} | {max(res[s][n]['path'] for s in seeds)} | {max(res[s][n]['sha256'] for s in seeds)} |")
    lines.append(f"\nideal test x pair test (both held out): seeds with SHA-256 overlap {sum(res[s]['_ideal_test_x_pair_test']['sha256']>0 for s in seeds)}")
    used_bad = [n for n in names if "used" in n or n.startswith("ideal_references") if any(res[s][n]['path'] or res[s][n]['sha256'] for s in seeds)]
    lines.append(f"\nSources actually used for training with ANY overlap: {used_bad or 'none'}")
    Path(sys.argv[1].replace('.json', '.md') if len(sys.argv) > 1 else "results/leakage_audit_all_seeds.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
