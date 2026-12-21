"""Merge the v1.8 pairwise CSV with the 2026 human-comparison export into one v1.8-format CSV.

Rules (decided by the project owner):
  * rows present in the new export use the NEW outcome (relabeled rows take the new label);
  * v1.8 rows that cannot be linked to the new export keep their OLD label and OLD image paths;
  * a frame that is the same image as a v1.8 image uses the OLD image file;
  * the Confidence column is not carried over.

Linking v1.8 images to new frame ids uses the labeling timestamp (to the second), which both
files record. Only rows whose (timestamp, type, labeler) key is unique on both sides are used as
anchors; the anchor mapping must be perfectly self-consistent or the script stops.

Usage:
  python build_relabeled_pairwise_csv.py --v18 <v1.8 csv> --human-pairs <historical-human-pairs.csv> \
      --frames <frames.csv> --out <merged.csv> [--needed-frame-ids <txt>] [--new-image-dir images]
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import pandas as pd

NEW_TO_OLD_TYPE = {"1x1": "(1 x 1)", "c6x2": "c(6 x 2)", "RT13": "(√13 x √13)", "HTR": "HTR",
                   "Twinned": "Twinned(2 x 1)", "Other": "Other"}
OLD_TO_NEW_TYPE = {v: k for k, v in NEW_TO_OLD_TYPE.items()}
OUTCOME_TO_WINNER = {"left": "1", "right": "2", "tie": "tie", "neither": "not_apply"}
WINNER_TO_OUTCOME = {v: k for k, v in OUTCOME_TO_WINNER.items()}
FLIP = {"left": "right", "right": "left"}
KEY = ["ts", "type", "lab"]


def norm_ts(value) -> str:
    return str(value).replace("T", " ")[:19]


def canonical(a: int, b: int, outcome: str) -> tuple[int, int, str]:
    return (a, b, outcome) if a <= b else (b, a, FLIP.get(outcome, outcome))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v18", required=True); ap.add_argument("--human-pairs", required=True)
    ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--needed-frame-ids"); ap.add_argument("--new-image-dir", default="images")
    ap.add_argument("--scope", choices=["v1.8", "all"], default="v1.8",
                    help="v1.8: exactly the v1.8 rows, new outcome where the export changed one (default). "
                         "all: every export row plus unlinked v1.8 rows (needs new image files).")
    a = ap.parse_args()

    old = pd.read_csv(a.v18)
    original_columns = list(old.columns)
    hp = pd.read_csv(a.human_pairs, encoding="utf-8-sig")
    fr = pd.read_csv(a.frames, encoding="utf-8-sig").set_index("frame_id")
    old["ts"] = old.Created_At.map(norm_ts); old["type"] = old.Reconstruction_Type.map(OLD_TO_NEW_TYPE)
    old["lab"] = old.Labeler_Name; old["out"] = old.Winner.astype(str).map(WINNER_TO_OUTCOME)
    hp["ts"] = hp.labeled_at_original.map(norm_ts); hp["type"] = hp.reconstruction; hp["lab"] = hp.original_reviewer
    if old.out.isna().any() or old.type.isna().any():
        sys.exit("v1.8 file has Winner or Reconstruction_Type values this script does not know.")
    if hp.duplicated(["left_id", "right_id", "type"]).any():
        sys.exit("Export has more than one row for a (left, right, type); expected at most one.")

    # Pass 1: unique-key anchors give old image path -> new frame id.
    uo = old.groupby(KEY).filter(lambda g: len(g) == 1); uh = hp.groupby(KEY).filter(lambda g: len(g) == 1)
    votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for _, r in uo.merge(uh, on=KEY, suffixes=("_o", "_n")).iterrows():
        votes[r.Image1_Path][int(r.left_id)] += 1; votes[r.Image2_Path][int(r.right_id)] += 1
    total = sum(sum(c.values()) for c in votes.values())
    agree = sum(c.most_common(1)[0][1] for c in votes.values())
    if agree != total:
        sys.exit(f"Anchor mapping is not self-consistent ({agree}/{total} votes agree); refusing to continue.")
    path_to_frame = {p: c.most_common(1)[0][0] for p, c in votes.items()}
    anchors = len(uo.merge(uh, on=KEY))

    # Pass 2: extend with non-unique keys when exactly one candidate fits the images already mapped.
    by_key = hp.groupby(KEY)
    changed = True
    while changed:
        changed = False
        for _, r in old.iterrows():
            p1, p2 = r.Image1_Path, r.Image2_Path
            if p1 in path_to_frame and p2 in path_to_frame: continue
            if (r.ts, r.type, r.lab) not in by_key.groups: continue
            cands = by_key.get_group((r.ts, r.type, r.lab))
            cands = cands[[(p1 not in path_to_frame or path_to_frame[p1] == l) and (p2 not in path_to_frame or path_to_frame[p2] == rr)
                           for l, rr in zip(cands.left_id, cands.right_id)]]
            if len(cands) == 1:
                row = cands.iloc[0]
                for p, f in ((p1, int(row.left_id)), (p2, int(row.right_id))):
                    if p not in path_to_frame: path_to_frame[p] = f; changed = True
    frame_to_path: dict[int, str] = {}
    for p, f in sorted(path_to_frame.items()): frame_to_path.setdefault(f, p)
    many_to_one = len(path_to_frame) - len(frame_to_path)

    # Compare each linked v1.8 row with the export.
    hp_index = {(int(l), int(r), t): i for i, (l, r, t) in enumerate(zip(hp.left_id, hp.right_id, hp.type))}
    source = {}; link = {}; unmatched_old = []; status = collections.Counter()
    for i, r in old.iterrows():
        f1, f2 = path_to_frame.get(r.Image1_Path), path_to_frame.get(r.Image2_Path)
        j = None if f1 is None or f2 is None else hp_index.get((f1, f2, r.type), hp_index.get((f2, f1, r.type)))
        if j is None: unmatched_old.append(i); status["v1.8 row not linkable (old label and old images kept)"] += 1; continue
        flipped = (f1, f2, r.type) not in hp_index
        old_out = FLIP.get(r.out, r.out) if flipped else r.out
        same = old_out == hp.outcome.iloc[j]
        source[j] = "v1.8_unchanged" if same else "relabeled"
        link[i] = (j, flipped, same)
        status["v1.8 row linked, same outcome" if same else "v1.8 row linked, outcome changed (new used)"] += 1

    def path_of(frame_id: int) -> tuple[str, str]:
        if frame_id in frame_to_path:
            p = frame_to_path[frame_id]; return p, Path(p).name
        return f"{a.new_image_dir}/{frame_id}.bmp", str(fr.filename.get(frame_id, f"{frame_id}.bmp"))

    if a.scope == "v1.8":
        # Exactly the v1.8 rows, same order, paths and columns. Only Winner (and the labeler) change where the
        # export holds a different outcome. Confidence is not used, so it is blanked for every row.
        out_rows = []
        for i, r in old.iterrows():
            row = {c: r[c] for c in original_columns}
            row["Original_Winner"], row["Original_Labeler"] = str(r.Winner), r.Labeler_Name
            if i in link and not link[i][2]:
                j, flipped, _ = link[i]
                new_out = hp.outcome.iloc[j]; new_out = FLIP.get(new_out, new_out) if flipped else new_out
                row["Winner"] = OUTCOME_TO_WINNER[new_out]; row["Labeler_Name"] = hp.reviewer.iloc[j]
                row["Label_Source"] = "relabeled_2026-09"
            else:
                row["Winner"] = str(r.Winner)
                row["Label_Source"] = "v1.8_unchanged" if i in link else "v1.8_unlinked_kept"
            row["Confidence"] = ""
            out_rows.append(row)
        merged = pd.DataFrame(out_rows)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); merged.to_csv(a.out, index=False)
        print(f"anchors (unique key on both sides): {anchors}; old image paths linked to frames: {len(path_to_frame)} of "
              f"{len(set(old.Image1_Path) | set(old.Image2_Path))}; paths sharing a frame: {many_to_one}")
        for k, v in status.items(): print(f"  {k}: {v}")
        print(f"rows written: {len(merged)} (v1.8 has {len(old)})"); print(merged.Label_Source.value_counts().to_string())
        ch = merged[merged.Label_Source == "relabeled_2026-09"]
        print("relabeled rows by type:"); print(ch.Reconstruction_Type.value_counts().to_string())
        print("relabeled rows by original labeler:"); print(ch.Original_Labeler.value_counts().to_string())
        return

    rows = []
    for j, r in hp.iterrows():
        (p1, n1), (p2, n2) = path_of(int(r.left_id)), path_of(int(r.right_id))
        rows.append({"Image1_Path": p1, "Image1_Name": n1, "Image2_Path": p2, "Image2_Name": n2,
                     "Reconstruction_Type": NEW_TO_OLD_TYPE[r.type], "Winner": OUTCOME_TO_WINNER[r.outcome],
                     "Labeler_Name": r.reviewer, "Notes": "", "Created_At": r.labeled_at, "Brightness_1": "", "Brightness_2": "",
                     "Confidence": "", "Label_Source": source.get(j, "new_since_v1.8"),
                     "Frame1_Id": int(r.left_id), "Frame2_Id": int(r.right_id)})
    for i in unmatched_old:
        r = old.loc[i]
        rows.append({"Image1_Path": r.Image1_Path, "Image1_Name": r.Image1_Name, "Image2_Path": r.Image2_Path, "Image2_Name": r.Image2_Name,
                     "Reconstruction_Type": r.Reconstruction_Type, "Winner": str(r.Winner), "Labeler_Name": r.Labeler_Name, "Notes": "",
                     "Created_At": r.Created_At, "Brightness_1": "", "Brightness_2": "", "Confidence": "",
                     "Label_Source": "v1.8_kept_unlinked", "Frame1_Id": "", "Frame2_Id": ""})
    merged = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(a.out, index=False)

    needed = sorted({int(f) for col in ("Frame1_Id", "Frame2_Id") for f in merged[col].dropna() if f != ""
                     and int(f) not in frame_to_path})
    if a.needed_frame_ids: Path(a.needed_frame_ids).write_text("\n".join(map(str, needed)) + "\n")

    print(f"anchors (unique key on both sides): {anchors}; old image paths linked to frames: {len(path_to_frame)} of "
          f"{len(set(old.Image1_Path) | set(old.Image2_Path))}; paths sharing a frame: {many_to_one}")
    for k, v in status.items(): print(f"  {k}: {v}")
    print(f"merged rows: {len(merged)}"); print(merged.Label_Source.value_counts().to_string())
    four = merged[merged.Reconstruction_Type.isin(["(1 x 1)", "c(6 x 2)", "(√13 x √13)", "HTR"])]
    print(f"rows of the four active types: {len(four)}"); print(four.Reconstruction_Type.value_counts().to_string())
    print(f"frames that need a new image file (no v1.8 image): {len(needed)}")


if __name__ == "__main__":
    main()
