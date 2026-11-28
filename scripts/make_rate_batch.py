"""Compile kept decision points from rendered batches into one batch for the rating server.

Decisions are renamed r<start>, r<start+1>, ... (sources.json maps each back to the batch it was rendered in), the
front frames are copied, and the clips are re-encoded for the browser (1600 px wide, x264 CRF 26, faststart), as in
ctx-rate-02.
    python scripts/make_rate_batch.py KEEP_JSON OUT [--start 160]
KEEP_JSON is a list of {"batch": ..., "decision_id": ...}; batches are read from data/batches/<batch>.
"""
import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nuance.instructions import SPECS

ap = argparse.ArgumentParser()
ap.add_argument("keep")
ap.add_argument("out")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--same-family-alts", action="store_true", help="drop alternatives from another family")
a = ap.parse_args()
out = Path(a.out)
(out / "videos").mkdir(parents=True, exist_ok=True)
(out / "frames").mkdir(exist_ok=True)
keep = json.load(open(a.keep))
records, sources, jobs = [], {}, []
for k, kd in enumerate(keep):
    b = Path("data/batches") / kd["batch"]
    rid = f"r{a.start + k:03d}"
    sources[rid] = f"{kd['batch']}/{kd['decision_id']}"
    rs = [r for r in map(json.loads, open(b / "clips.jsonl")) if r["decision_id"] == kd["decision_id"]]
    assert rs, kd
    shutil.copy(b / rs[0]["front_frame"], out / "frames" / f"{rid}.png")
    shutil.copy(b / (rs[0]["front_frame"][:-len(".png")] + "_top.png"), out / "frames" / f"{rid}_top.png")
    for r in rs:
        r = {**r, "decision_id": rid, "front_frame": f"frames/{rid}.png"}
        if a.same_family_alts:
            fam = lambda ins: SPECS[ins].family if ins in SPECS else r["action_type"]  # approach text is said()
            r["alt_instructions"] = [x for x in r["alt_instructions"] if fam(x) == fam(r["instruction"])]
        jobs.append((b / r["video"], out / r["video"]))
        records.append(r)


def encode(job):
    src, dst = job
    if not dst.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", "scale=1600:-2", "-c:v", "libx264",
                        "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)], check=True)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(encode, jobs))
with open(out / "clips.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in records)
json.dump(sources, open(out / "sources.json", "w"), indent=0)
json.dump(keep, open(out / "keep.json", "w"))
print(f"{len(keep)} decisions, {len(records)} clips in {out}")
