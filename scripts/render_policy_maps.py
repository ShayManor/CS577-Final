"""Render the policy's top-down map (nuance.render.render_topdown_ego) next to each decision's front frame, for batches
rendered before the map existed. Habitat env:
    PYTHONPATH=. ~/miniconda3/envs/nuance/bin/python scripts/render_policy_maps.py data/batches/ctx-rate-0{1..6}
"""
import json
import sys
from pathlib import Path

import numpy as np

from nuance import grounding as G
from nuance.actions import decision_of
from nuance.render import load_spot, render_topdown_ego
from nuance.scenes import make_sim

jobs = {}  # scene: [(decision, out_png)]
for b in map(Path, sys.argv[1:]):
    seen = set()
    for r in map(json.loads, open(b / "clips.jsonl")):
        if r["decision_id"] in seen:
            continue
        seen.add(r["decision_id"])
        jobs.setdefault(r["scene_id"], []).append((decision_of(r), b / (r["front_frame"][:-len(".png")] + "_top.png")))

sim = None
for k, (scene, ds) in enumerate(sorted(jobs.items())):
    if sim is not None:
        sim.close()
    sim = make_sim(scene)
    spot = load_spot(sim)
    for d, out in ds:
        try:
            people = [G.add_person(sim, p["model"], np.array(p["at"]), p["yaw"]) for p in d["person"] or []]
        except IndexError:  # the person's HSSD model is not on this machine
            print(f"skipped {out}: person model missing", flush=True)
            continue
        try:
            render_topdown_ego(sim, spot, np.array(d["pre"][-1]), d["yaw"], out)
        finally:
            for o in people:
                G.remove_object(sim, o)
    print(f"{k + 1}/{len(jobs)} {scene}: {len(ds)} maps", flush=True)
