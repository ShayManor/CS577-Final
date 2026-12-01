"""Priority order for the rest of a rater's eval queue (the rater server's `order` file): complete SFT / GRPO-from-SFT
pairs first, then GRPO without SFT, then DPO and base, on the same decisions. Already rated items are left out, so
nothing is shown again. The two clips of a pair are 5 items apart (blocks of 5 decisions, the arm shown first drawn at
random), and no decision repeats within 5 items, counting the rater's last ratings.
    python scripts/rate_order.py [--batch data/batches/ctx-eval-rate-final] [--db ...] [--rater Shay]
"""
import argparse
import glob
import json
import random
import sqlite3
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--batch", default="data/batches/ctx-eval-rate-final")
ap.add_argument("--db", default="/home/shay/nuance-rater/db/ratings-eval-final.db")
ap.add_argument("--rater", default="Shay")
ap.add_argument("--gap", type=int, default=5)
ap.add_argument("--seed", type=int, default=None, help="with --decisions: a random sample of all test decisions (no reuse bias)")
ap.add_argument("--decisions", type=int, default=0,
                help="instead: only the N decisions that reuse the most rated clips, all arms intermixed (written to eval<N>.json)")
a = ap.parse_args()
rng = random.Random(0)

clips = {r["clip_id"]: r for r in map(json.loads, open(Path(a.batch) / "clips.jsonl"))}
amap = {}
for f in glob.glob("data/policy-test/ctx-eval-0[34]-parts/*.arms.json"):
    amap.update(json.load(open(f)))
con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
hist = [c for (c,) in con.execute("SELECT clip_id FROM ratings WHERE rater=? ORDER BY created_at", (a.rater,))]
done = set(hist)
dec = {c: clips[c]["decision_id"] for c in clips}
by = {}  # decision -> arm -> clip
for c in clips:
    for x in amap[c]["arms"]:
        by.setdefault(dec[c], {})[x] = c

pairs = [d for d in by if "sft" in by[d] and "grpo-sft-500" in by[d] and not {by[d]["sft"], by[d]["grpo-sft-500"]} <= done]
rng.shuffle(pairs)
pairs.sort(key=lambda d: not ({by[d]["sft"], by[d]["grpo-sft-500"]} & done))  # half-rated pairs first
want, seen = [], set()
add = lambda c: (c not in done and c not in seen) and (want.append(c), seen.add(c))
for k in range(0, len(pairs), a.gap):
    block = pairs[k:k + a.gap]
    halves = [rng.sample([by[d]["sft"], by[d]["grpo-sft-500"]], 2) for d in block]
    for h in halves:
        add(h[0])
    for h in halves:
        add(h[1])
n_pair = len(want)
if a.decisions:
    ARMS5 = ("base", "sft", "dpo", "grpo-only-500", "grpo-sft-500")
    clips_of = {d: {c for x, c in by[d].items() if x in ARMS5} for d in by}
    pick = sorted(by, key=lambda d: (-len(clips_of[d] & done), len(clips_of[d] - done), d))[:a.decisions]
    groups = sorted(amap[next(iter(clips_of[d]))]["group"] for d in pick)
    if a.seed is not None:  # decisions where every arm is unwalkable have no clip, so sample test groups, not batch decisions
        g2d = {amap[c]["group"]: dec[c] for c in clips}
        allg = sorted(json.loads(l)["group"] for l in open("data/policy-test/eval3/sft.jsonl"))
        groups = sorted(random.Random(a.seed).sample(allg, a.decisions))
        pick = [g2d[g] for g in groups if g in g2d]
    json.dump(groups, open(Path(a.batch) / f"eval{a.decisions}.json", "w"))
    want = sorted(set().union(*(clips_of[d] - done for d in pick)))
    rng.shuffle(want)
    n_pair = 0
    slots = [(d, x) for d in pick for x in ARMS5]
    have = [(d, x) for d, x in slots if x in by[d]]
    print(f"{len(pick)} decisions: {len(slots)} arm slots, {len(slots) - len(have)} unwalkable (score 1); "
          f"{len(set().union(*(clips_of[d] for d in pick)))} distinct clips, "
          f"{len(set().union(*(clips_of[d] & done for d in pick)))} rated, {len(want)} to rate; "
          f"rated slots {sum(by[d][x] in done for d, x in have)} of {len(have)} walkable")
order_dec = pairs + [d for d in sorted(by) if d not in pairs]
for arms in ([] if a.decisions else (["grpo-only-500"], ["dpo", "base"])):
    for d in order_dec:
        for x in arms:
            if x in by[d]:
                add(by[d][x])

# keep the minimum gap between clips of one decision, counting the last rated clips
out, last = [], {dec[c]: i - len(hist) for i, c in enumerate(hist)}
pool = list(want)
while pool:
    n = len(out)
    ok = [i for i, c in enumerate(pool) if n - last.get(dec[c], -a.gap) >= a.gap]
    i = ok[0] if ok else max(range(len(pool)), key=lambda i: n - last[dec[pool[i]]])
    c = pool.pop(i)
    last[dec[c]] = n
    out.append(c)
json.dump([f"{c}:0" for c in hist + out], open(Path(a.batch) / "order.json", "w"))  # rated first, so the counter keeps them

# what the first 100 items give
pos = {c: i for i, c in enumerate(out)}
r100 = done | set(out[:100])
full = sum(1 for d in by if "sft" in by[d] and "grpo-sft-500" in by[d] and {by[d]["sft"], by[d]["grpo-sft-500"]} <= r100)
gaps = [abs(pos[by[d]["sft"]] - pos[by[d]["grpo-sft-500"]]) for d in pairs
        if by[d]["sft"] in pos and by[d]["grpo-sft-500"] in pos and by[d]["sft"] != by[d]["grpo-sft-500"]]
viol = sum(1 for i in range(len(out)) for j in range(max(0, i - a.gap + 1), i) if dec[out[i]] == dec[out[j]])
print(f"{len(done)} rated; order of {len(out)} items ({n_pair} in SFT/GRPO-from-SFT pairs over {len(pairs)} decisions); "
      f"complete pairs after the next 100: {full}; pair gaps {min(gaps, default=0)}-{max(gaps, default=0)}; gap violations {viol}")
