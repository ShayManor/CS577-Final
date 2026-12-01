"""Final results on walkable actions only: an action Spot cannot walk is dropped, not scored 1.
Human rating of each arm's greedy clip on the 49 rated test decisions (eval50.json minus flagged decisions), and
reward-model score of the greedy action and of the 8 samples on all 139 test decisions. Each arm also gets its paired
difference from SFT on the decisions where both arms are walkable. 95% intervals resample test scenes.
    python scripts/walkable_results.py  ->  data/previews/walkable-results.png, data/previews/walkable-results.json
"""
import glob
import json
import sqlite3
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

E = Path("data/policy-test/eval3")
B = Path("data/batches/ctx-eval-rate-final")
DB = "/home/shay/nuance-rater/db/ratings-eval-final.db"
ARMS = ["base", "sft", "dpo", "grpo-only-500", "grpo-sft-500", "grpo-kl-500"]
NAME = {"base": "base", "sft": "SFT", "dpo": "DPO", "grpo-only-500": "GRPO\nno SFT", "grpo-sft-500": "GRPO\nfrom SFT",
        "grpo-kl-500": "GRPO\n+ KL"}
COL = {"base": "#bbbbbb", "sft": "#4c78a8", "dpo": "#2a9d8f", "grpo-only-500": "#777777", "grpo-sft-500": "#d95f02",
       "grpo-kl-500": "#b5179e"}
rng = np.random.default_rng(0)
L = lambda f: {q["group"]: q for q in map(json.loads, open(f))}
S = {a: L(E / f"{a}.jsonl") for a in ARMS}
R = {a: L(E / a / "results.jsonl") for a in ARMS}
W = {a: {(r["group"], r["sample"]): r for r in map(json.loads, open(E / "samples" / a / "results.jsonl"))} for a in ARMS}
SC = {}
for f in glob.glob(str(E / "scores" / "*.jsonl")):
    for x in map(json.loads, open(f)):
        SC[x["key"]] = x["score"]
scene = {g: S["sft"][g]["scene_id"] for g in S["sft"]}

# human ratings: rated, unflagged clips of the step-500 batches, on the fixed decision set
amap = {}
for f in glob.glob("data/policy-test/ctx-eval-0[34]-parts/*.arms.json"):
    for c, v in json.load(open(f)).items():  # a clip id is a content hash, so two batches can share a clip
        amap.setdefault(c, {**v, "arms": []})["arms"] += v["arms"]
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
bad = {amap[c]["group"] for (c,) in con.execute("SELECT clip_id FROM ratings WHERE rater='Shay' AND flagged=1") if c in amap}
D50 = [g for g in json.load(open(B / "eval50.json")) if g not in bad]
H = {}
for c, s in con.execute("SELECT clip_id, score FROM ratings WHERE rater='Shay' AND score IS NOT NULL AND flagged=0"):
    for a in amap.get(c, {}).get("arms", []):
        H[(a, amap[c]["group"])] = s

vals = {  # metric -> arm -> {decision: value over walkable actions}
    "human": {a: {g: H[(a, g)] for g in D50 if (a, g) in H} for a in ARMS},
    "rm_greedy": {a: {g: SC[f"{a}|greedy|{g}|"] for g in S[a] if R[a][g]["video"] is not None} for a in ARMS},
    "rm_sampled": {a: {g: np.mean(v) for g in S[a] if (v := [SC[f"{a}|sample|{g}|{s}"] for s in S[a][g]["samples"]
                                                          if W[a][(g, s)]["video"] is not None])} for a in ARMS},
}
# pooled over walkable samples: a decision weighs by its number of walkable samples
pooled = {a: [(g, SC[f"{a}|sample|{g}|{s}"]) for g in S[a] for s in S[a][g]["samples"] if W[a][(g, s)]["video"] is not None]
          for a in ARMS}


def boot(pairs):
    """mean and 95% interval of (decision, value) pairs, resampling scenes."""
    by = {}
    for g, v in pairs:
        by.setdefault(scene[g], []).append(v)
    U = sorted(by)
    bs = [np.mean([v for u in rng.choice(U, len(U)) for v in by[u]]) for _ in range(10000)]
    return float(np.mean([v for _, v in pairs])), *map(float, np.percentile(bs, [2.5, 97.5]))


out = {}
for k in ("human", "rm_greedy", "rm_sampled"):
    out[k] = {}
    for a in ARMS:
        d = vals[k][a]
        if not d:
            continue
        pairs = pooled[a] if k == "rm_sampled" else list(d.items())
        m, lo, hi = boot(pairs)
        r = {"n": len(pairs), "mean": m, "lo": lo, "hi": hi}
        if a != "sft":
            P = [(g, d[g] - vals[k]["sft"][g]) for g in d if g in vals[k]["sft"]]
            if P:
                dm, dlo, dhi = boot(P)
                r.update(n_pair=len(P), diff=dm, dlo=dlo, dhi=dhi)
        out[k][a] = r
        print(f"{k:10s} {a:14s} n={r['n']:4d}  {m:.2f} [{lo:.2f}, {hi:.2f}]" +
              (f"   minus SFT {r['diff']:+.2f} [{r['dlo']:+.2f}, {r['dhi']:+.2f}] over {r['n_pair']}" if "diff" in r else ""))

# GRPO from SFT minus GRPO without SFT, paired per decision; "fail=1" scores an unwalkable action 1 (the paper's rule)
X, Y = "grpo-sft-500", "grpo-only-500"
fail1 = {  # metric -> arm -> {decision: value with unwalkable = 1}
    "rm_greedy": {a: {g: vals["rm_greedy"][a].get(g, 1.0) for g in S[a]} for a in (X, Y)},
    "rm_sampled": {a: {g: np.mean([SC[f"{a}|sample|{g}|{s}"] if W[a][(g, s)]["video"] is not None else 1.0
                                  for s in S[a][g]["samples"]]) for g in S[a]} for a in (X, Y)},
    "fail": {a: {g: float(R[a][g]["video"] is None) for g in S[a]} for a in (X, Y)},
    "human": {a: {g: vals["human"][a].get(g, 1.0 if R[a][g]["video"] is None else None) for g in D50} for a in (X, Y)},
}
fail1["human"] = {a: {g: v for g, v in d.items() if v is not None} for a, d in fail1["human"].items()}
gx = {}
for lab, d in (("RM greedy, walkable", vals["rm_greedy"]), ("RM greedy, fail=1", fail1["rm_greedy"]),
               ("RM 8 samples, walkable", vals["rm_sampled"]), ("RM 8 samples, fail=1", fail1["rm_sampled"]),
               ("greedy failure rate", fail1["fail"]),
               ("human, walkable", vals["human"]), ("human, fail=1", fail1["human"])):
    P = [(g, d[X][g] - d[Y][g]) for g in d[X] if g in d[Y]]
    m, lo, hi = boot(P)
    gx[lab] = {"n": len(P), "diff": m, "lo": lo, "hi": hi}
    print(f"GRPO from SFT minus no SFT  {lab:24s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(P)}")
out["grpo_sft_minus_no_sft"] = gx
json.dump(out, open("data/previews/walkable-results.json", "w"), indent=1)

plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(1, 5, figsize=(13.5, 2.6), gridspec_kw={"width_ratios": [1, 1, 1, 0.42, 1]})
ax[3].axis("off")
ax = [ax[0], ax[1], ax[2], ax[4]]
for k, (key, t) in enumerate((("human", "human rating, greedy (49 decisions)"), ("rm_greedy", "reward model, greedy"),
                              ("rm_sampled", "reward model, 8 samples"))):
    A = [a for a in ARMS if a in out[key]]
    for i, a in enumerate(A):
        r = out[key][a]
        ax[k].bar(i, r["mean"] - 1, 0.7, bottom=1, color=COL[a])
        ax[k].errorbar(i, r["mean"], [[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], color="#333333", lw=0.9)
        ax[k].text(i, 1.08, str(r["n"]), ha="center", va="bottom", fontsize=6, color="white" if a != "base" else "#333333")
    ax[k].set_xticks(range(len(A)))
    ax[k].set_xticklabels([NAME[a] for a in A], fontsize=6.5)
    ax[k].set_title(t, fontsize=8)
    ax[k].set_ylim(1, 5)
    ax[k].spines[["top", "right"]].set_visible(False)
for k in (1, 2):
    ax[k].set_yticklabels([])
labs = list(gx)
for i, l in enumerate(labs):
    r, y = gx[l], len(labs) - 1 - i
    ax[3].errorbar(r["diff"], y, xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o", ms=3.5, lw=1,
                   color=COL[X] if r["lo"] > 0 or r["hi"] < 0 else "#999999")
ax[3].axvline(0, color="#333333", lw=0.6, ls=":")
ax[3].set_yticks(range(len(labs)))
ax[3].set_yticklabels(labs[::-1], fontsize=6.5)
ax[3].set_title("GRPO from SFT minus GRPO no SFT", fontsize=8)
ax[3].spines[["top", "right"]].set_visible(False)
plt.subplots_adjust(left=0.03, right=0.99, bottom=0.2, top=0.88, wspace=0.12)
plt.savefig("data/previews/walkable-results.png", dpi=200)
