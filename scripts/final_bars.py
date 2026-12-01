"""Bar chart of the five arms' final test-set results (data/policy-test/eval3): failure rate and reward-model score,
greedy and over 8 samples, with 95% intervals from resampling test scenes. An action with no clip scores 1.
    python scripts/final_bars.py   ->  data/previews/final-test-bars.png
"""
import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

E = "data/policy-test/eval3/"
ARMS = ["base", "sft", "dpo", "grpo-only-500", "grpo-sft-500"]
NAME = {"base": "base", "sft": "SFT", "dpo": "DPO", "grpo-only-500": "GRPO\nno SFT", "grpo-sft-500": "GRPO\nfrom SFT"}
COL = {"base": "#bbbbbb", "sft": "#4c78a8", "dpo": "#2a9d8f", "grpo-only-500": "#777777", "grpo-sft-500": "#d95f02"}
L = lambda f: {q["group"]: q for q in map(json.loads, open(f))}
S = {a: L(E + a + ".jsonl") for a in ARMS}
R = {a: L(E + a + "/results.jsonl") for a in ARMS}
W = {a: {(r["group"], r["sample"]): r for r in map(json.loads, open(E + f"samples/{a}/results.jsonl"))} for a in ARMS}
SC = {}
for f in glob.glob(E + "scores/*.jsonl"):
    for x in map(json.loads, open(f)):
        SC[x["key"]] = x["score"]
G = sorted(S["sft"])
sc = np.array([S["sft"][g]["scene_id"] for g in G])


def score(a, kind, g, s, r):
    return 1.0 if r["video"] is None else SC[f"{a}|{kind}|{g}|{s}"]


val = {}  # arm -> metric -> per-decision values
for a in ARMS:
    val[a] = {
        "fail_g": np.array([R[a][g]["video"] is None for g in G], float),
        "fail_s": np.array([np.mean([W[a][(g, s)]["video"] is None for s in S[a][g]["samples"]]) for g in G]),
        "rm_g": np.array([score(a, "greedy", g, "", R[a][g]) for g in G]),
        "rm_s": np.array([np.mean([score(a, "sample", g, s, W[a][(g, s)]) for s in S[a][g]["samples"]]) for g in G]),
    }
U = sorted(set(sc))
ix = {u: np.flatnonzero(sc == u) for u in U}
rng = np.random.default_rng(0)
D = [np.concatenate([ix[u] for u in rng.choice(U, len(U))]) for _ in range(10000)]
ci = lambda v: np.percentile([v[d].mean() for d in D], [2.5, 97.5])

plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
x = np.arange(len(ARMS))
for k, (pre, lab) in enumerate((("fail", "actions Spot cannot walk"), ("rm", "reward-model score"))):
    for j, (suf, w0, hatch) in enumerate((("_g", -0.2, None), ("_s", 0.2, "////"))):
        for i, a in enumerate(ARMS):
            v = val[a][pre + suf]
            m, (lo, hi) = v.mean(), ci(v)
            ax[k].bar(i + w0, m, 0.38, color=COL[a], alpha=1 if suf == "_g" else 0.55, edgecolor="white", lw=0)
            ax[k].errorbar(i + w0, m, [[m - lo], [hi - m]], color="#333333", lw=0.9, capsize=0)
            print(f"{a:14s} {pre}{suf} {m:.3f} [{lo:.3f}, {hi:.3f}]")
    ax[k].set_xticks(x)
    ax[k].set_xticklabels([NAME[a] for a in ARMS])
    ax[k].set_title(lab, fontsize=9)
    ax[k].spines[["top", "right"]].set_visible(False)
ax[1].set_ylim(1, 4)
ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
from matplotlib.patches import Patch
ax[1].legend([Patch(color="#666666"), Patch(color="#666666", alpha=0.55)], ["greedy", "8 samples"], frameon=False,
             loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig("data/previews/final-test-bars.png", dpi=200)
