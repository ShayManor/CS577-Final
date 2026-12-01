"""GRPO training curves with and without SFT: mean reward and unwalkable fraction per step (raw faint, 20-step mean).
    python scripts/grpo_curves.py   ->  data/previews/grpo-curves.png
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = "data/policy-test/train-logs/"
RUNS = [("grpo-sft-500", "GRPO from SFT", "#d95f02"), ("grpo-only", "GRPO, no SFT", "#777777")]
W = 20
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
for n, lab, c in RUNS:
    h = [x for x in json.load(open(T + n + ".json"))["log_history"] if "reward" in x]
    s = np.array([x["step"] for x in h])
    for a, k in zip(ax, ["reward", "unwalkable_frac"]):
        v = np.array([x[k] for x in h], float)
        a.plot(s, v, color=c, lw=0.5, alpha=0.25)
        a.plot(s[W - 1:], np.convolve(v, np.ones(W) / W, "valid"), color=c, lw=1.6, label=lab)
        print(f"{n:13s} {k:16s} steps 1-20 {v[:20].mean():.3f}  241-260 {v[240:260].mean():.3f}  481-500 {v[-20:].mean():.3f}")
for a, t in zip(ax, ["mean reward", "unwalkable fraction"]):
    a.set_title(t, fontsize=9)
    a.set_xlim(0, 500)
    a.set_xlabel("step")
    a.spines[["top", "right"]].set_visible(False)
ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax[0].legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig("data/previews/grpo-curves.png", dpi=200)
