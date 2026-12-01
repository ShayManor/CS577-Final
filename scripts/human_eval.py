"""Human ratings of the test-set policy clips (the rater batch ctx-eval-rate-final), possibly a partial set.

Joins the rater's scores (ratings-eval-final.db) to the arms that produced each clip (data/policy-test/*-parts/*.arms.json)
and to the reward model's score of the same greedy action (data/policy-test/eval3/scores). Prints, for the paper:
  - per arm, the mean human rating of its rated clips, with a 95% bootstrap interval over test scenes;
  - GRPO from SFT minus SFT, paired on decisions where both arms' clips are rated, and again counting an unwalkable
    greedy action as 1 (the reward-model metric's rule) on decisions where the other arm's clip is rated;
  - agreement between the reward model and the rater on the rated clips (Pearson, Spearman, bootstrap over scenes).
Writes paper/figures/human.json and a figure (paper/figures/human.pdf, data/previews/paper-human.png).
    python scripts/human_eval.py [--db PATH] [--rater Shay]
"""
import argparse
import glob
import json
import sqlite3
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="/home/shay/nuance-rater/db/ratings-eval-final.db")
ap.add_argument("--batch", nargs="+", default=["data/batches/ctx-eval-rate-final", "data/batches/ctx-eval-rate-r50kl"])
ap.add_argument("--rater", default="Shay")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()

ARMS = ["base", "sft", "dpo", "grpo-sft-500", "grpo-only-500", "grpo-kl-500"]
NAME = {"base": "base", "sft": "SFT", "dpo": "DPO", "grpo-sft-500": "GRPO from SFT", "grpo-only-500": "GRPO, no SFT",
        "grpo-kl-500": "GRPO from SFT + KL"}
E = Path("data/policy-test/eval3")
rng = np.random.default_rng(0)

clips = {r["clip_id"]: r for b in a.batch for r in map(json.loads, open(Path(b) / "clips.jsonl"))}
amap = {}
for f in glob.glob("data/policy-test/*-parts/*.arms.json"):
    if Path(f).parent.name in ("ctx-eval-03-parts", "ctx-eval-04-parts"):  # the step-500 batches only
        for c, v in json.load(open(f)).items():  # a clip id is a content hash, so two batches can share a clip
            amap.setdefault(c, {**v, "arms": []})["arms"] += v["arms"]
con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
rated = {c: s for c, s in con.execute("SELECT clip_id, score FROM ratings WHERE rater=? AND score IS NOT NULL AND flagged=0",
                                     (a.rater,)) if c in clips and c in amap}
ARMS = [x for x in ARMS if (E / x / "results.jsonl").exists()]
fail = {x: {r["group"]: r["video"] is None for r in map(json.loads, open(E / x / "results.jsonl"))} for x in ARMS}
gscene = {r["group"]: r["scene_id"] for x in ARMS for r in map(json.loads, open(E / f"{x}.jsonl"))}
rm = {}
for f in glob.glob(str(E / "scores" / "*.jsonl")):
    for r in map(json.loads, open(f)):
        rm[r["key"]] = r["score"]

# one row per (rated clip, arm that produced it)
rows = [(x, amap[c]["group"], clips[c]["scene_id"], s, c) for c, s in rated.items() for x in amap[c]["arms"] if x in ARMS]
scenes = sorted({r[2] for r in rows})
print(f"{len(rated)} rated clips of {len(clips)}, {len({amap[c]['group'] for c in rated})} decisions, {len(scenes)} scenes")


def boot(stat, groups):
    """95% percentile interval of stat(list of scenes) over scene resamples."""
    v = [stat(list(rng.choice(groups, len(groups)))) for _ in range(a.boot)]
    v = np.array([x for x in v if x is not None and np.isfinite(x)])
    return np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)


out = {"n_rated": len(rated), "n_clips": len(clips), "arms": {}}
for x in ARMS:
    R = [r for r in rows if r[0] == x]
    if not R:
        continue
    by = {}
    for r in R:
        by.setdefault(r[2], []).append(r[3])
    m = lambda sc: np.mean([s for q in sc for s in by.get(q, [])]) if any(q in by for q in sc) else None
    lo, hi = boot(m, sorted(by))
    out["arms"][x] = {"n": len(R), "mean": float(np.mean([r[3] for r in R])), "lo": float(lo), "hi": float(hi)}
    # the full test set's greedy failure rate; a failure counts as 1, the rated clips stand for the walkable actions
    fs = {}
    for g, v in fail[x].items():
        fs.setdefault(gscene[g], []).append(v)
    f = float(np.mean(list(fail[x].values())))
    w = lambda sc: (lambda r, q: (1 - q) * r + q)(m(sc), np.mean([v for s_ in sc for v in fs.get(s_, [])])) if m(sc) is not None else None
    wlo, whi = boot(w, sorted(fs))
    out["arms"][x].update(with_failures=(1 - f) * out["arms"][x]["mean"] + f, wf_lo=float(wlo), wf_hi=float(whi), fail=f)
    print(f"{NAME[x]:20s} n={len(R):3d} human {out['arms'][x]['mean']:.2f} [{lo:.2f}, {hi:.2f}]"
          f"  with failures as 1 ({f:.0%} unwalkable): {out['arms'][x]['with_failures']:.2f} [{wlo:.2f}, {whi:.2f}]")

# paired GRPO from SFT minus SFT
H = {(x, g): s for x, g, sc, s, c in rows}
SC = {g: sc for x, g, sc, s, c in rows}
for b in [y for y in ("grpo-sft-500", "grpo-only-500", "grpo-kl-500", "dpo") if y in ARMS]:
    both = [(SC[g], H[(b, g)] - H[("sft", g)]) for (x, g) in H if x == b and ("sft", g) in H]
    # an unwalkable greedy action scores 1 when the other arm's clip at that decision is rated
    wf = both + [(SC[g], 1 - H[("sft", g)]) for (x, g) in H if x == "sft" and (b, g) not in H and fail[b].get(g)] \
              + [(SC[g], H[(b, g)] - 1) for (x, g) in H if x == b and ("sft", g) not in H and fail["sft"].get(g)]
    for lab, P in (("both rated", both), ("unwalkable = 1", wf)):
        if not P:
            continue
        by = {}
        for sc, d in P:
            by.setdefault(sc, []).append(d)
        m = lambda sc: np.mean([d for q in sc for d in by.get(q, [])]) if any(q in by for q in sc) else None
        lo, hi = boot(m, sorted(by))
        d = float(np.mean([p[1] for p in P]))
        out.setdefault("paired", {}).setdefault(b, {})[lab] = {"n": len(P), "diff": d, "lo": float(lo), "hi": float(hi)}
        print(f"{NAME[b]} minus SFT, {lab}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] over {len(P)} decisions")

# the five arms on the fixed decision set (eval50.json from rate_order.py --decisions 50): an unwalkable greedy action
# scores 1, a walkable one its human rating; decisions where a walkable clip is not yet rated are left out of that arm
F = Path(a.batch[0]) / "eval50.json"
if F.exists():
    # a decision whose clips the rater flagged as broken (e.g. the instruction names an object not in the scene) is dropped for every arm
    bad = {amap[c]["group"] for (c,) in con.execute("SELECT clip_id FROM ratings WHERE rater=? AND flagged=1", (a.rater,)) if c in amap}
    D50 = [g for g in json.load(open(F)) if g not in bad]
    A5 = [x for x in ("base", "sft", "dpo", "grpo-only-500", "grpo-sft-500", "grpo-kl-500") if x in ARMS]
    v = {x: {g: (1 if fail[x][g] else H.get((x, g))) for g in D50} for x in A5}
    v = {x: {g: q for g, q in d.items() if q is not None} for x, d in v.items()}
    print(f"--- {len(D50)} fixed decisions (unwalkable = 1)")
    for x in A5:
        by = {}
        for g, q in v[x].items():
            by.setdefault(gscene[g], []).append(q)
        m = lambda sc: np.mean([q for s_ in sc for q in by.get(s_, [])]) if any(s_ in by for s_ in sc) else None
        lo, hi = boot(m, sorted(by))
        r = {"n": len(v[x]), "mean": float(np.mean(list(v[x].values()))), "lo": float(lo), "hi": float(hi)}
        if x != "sft":
            P = {}
            for g in set(v[x]) & set(v["sft"]):
                P.setdefault(gscene[g], []).append(v[x][g] - v["sft"][g])
            md = lambda sc: np.mean([q for s_ in sc for q in P.get(s_, [])]) if any(s_ in P for s_ in sc) else None
            dlo, dhi = boot(md, sorted(P))
            r.update(n_pair=sum(map(len, P.values())), diff=float(np.mean([q for l in P.values() for q in l])), dlo=float(dlo), dhi=float(dhi))
        out.setdefault("eval50", {})[x] = r
        print(f"{NAME[x]:20s} {r['n']:2d}/{len(D50)} decisions  {r['mean']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
              + (f"  minus SFT {r['diff']:+.2f} [{r['dlo']:+.2f}, {r['dhi']:+.2f}] over {r['n_pair']}" if x != "sft" else ""))


# reward model against the rater, one point per rated clip (the RM score is the mean over the arms that produced it)
def rank(v):
    o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(len(v))
    for u in np.unique(v):
        r[v == u] = r[v == u].mean()
    return r


pts = []
for c, s in rated.items():
    k = [rm.get(f"{x}|greedy|{amap[c]['group']}|") for x in amap[c]["arms"] if x in ARMS]
    k = [q for q in k if q is not None]
    if k:
        pts.append((clips[c]["scene_id"], s, float(np.mean(k))))
P = np.array([(p[1], p[2]) for p in pts])
pear = lambda X: float(np.corrcoef(X[:, 0], X[:, 1])[0, 1])
spear = lambda X: float(np.corrcoef(rank(X[:, 0]), rank(X[:, 1]))[0, 1])
byc = {}
for sc, h, r in pts:
    byc.setdefault(sc, []).append((h, r))
cat = lambda sc: np.array([q for s_ in sc for q in byc[s_]])
for lab, f in (("pearson", pear), ("spearman", spear)):
    lo, hi = boot(lambda sc: f(cat(sc)) if len(cat(sc)) > 2 else None, sorted(byc))
    out.setdefault("agreement", {})[lab] = {"r": f(P), "lo": float(lo), "hi": float(hi), "n": len(P)}
    print(f"RM vs {a.rater} {lab} {f(P):.2f} [{lo:.2f}, {hi:.2f}] over {len(P)} clips")
out["agreement"]["mae"] = float(np.mean(np.abs(P[:, 0] - P[:, 1])))
print(f"RM vs {a.rater} mean absolute error {out['agreement']['mae']:.2f}")
json.dump(out, open("paper/figures/human.json", "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
col = {"base": "#bbbbbb", "sft": "#4c78a8", "dpo": "#2a9d8f", "grpo-sft-500": "#d95f02", "grpo-only-500": "#777777", "grpo-kl-500": "#b5179e"}
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.75), gridspec_kw={"width_ratios": [1.9, 1.05, 0.8]})
A = [x for x in ("base", "sft", "dpo", "grpo-only-500", "grpo-sft-500", "grpo-kl-500") if x in out["eval50"]]
SHORT = {"base": "base", "sft": "SFT", "dpo": "DPO", "grpo-only-500": "GRPO\nno SFT", "grpo-sft-500": "GRPO\nfrom SFT", "grpo-kl-500": "GRPO\n+ KL"}
E50 = out["eval50"]
for i, x in enumerate(A):  # the five arms on the fixed decisions, unwalkable = 1
    q = E50[x]
    ax[0].bar(i, q["mean"] - 1, 0.65, bottom=1, color=col[x], lw=0)
    ax[0].errorbar(i, q["mean"], [[q["mean"] - q["lo"]], [q["hi"] - q["mean"]]], color="#333333", lw=0.9, capsize=0)
ax[0].set_xticks(range(len(A))); ax[0].set_xticklabels([SHORT[x] for x in A], fontsize=6.5); ax[0].set_ylim(1, 5)
ax[0].set_ylabel("human rating")
B = [x for x in A if x != "sft"]
for i, x in enumerate(B):  # paired difference from SFT on the same decisions
    q = E50[x]; y = len(B) - 1 - i
    ax[1].errorbar(q["diff"], y, xerr=[[q["diff"] - q["dlo"]], [q["dhi"] - q["diff"]]], fmt="o", color=col[x], ms=4, lw=1.2, capsize=0)
ax[1].axvline(0, color="#999999", lw=0.8, ls=":")
ax[1].set_yticks(range(len(B))); ax[1].set_yticklabels([SHORT[x].replace("\n", " ") for x in B][::-1])
ax[1].set_xlabel("difference from SFT")
jit = rng.uniform(-0.15, 0.15, len(P))
ax[2].scatter(P[:, 1], P[:, 0] + jit, s=3, color="#4c78a8", alpha=0.5, lw=0)
ax[2].plot([1, 5], [1, 5], color="#999999", lw=0.8, ls=":")
ax[2].set_xlabel("reward-model score"); ax[2].set_ylabel("human rating"); ax[2].set_xlim(1, 5); ax[2].set_ylim(0.6, 5.4)
for q in ax:
    q.spines[["top", "right"]].set_visible(False)
plt.tight_layout(pad=0.3, w_pad=1.0); plt.savefig("paper/figures/human.pdf", bbox_inches="tight", pad_inches=0.02); plt.savefig("data/previews/paper-human.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
