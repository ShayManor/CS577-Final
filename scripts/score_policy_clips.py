"""Score test-set policy clips with the reward model, as GRPO's SimReward does (speed graph beside the clip).

    python scripts/score_policy_clips.py ROOT OUT --rm ADAPTER [--rm-merged DIR] [--rm-4bit] [--shard K/N]
ROOT holds <arm>.jsonl (test_sample.py: decision, instruction) and <arm>/results.jsonl (greedy rollouts), and
optionally samples/<arm>/results.jsonl (sample_rollout.py). One line per scored clip goes to OUT (resumable).
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--rm", required=True)
ap.add_argument("--rm-merged", default=None)
ap.add_argument("--rm-4bit", action="store_true")
ap.add_argument("--shard", default="0/1")
a = ap.parse_args()
root = Path(a.root)
k, n = map(int, a.shard.split("/"))

items = []  # (key, video, v0, achieved speed, instruction)
for f in sorted(root.glob("*.jsonl")):
    arm = f.stem
    meta = {q["group"]: q for q in map(json.loads, open(f))}
    for kind, res in (("greedy", root / arm / "results.jsonl"), ("sample", root / "samples" / arm / "results.jsonl")):
        if not res.exists():
            continue
        for r in map(json.loads, open(res)):
            if r["video"] is None:
                continue
            q = meta[r["group"]]
            key = f"{arm}|{kind}|{r['group']}|{r.get('sample', '')}"
            v = Path(r["video"]).parts  # data/policy-test-nothink/<arm>/... or /mnt/data/nuance/policy-samples/<arm>/...
            v = root.joinpath(*v[2:]) if kind == "greedy" else root.joinpath("samples", *v[5:])
            items.append((key, str(v), json.loads(q["decision"])["v0"], r["achieved_speed"], q["instruction"]))
items = sorted(items)[k::n]
done = {json.loads(l)["key"] for l in open(a.out)} if Path(a.out).exists() else set()
items = [t for t in items if t[0] not in done]
print(f"{len(items)} clips to score", flush=True)

from nuance import reward_model
from scripts.render_side_graph import render
messages0 = reward_model.messages


def messages(instruction):  # the prompt the reward model was trained with (as train_policy.grpo --rm-side)
    m = messages0(instruction)
    m[0]["content"][1]["text"] = m[0]["content"][1]["text"].replace(
        " How well", " The panel on the left plots Spot's speed over time, in the same colors. How well")
    return m


reward_model.messages = messages
rm = reward_model.RewardModel(adapter=a.rm, load_4bit=a.rm_4bit, merged=a.rm_merged)
with open(a.out, "a") as fo:
    for i in range(0, len(items), 4):
        batch = items[i:i + 4]
        vids = []
        for key, v, v0, v1, _ in batch:
            s = v.replace("_small.mp4", "_side.mp4")
            if not Path(s).exists():
                render(v, s, v0, v1)
            vids.append(s)
        for (key, *_rest), sc in zip(batch, rm.score(vids, [t[4] for t in batch], batch_size=4)):
            fo.write(json.dumps({"key": key, "score": float(sc)}) + "\n")
        fo.flush()
        print(f"{i + len(batch)}/{len(items)}", flush=True)
