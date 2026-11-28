"""Train the 27B reward model on Scholar's Spark (GB10) nodes, data parallel under torchrun; launch with spark_rm.sh.

ARM picks the input: "full" trains on every instruction with the speed graph beside every clip
(scripts/render_side_graph.py); "side", "trace", "color" and "ratio" are the speed-instruction-only input tests.
    python scripts/spark_rm.py ARM OUT [reward_model train args...]"""
import faulthandler, json, os, sys
faulthandler.dump_traceback_later(120, repeat=True)
# ranks reach the first collective up to ~30 s apart after a restart; NCCL's default ~3 s of connect retries fails
os.environ.setdefault("NCCL_SOCKET_RETRY_CNT", "600")
os.environ.setdefault("NCCL_SOCKET_RETRY_SLEEP_MSEC", "500")
if os.environ.get("NO_FLA"):  # debug: the plain PyTorch linear attention instead of the fla Triton kernels
    sys.modules["fla"] = None
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nuance import reward_model as rm
import transformers.core_model_loading as cml

# On the GB10, copying to the GPU straight from a memory-mapped safetensors file takes ~30 s per tensor; from a
# plain in-memory copy it takes milliseconds. Clone each tensor out of the mmap before transformers moves it.
_copy = cml._materialize_copy
cml._materialize_copy = lambda tensor, device=None, dtype=None: _copy(tensor[...].clone(), device, dtype)

D = "/scratch/scholar/manors/nuance/data"
SEP = " || "
arm, out, *rest = sys.argv[1:]
S = json.load(open(f"{D}/speed_set.json"))
speed = set(S["instructions"])
split0, examples0, messages0 = rm.split, rm.examples, rm.messages


def examples(ratings, clips):
    res = []
    for e in examples0(ratings, clips):
        if arm == "full":  # every instruction, the speed graph beside every clip
            e["video"] = e["video"].replace("/videos/", "/videos_side/")
        if arm in ("trace", "color", "side") and e["clip_id"] in S["clips"]:
            e["video"] = f"{D}/ctx-rate-02/videos_{arm}/{e['clip_id']}.mp4"
        if arm == "ratio" and e["clip_id"] in S["clips"]:
            s0, s1 = S["clips"][e["clip_id"]]
            e["instruction"] += SEP + f"{s1 / s0:.2f}"
        res.append(e)
    return res


def split(exs, *a):
    if arm == "full":  # ctx-rate-02 keeps its split, so adapters trained on it never see val or test; later batches split apart
        old = [e for e in exs if "/ctx-rate-02/" in e["video"]]
        new = [e for e in exs if "/ctx-rate-02/" not in e["video"]]
        return tuple(x + y for x, y in zip(split0(old, *a), split0(new, *a)))
    return tuple([e for e in s if e["instruction"].split(SEP)[0] in speed] for s in split0(exs, *a))


def messages(instruction):
    ins, *r = instruction.split(SEP)
    m = messages0(ins)
    t = m[0]["content"][1]["text"]
    if arm == "trace":
        t = t.replace(" How well", " The box at the bottom left plots Spot's speed over time, in the same colors. How well")
    if arm == "color":
        t = t.replace("magenta after it.", "after it colored by Spot's speed, from blue (slow) to red (fast).")
    if arm in ("side", "full"):
        t = t.replace(" How well", " The panel on the left plots Spot's speed over time, in the same colors. How well")
    if arm == "ratio":
        t = t.replace(" How well", f" Spot's speed after the decision is {r[0]}x its speed before. How well")
    m[0]["content"][1]["text"] = t
    return m


rm.examples, rm.split, rm.messages = examples, split, messages
rm.train(["--ratings", f"{D}/ratings.db", "--batches", f"{D}/ctx-rate-02", "--out", out, "--keep-epochs", "--lazy-frames", "--save-steps", "10", "--max-frames", "128", "--gpu-mem-gb", "90",
          "--batch-size", "1"] + (["--frame-w", "512", "--frame-h", "192"] if arm in ("side", "full") else []) + rest)
