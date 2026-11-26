"""Option-rotation check for acc_eval.py (see PREREG_perm.md). Same model, prompt and configs code.
Usage: MKL_ENABLE_INSTRUCTIONS=AVX python3 -P acc_perm.py <parquet> <out.jsonl> <shifts e.g. 1,2,3,4> [limit]
Shift s puts the option originally at index i into letter position (i+s)%5.
Resumable: (id, shift) pairs already in out.jsonl are skipped. One JSON line per (question, shift).
lp is indexed by LETTER POSITION; gold_pos is the letter position of the correct option."""
import os, sys, json, time
assert os.environ.get("MKL_ENABLE_INSTRUCTIONS") == "AVX"
os.environ["HF_HUB_OFFLINE"] = "1"
import torch, torch.nn as nn, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.manual_seed(0); torch.set_num_threads(2)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
src, out = sys.argv[1], sys.argv[2]
SHIFTS = [int(x) for x in sys.argv[3].split(",")]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).eval()
base = list(model.model.layers); L = len(base)
COUNT = [0]
for l in base: l.register_forward_hook(lambda *a: COUNT.__setitem__(0, COUNT[0] + 1))
class Damped(nn.Module):
    def __init__(self, layers, K): super().__init__(); self.layers = nn.ModuleList(layers); self.K = K
    def forward(self, h, **kw):
        for _ in range(self.K):
            o = h
            for l in self.layers: o = l(o, **kw)
            h = h + (o - h) / self.K
        return h
def build(kind, a=0, b=0, k=1):
    if kind == "base": return base, L
    if kind == "rep":  return base[:a] + base[a:b]*k + base[b:], L + (b-a)*(k-1)
    if kind == "skip": return base[:a] + base[b:], L - (b-a)
    if kind == "damp": return base[:a] + [Damped(base[a:b], k)] + base[b:], L + (b-a)*(k-1)
CONFIGS = {"base": ("base", {}),
           "damp_10_14_k2": ("damp", dict(a=10, b=14, k=2)),
           "damp_6_18_k2":  ("damp", dict(a=6, b=18, k=2))}
LETTERS = ["A", "B", "C", "D", "E"]
LID = []
for x in LETTERS:
    ids = tok.encode(x, add_special_tokens=False); assert len(ids) == 1, (x, ids); LID.append(ids[0])
def prompt(q, texts):
    body = q.strip() + "\n" + "\n".join(f"{l}. {t}" for l, t in zip(LETTERS, texts)) + \
           "\nAnswer with the letter of the correct option only."
    return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
df = pd.read_parquet(src)
if limit: df = df.iloc[:limit]
done = set()
if os.path.exists(out):
    for line in open(out): j = json.loads(line); done.add((j["id"], j["shift"]))
f = open(out, "a"); t_all = time.time(); n = 0
for _, r in df.iterrows():
  for s in SHIFTS:
    if (r["id"], s) in done: continue
    assert list(r["choices"]["label"]) == LETTERS
    orig = list(r["choices"]["text"]); texts = [None] * 5
    for i in range(5): texts[(i + s) % 5] = orig[i]
    g = (LETTERS.index(r["answerKey"]) + s) % 5
    ids = tok(prompt(r["question"], texts), return_tensors="pt").input_ids
    row = {"id": r["id"], "shift": s, "gold_pos": g, "ntok": int(ids.shape[1]), "cfg": {}}
    for name, (kind, kw) in CONFIGS.items():
        mods, expect = build(kind, **kw)
        model.model.layers = nn.ModuleList(mods)
        model.config.num_hidden_layers = len(mods); model.config.layer_types = ["full_attention"] * len(mods)
        COUNT[0] = 0; t0 = time.time()
        with torch.no_grad(): lg = model(ids, use_cache=False).logits[0, -1]
        assert COUNT[0] == expect, (name, COUNT[0], expect)
        lp = torch.log_softmax(lg[LID].double(), -1).tolist()
        row["cfg"][name] = {"lp": [round(x, 4) for x in lp], "sec": round(time.time() - t0, 2)}
    f.write(json.dumps(row) + "\n"); f.flush(); n += 1
    if n % 100 == 0: print(n, round(time.time() - t_all), flush=True)
print("DONE", n, round(time.time() - t_all), flush=True)
