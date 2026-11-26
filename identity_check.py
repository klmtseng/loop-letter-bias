import os, sys; os.environ["HF_HUB_OFFLINE"]="1"
assert os.environ.get("MKL_ENABLE_INSTRUCTIONS") == "AVX"
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(2)
MID="Qwen/Qwen2.5-0.5B-Instruct"; tok=AutoTokenizer.from_pretrained(MID)
m=AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).eval(); base=list(m.model.layers)
class Damped(nn.Module):
    def __init__(s, layers, K): super().__init__(); s.layers=nn.ModuleList(layers); s.K=K
    def forward(s, h, **kw):
        for _ in range(s.K):
            o=h
            for l in s.layers: o=l(o, **kw)
            h=h+(o-h)/s.K
        return h
ids=tok("The quick brown fox jumps over the lazy dog because it wanted to", return_tensors="pt").input_ids
def run(mods):
    m.model.layers=nn.ModuleList(mods); m.config.num_hidden_layers=len(mods); m.config.layer_types=["full_attention"]*len(mods)
    with torch.no_grad(): return m(ids, use_cache=False).logits[0,-1]
b=run(base); d1=run(base[:10]+[Damped(base[10:14],1)]+base[14:]); d2=run(base[:10]+[Damped(base[10:14],2)]+base[14:]); b2=run(base)
print("K=1 vs base max abs diff", float((b-d1).abs().max()))
print("base rerun max abs diff", float((b-b2).abs().max()))
print("K=2 vs base max abs diff", float((b-d2).abs().max()), "logit range", float(b.max()-b.min()))
