"""Scoring for PREREG.md. Usage: python3 -P score.py <results.jsonl> [expected_n]"""
import sys, json, math
from math import comb
rows = [json.loads(l) for l in open(sys.argv[1])]
n = len(rows); exp = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert len({r["id"] for r in rows}) == n, "duplicate ids"
if exp is not None: assert n == exp, f"n={n} expected {exp}"
cfgs = list(rows[0]["cfg"]); G = "ABCDE"
def ok(r, c): return r["cfg"][c]["pred"] == r["gold"]
def acc(c): return sum(ok(r, c) for r in rows) / n
def mcnemar(c):
    b = sum(ok(r, "base") and not ok(r, c) for r in rows)   # base right, cfg wrong
    d = sum(ok(r, c) and not ok(r, "base") for r in rows)   # cfg right, base wrong
    m = b + d
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(0, min(b, d) + 1)) / 2**m)
    diff = (d - b) / n
    se = math.sqrt(max(b + d - (d - b) ** 2 / n, 0)) / n
    return b, d, p, diff, (diff - 1.96 * se, diff + 1.96 * se)
print(f"n = {n}")
print(f"{'config':16s} acc     mean_lp_gold  pred!=base")
for c in cfgs:
    lp = sum(r["cfg"][c]["lp"][G.index(r["gold"])] for r in rows) / n
    df = sum(r["cfg"][c]["pred"] != r["cfg"]["base"]["pred"] for r in rows)
    print(f"{c:16s} {acc(c)*100:5.1f}%  {lp:8.3f}      {df} ({df/n*100:.1f}%)")
print("\nPremise checks")
p1 = acc("base") >= 0.35
sk = sum(r["cfg"]["skip_10_14"]["pred"] != r["cfg"]["base"]["pred"] for r in rows) / n
p2 = sk >= 0.05 and acc("skip_10_14") < acc("base")
print(f" 1 base acc >= 35%: {'PASS' if p1 else 'FAIL'} ({acc('base')*100:.1f}%)")
print(f" 2 skip control differs >=5% and is worse: {'PASS' if p2 else 'FAIL'} ({sk*100:.1f}% differ, acc {acc('skip_10_14')*100:.1f}%)")
damp = [c for c in cfgs if c.startswith("damp")]
res = {c: mcnemar(c) for c in damp}
order = sorted(damp, key=lambda c: res[c][2]); holm = {}; run = 0.0
for i, c in enumerate(order):
    run = max(run, min(1.0, (len(damp) - i) * res[c][2])); holm[c] = run
print("\nDamped vs base (paired exact McNemar, Holm over %d)" % len(damp))
any_imp = False
for c in damp:
    b, d, p, diff, ci = res[c]
    if not (p1 and p2): v = "INCONCLUSIVE"
    elif holm[c] < 0.05 and diff > 0: v = "IMPROVES"; any_imp = True
    elif holm[c] < 0.05 and diff < 0: v = "HURTS"
    else: v = "NO DETECTABLE DIFFERENCE"
    print(f" {c:14s} diff {diff*100:+.1f}pp  95% CI [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]  base-only-right {b}  cfg-only-right {d}  p {p:.4g}  Holm {holm[c]:.4g}  -> {v}")
for c in [c for c in cfgs if c.startswith(("rep", "skip"))]:
    b, d, p, diff, ci = mcnemar(c)
    print(f" (descriptive) {c:14s} diff {diff*100:+.1f}pp  p {p:.4g}")
print("\nOVERALL:", "INCONCLUSIVE (premise failed)" if not (p1 and p2) else
      ("at least one damped config IMPROVES" if any_imp else "no damped config improves accuracy -> training-free route not supported on this model"))
