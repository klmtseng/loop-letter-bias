"""Scorer for the option-rotation check (PREREG_perm.md). Frozen before rotation results exist.
Usage: python3 -P score_perm.py <eval_validation.jsonl> <perm.jsonl> <repro0.jsonl> [expected_n]
       python3 -P score_perm.py --selftest"""
import sys, json, math, random
from math import comb
CFGS = ["base", "damp_10_14_k2", "damp_6_18_k2"]; DAMP = CFGS[1:]
L = "ABCDE"
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); m = 0
    for r, i in enumerate(order): m = max(m, min(1, ps[i] * (len(ps) - r))); out[i] = m
    return out
def analyse(data, expected_n=None):
    """data: {id: {"gold": orig index, "lp": {cfg: {shift: [5 lp by letter position]}}}}"""
    ids = sorted(data); n = len(ids); ok = True
    if expected_n and n != expected_n: print(f"PREMISE FAIL: n={n} expected {expected_n}"); ok = False
    for q in ids:
        for c in CFGS:
            if sorted(data[q]["lp"][c]) != [0, 1, 2, 3, 4]: print("PREMISE FAIL: missing shifts", q, c); return None
    deb = {c: [] for c in CFGS}; raw = {c: [0] * 5 for c in CFGS}
    for q in ids:
        g = data[q]["gold"]
        for c in CFGS:
            sc = [sum(data[q]["lp"][c][s][(i + s) % 5] for s in range(5)) / 5 for i in range(5)]
            deb[c].append(max(range(5), key=lambda i: sc[i]) == g)
            for s in range(5):
                lp = data[q]["lp"][c][s]; raw[c][s] += max(range(5), key=lambda i: lp[i]) == (g + s) % 5
    print(f"n = {n}")
    print("config           shift0   mean-of-5-shifts   debiased(avg over rotations)")
    for c in CFGS:
        print(f"{c:15s}  {100*raw[c][0]/n:5.1f}%   {100*sum(raw[c])/(5*n):5.1f}%             {100*sum(deb[c])/n:5.1f}%")
    b_acc = 100 * sum(deb["base"]) / n
    print(f"Premise: base debiased acc >= 35%: {'PASS' if b_acc >= 35 else 'FAIL'} ({b_acc:.1f}%)")
    if b_acc < 35: ok = False
    ps, rows = [], []
    for c in DAMP:
        b = sum(1 for x, y in zip(deb["base"], deb[c]) if x and not y); cc = sum(1 for x, y in zip(deb["base"], deb[c]) if y and not x)
        d0 = 100 * (raw[c][0] - raw["base"][0]) / n; d1 = 100 * (cc - b) / n
        se = 100 * math.sqrt((b + cc) - (b - cc) ** 2 / n) / n
        ps.append(mcnemar(b, cc)); rows.append((c, d0, d1, se, b, cc))
    hp = holm(ps); res = {}
    for (c, d0, d1, se, b, cc), p, h in zip(rows, ps, hp):
        v = "HURTS" if (d1 < 0 and h < 0.05) else "IMPROVES" if (d1 > 0 and h < 0.05) else "NO DETECTABLE DIFFERENCE"
        if v != "HURTS": k = "ORIGINAL DROP MAINLY MEASUREMENT ARTIFACT"
        elif d1 <= 0.5 * d0: k = "DAMAGE MAINLY REAL"          # d0,d1 negative: debiased drop at least half the original
        else: k = "PARTLY ARTIFACT, PARTLY REAL"
        res[c] = (v, k)
        print(f" {c:14s} shift0 diff {d0:+.1f}pp  debiased diff {d1:+.1f}pp  95% CI [{d1-1.96*se:+.1f}, {d1+1.96*se:+.1f}]  "
              f"base-only {b} cfg-only {cc}  p {p:.3e}  Holm {h:.3e} -> {v}; {k}")
    if not ok: print("OVERALL: INCONCLUSIVE (premise failed)"); return None
    print("OVERALL: " + "; ".join(f"{c}: {res[c][1]}" for c in DAMP))
    return res
def selftest():
    random.seed(1); fails = 0
    def make(bias, signal, n=600):
        d = {}
        for q in range(n):
            g = random.randrange(5); d[q] = {"gold": g, "lp": {c: {} for c in CFGS}}
            for c in CFGS:
                bb, sg = (0, 3.0) if c == "base" else (bias, signal)
                for s in range(5):
                    lp = [random.gauss(0, 1) for _ in range(5)]; lp[0] += bb; lp[(g + s) % 5] += sg
                    d[q]["lp"][c][s] = lp
        return d
    print("# NC1: damped = pure letter-A bias, content signal intact -> must NOT be DAMAGE MAINLY REAL")
    r = analyse(make(bias=6.0, signal=3.0)); fails += r is None or any(v[1] == "DAMAGE MAINLY REAL" for v in r.values())
    print("# NC2: damped = content signal destroyed, no bias -> must be DAMAGE MAINLY REAL")
    r = analyse(make(bias=0.0, signal=0.3)); fails += r is None or any(v[1] != "DAMAGE MAINLY REAL" for v in r.values())
    print("# NC3: missing shift -> must refuse")
    d = make(0, 3.0, 50); del d[0]["lp"]["base"][3]; fails += analyse(d) is not None
    print("SELFTEST", "PASS" if fails == 0 else f"FAIL ({fails})"); sys.exit(1 if fails else 0)
if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest()
    ev, pm, rp = sys.argv[1:4]; exp = int(sys.argv[4]) if len(sys.argv) > 4 else None
    data = {}
    for line in open(ev):
        j = json.loads(line); data[j["id"]] = {"gold": L.index(j["gold"]), "lp": {c: {0: j["cfg"][c]["lp"]} for c in CFGS}}
    for line in open(pm):
        j = json.loads(line); assert (j["gold_pos"] - j["shift"]) % 5 == data[j["id"]]["gold"]
        for c in CFGS: data[j["id"]]["lp"][c][j["shift"]] = j["cfg"][c]["lp"]
    nr, md = 0, 0.0
    for line in open(rp):
        j = json.loads(line); assert j["shift"] == 0; nr += 1
        for c in CFGS: md = max(md, max(abs(x - y) for x, y in zip(j["cfg"][c]["lp"], data[j["id"]]["lp"][c][0])))
    rep_ok = nr >= 20 and md < 1e-3
    print(f"Premise: shift-0 rerun reproduces stored run ({nr} questions, max |lp diff| {md:.1e}): {'PASS' if rep_ok else 'FAIL'}")
    r = analyse(data, exp)
    if not rep_ok: print("OVERALL OVERRIDE: INCONCLUSIVE (reproduction premise failed)")
