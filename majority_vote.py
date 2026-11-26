"""Post-hoc sensitivity check (NOT pre-registered): majority-vote debiasing over the 5 option rotations.
Each rotation picks one option content (argmax over letter positions); the content with most votes wins;
ties are broken by higher mean log-prob across rotations.
Usage: python3 -P majority_vote.py eval_validation.jsonl perm.jsonl"""
import sys, json
from math import comb
CFGS = ["base", "damp_10_14_k2", "damp_6_18_k2"]; L = "ABCDE"
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
data = {}
for line in open(sys.argv[1]):
    j = json.loads(line); data[j["id"]] = {"gold": L.index(j["gold"]), "lp": {c: {0: j["cfg"][c]["lp"]} for c in CFGS}}
for line in open(sys.argv[2]):
    j = json.loads(line)
    for c in CFGS: data[j["id"]]["lp"][c][j["shift"]] = j["cfg"][c]["lp"]
ids = sorted(data); n = len(ids); ok = {c: [] for c in CFGS}
for q in ids:
    g = data[q]["gold"]
    for c in CFGS:
        lp = data[q]["lp"][c]; assert sorted(lp) == [0, 1, 2, 3, 4]
        votes = [0] * 5
        for s in range(5): votes[(max(range(5), key=lambda p: lp[s][p]) - s) % 5] += 1
        mean = [sum(lp[s][(i + s) % 5] for s in range(5)) / 5 for i in range(5)]
        ok[c].append(max(range(5), key=lambda i: (votes[i], mean[i])) == g)
print(f"n = {n}")
for c in CFGS:
    line = f"{c:15s} majority-vote acc {100*sum(ok[c])/n:6.2f}%"
    if c != "base":
        b = sum(1 for x, y in zip(ok["base"], ok[c]) if x and not y); cc = sum(1 for x, y in zip(ok["base"], ok[c]) if y and not x)
        line += f"  diff {100*(cc-b)/n:+.1f}pp  base-only {b} cfg-only {cc}  McNemar p {mcnemar(b, cc):.4f}"
    print(line)
