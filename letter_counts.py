"""Letter histograms and non-letter top-1 counts quoted in the README (descriptive, not pre-registered).
Usage: python3 -P letter_counts.py eval_validation.jsonl perm.jsonl"""
import sys, json
from collections import Counter
L = "ABCDE"
orig, top1 = {}, Counter()
n = 0
for line in open(sys.argv[1]):
    j = json.loads(line); n += 1
    for c, v in j["cfg"].items():
        orig.setdefault(c, Counter())[v["pred"]] += 1
        if not v["top1_is_letter"]: top1[c] += 1
print(f"original order, n = {n}: letter chosen (A B C D E) | top-1 token not a letter")
for c in orig: print(f" {c:15s} " + " ".join(f"{orig[c][x]:5d}" for x in L) + f" | {top1[c]:5d}")
rot, m = {}, 0
for line in open(sys.argv[2]):
    j = json.loads(line); m += 1
    for c, v in j["cfg"].items():
        rot.setdefault(c, Counter())[L[max(range(5), key=lambda i: v["lp"][i])]] += 1
print(f"shifts 1-4, {m} answers per config: letter chosen (A B C D E)")
for c in rot: print(f" {c:15s} " + " ".join(f"{rot[c][x]:5d}" for x in L))
