"""Accuracy per rotation and by letter position of the correct answer (descriptive, post hoc, not pre-registered).
A prediction is the argmax of the stored log-probs over the five letters, one forward pass, no combining.
Usage: python3 -P position_breakdown.py eval_validation.jsonl perm.jsonl"""
import sys, json
L = "ABCDE"
C = ["base", "damp_10_14_k2", "damp_6_18_k2"]
rows = []  # (config, shift, position of correct answer, predicted position)
for line in open(sys.argv[1]):
    j = json.loads(line)
    for c in C:
        lp = j["cfg"][c]["lp"]
        rows.append((c, 0, L.index(j["gold"]), max(range(5), key=lambda i: lp[i])))
for line in open(sys.argv[2]):
    j = json.loads(line)
    for c in C:
        lp = j["cfg"][c]["lp"]
        rows.append((c, j["shift"], j["gold_pos"], max(range(5), key=lambda i: lp[i])))
def acc(r): return 100 * sum(g == p for _, _, g, p in r) / len(r)
print("accuracy per single rotation (shift 0 1 2 3 4 | mean)")
for c in C:
    a = [acc([x for x in rows if x[0] == c and x[1] == s]) for s in range(5)]
    print(f" {c:15s} " + " ".join(f"{v:5.1f}" for v in a) + f" | {sum(a)/5:5.1f}")
print("accuracy by letter the correct answer sits under (A B C D E), five rotations pooled, 1221 questions per letter")
for c in C:
    print(f" {c:15s} " + " ".join(f"{acc([x for x in rows if x[0] == c and x[2] == g]):5.1f}" for g in range(5)))
print("share of answers given to each letter (A B C D E), five rotations pooled, 6105 answers per config")
for c in C:
    r = [x for x in rows if x[0] == c]
    print(f" {c:15s} " + " ".join(f"{100*sum(x[3] == i for x in r)/len(r):5.1f}" for i in range(5)))
