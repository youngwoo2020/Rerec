"""Measure review leakage into item text.

For every user, the last interaction is the test target (leave-one-out).
A test case "leaks" if any representative sentence of the test item was taken
from that user's own test review. Run it on the CIKM data (leaky) and on the
data rebuilt with EXCLUDE_LAST_N=2 (should be ~0%).

Usage (from the repo root, e.g. in Colab):
    python check_leakage.py --dir data/beauty/handled
"""
import argparse
import json
import os
import re
import unicodedata
from collections import Counter


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "")
    return re.sub(r"\s+", " ", t).strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with inter_seq.txt, review_seq.txt, items2rep_sentences.json")
    ap.add_argument("--min_chars", type=int, default=20, help="ignore very short rep sentences")
    ap.add_argument("--head_ratio", type=float, default=0.2, help="top fraction of items (by train count) treated as head")
    args = ap.parse_args()

    seqs = {}
    with open(os.path.join(args.dir, "inter_seq.txt")) as f:
        for line in f:
            parts = line.rstrip().split(" ")
            seqs[parts[0]] = parts[1:]

    reviews = {}
    with open(os.path.join(args.dir, "review_seq.txt"), encoding="utf-8") as f:
        for line in f:
            user, _, rest = line.rstrip("\n").partition(" ")
            reviews[user] = rest.split("[#^#]") if rest else []

    reps = json.load(open(os.path.join(args.dir, "items2rep_sentences.json"), encoding="utf-8"))
    reps = {str(k): [norm(s) for s in v if len(s.strip()) >= args.min_chars] for k, v in reps.items()}

    # item popularity on the training part only (all but last 2)
    pop = Counter()
    for items in seqs.values():
        pop.update(items[:-2] if len(items) >= 3 else items)
    ranked = [i for i, _ in pop.most_common()]
    head = set(ranked[: int(len(ranked) * args.head_ratio)])

    stats = {"all": [0, 0], "head": [0, 0], "tail": [0, 0]}
    n_checked = 0
    for user, items in seqs.items():
        if len(items) < 3 or user not in reviews or len(reviews[user]) != len(items):
            continue
        n_checked += 1
        test_item, test_review = items[-1], norm(reviews[user][-1])
        leaked = any(s and s in test_review for s in reps.get(test_item, []))
        group = "head" if test_item in head else "tail"
        for g in ("all", group):
            stats[g][0] += leaked
            stats[g][1] += 1

    print(f"checked users: {n_checked:,}")
    for g, (leak, tot) in stats.items():
        pct = 100.0 * leak / tot if tot else 0.0
        print(f"{g:>4}: {leak:,}/{tot:,} test cases leak ({pct:.2f}%)")


if __name__ == "__main__":
    main()
