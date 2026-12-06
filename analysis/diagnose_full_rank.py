"""Sanity numbers for full-ranking evaluation on a leave-one-out split (CPU, ~1 min).

Uses the same split as generators/generator.py (train = all but last 2, valid = 2nd last,
test = last; users with < 3 items are not evaluated) and the same full-ranking rule as
--full_rank (target vs ALL items, ties in the target's favour, history NOT removed unless
noted). Prints:

  * dataset size and how many optimizer steps one epoch is
  * how often the target is cold (0 or 1-2 training interactions) - an ID-only model cannot
    rank a cold item, its embedding only ever receives negative gradients
  * how often the target is already in the input sequence (repeat purchase)
  * HR@10 / NDCG@10 of simple non-learned rankers under full ranking:
      pop          most popular training items
      pop-unseen   same, history removed (what --mask_seen does)
      item-kNN     items that followed the last input item in training sequences, then pop
  If SASRec's full-ranking HR@10 is close to "pop", the model has learned nothing beyond
  popularity yet; if even item-kNN is near 0.01, the dataset itself is that hard.

    python analysis/diagnose_full_rank.py --dataset beauty [--inter_file inter] [--batch 512]
"""
import argparse
from collections import Counter, defaultdict

import numpy as np


def load(path):
    U = defaultdict(list)
    with open(path) as f:
        for line in f:
            u, i = line.split()
            U[int(u)].append(int(i))
    return U


def metrics(ranks, k=10):
    r = np.asarray(ranks)
    hit = r < k
    return hit.mean(), (hit / np.log2(r + 2)).mean()


def rank_of(target, ordered, k_max=50):
    """0-based position of target in an ordered candidate list (k_max if absent)."""
    for n, i in enumerate(ordered[:k_max]):
        if i == target:
            return n
    return k_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beauty")
    ap.add_argument("--inter_file", default="inter")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()

    U = load(f"data/{a.dataset}/handled/{a.inter_file}.txt")
    n_items = max(max(s) for s in U.values())
    lens = np.array([len(s) for s in U.values()])
    print(f"users {len(U)}  items {n_items}  interactions {lens.sum()}  "
          f"seq len mean {lens.mean():.2f} median {np.median(lens):.0f}")
    print(f"steps per epoch at batch {a.batch}: {int(np.ceil(len(U) / a.batch))}")

    train = {u: (s[:-2] if len(s) >= 3 else s) for u, s in U.items()}
    pop = Counter(i for s in train.values() for i in s)
    print(f"items with 0 training interactions: {n_items - len(pop)} "
          f"({(n_items - len(pop)) / n_items:.1%})")

    follow = defaultdict(Counter)
    for s in train.values():
        for x, y in zip(s, s[1:]):
            follow[x][y] += 1
    top_pop = [i for i, _ in pop.most_common(300)]

    for split, cut in (("valid", 2), ("test", 1)):
        rows = [(s[:-cut], s[-cut]) for s in U.values() if len(s) >= 3]
        tc = np.array([pop.get(t, 0) for _, t in rows])
        rep = np.mean([t in set(h) for h, t in rows])
        r_pop, r_unseen, r_knn = [], [], []
        for hist, t in rows:
            r_pop.append(rank_of(t, top_pop))
            hs = set(hist)
            r_unseen.append(rank_of(t, [i for i in top_pop if i not in hs]))
            cand = [i for i, _ in follow[hist[-1]].most_common(50)]
            seen = set(cand)
            cand += [i for i in top_pop if i not in seen]
            r_knn.append(rank_of(t, cand))
        print(f"\n[{split}] users {len(rows)}")
        print(f"  target training count = 0: {np.mean(tc == 0):.1%}   1-2: {np.mean((tc >= 1) & (tc <= 2)):.1%}   "
              f"3-9: {np.mean((tc >= 3) & (tc <= 9)):.1%}   >=10: {np.mean(tc >= 10):.1%}")
        print(f"  target already in input sequence: {rep:.1%}")
        for name, r in (("pop", r_pop), ("pop-unseen", r_unseen), ("item-kNN", r_knn)):
            hr, nd = metrics(r)
            print(f"  {name:<11} HR@10 {hr:.4f}  NDCG@10 {nd:.4f}")


if __name__ == "__main__":
    main()
