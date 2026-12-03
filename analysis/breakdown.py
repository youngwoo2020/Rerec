"""Head/tail breakdown and paired comparison from saved per-user test ranks.

Every finished run_experiments.py run leaves results/.../<TAG>/seed<N>_ranks.npz.
This script reads them and prints, per configuration (mean over seeds):

  * Overall HR@10 / NDCG@10
  * Tail / Head items, two definitions
      - "pop<ts": target popularity < --ts_item (what the training log reports)
      - "20/80" : head = top 20% of items by popularity, tail = the other 80%
                  (the split the paper text describes)
  * Tail / Head users: sequence length < --ts_user, and top 20% longest users
  * Target-item popularity buckets (quintiles of the test targets)
  * Review-evidence buckets of the target item: 0 / 1-2 / 3-9 / 10+ training
    interactions. In Amazon every interaction carries a review, so with
    --pop_source train (saved in the npz) this is the number of usable reviews,
    the grouping hypothesis H3 of the ART design is tested on.

With --base, every other configuration is compared with it per user
(NDCG@10 averaged over the seeds), with a bootstrap 95% CI of the difference
and a two-sided paired sign-flip permutation p-value.

    python analysis/breakdown.py results/beauty/causal/llmesr_sasrec/s \
        results/beauty/causal/llmesr_sasrec/s_s4 --base results/beauty/causal/llmesr_sasrec/s

Only numpy is needed.
"""
import argparse, glob, os
import numpy as np


def load(cfg_dir):
    runs = []
    for p in sorted(glob.glob(os.path.join(cfg_dir, "seed*_ranks.npz"))):
        z = np.load(p)
        runs.append({k: z[k] for k in z.files})
    if not runs:
        raise SystemExit(f"no seed*_ranks.npz in {cfg_dir}")
    return runs


K = 10


def per_user(rank, k=None):
    k = k or K
    hit = (rank < k).astype(float)
    ndcg = np.where(rank < k, 1.0 / np.log2(rank + 2.0), 0.0)
    return hit, ndcg


def groups(run, ts_item, ts_user):
    pop, tgt, L = run["item_pop"], run["target"].astype(int), run["seq_len"]
    tp = pop[tgt]
    items_pop = np.sort(pop[1:][pop[1:] > 0])[::-1]
    head_cut = items_pop[max(0, int(0.2 * len(items_pop)) - 1)]   # pop of the 20%-th item
    user_cut = np.sort(L)[::-1][max(0, int(0.2 * len(L)) - 1)]
    q = np.quantile(tp, [0.2, 0.4, 0.6, 0.8])
    g = {
        "overall": np.ones_like(tp, dtype=bool),
        f"tail item (pop<{ts_item})": tp < ts_item,
        f"head item (pop>={ts_item})": tp >= ts_item,
        "tail item (bottom 80%)": tp < head_cut,
        "head item (top 20%)": tp >= head_cut,
        f"tail user (len<{ts_user})": L < ts_user,
        "head user (top 20% len)": L >= user_cut,
    }
    for lo, hi, name in [(0, 0, "0"), (1, 2, "1-2"), (3, 9, "3-9"), (10, np.inf, "10+")]:
        g[f"evidence {name}"] = (tp >= lo) & (tp <= hi)
    edges = [-np.inf, *np.unique(q), np.inf]      # popularity ties can merge buckets
    for i in range(len(edges) - 1):
        g[f"target pop Q{i+1} ({edges[i]:.0f},{edges[i+1]:.0f}]"] = (tp > edges[i]) & (tp <= edges[i + 1])
    return g


def table(name, runs, ts_item, ts_user):
    print(f"\n### {name}  ({len(runs)} seeds, {len(runs[0]['rank'])} test users)")
    g0 = groups(runs[0], ts_item, ts_user)
    print(f"{'group':38s} {'n':>8s} {'share':>6s} {'HR@'+str(K):>16s} {'NDCG@'+str(K):>16s}")
    for gname in g0:
        hs, ns = [], []
        for r in runs:
            m = groups(r, ts_item, ts_user)[gname]
            h, n = per_user(r["rank"])
            hs.append(h[m].mean() if m.any() else np.nan)
            ns.append(n[m].mean() if m.any() else np.nan)
        cnt = int(g0[gname].sum())
        print(f"{gname:38s} {cnt:8d} {cnt/len(g0[gname]):6.1%} "
              f"{np.nanmean(hs):.4f}±{np.nanstd(hs):.4f} {np.nanmean(ns):.4f}±{np.nanstd(ns):.4f}")


def compare(name, runs, base_runs, ts_item, ts_user, n_boot=2000, seed=0):
    a = np.mean([per_user(r["rank"])[1] for r in runs], axis=0)
    b = np.mean([per_user(r["rank"])[1] for r in base_runs], axis=0)
    if a.shape != b.shape:
        print(f"[skip] {name}: different test users ({a.shape} vs {b.shape})"); return
    rng = np.random.default_rng(seed)
    print(f"\n### {name} minus base: NDCG@{K} per user, mean over seeds")
    for gname, m in groups(base_runs[0], ts_item, ts_user).items():
        if gname.startswith("target pop"):
            continue
        d = (a - b)[m]
        if len(d) == 0:
            continue
        boot = rng.choice(d, (n_boot, len(d))).mean(1) if len(d) < 200000 else \
            np.array([rng.choice(d, len(d)).mean() for _ in range(300)])
        flips = rng.choice([-1.0, 1.0], (1000, len(d))) if len(d) < 100000 else None
        if flips is not None:
            null = (flips * d).mean(1)
            p = (np.abs(null) >= abs(d.mean())).mean()
            p_txt = f"p={max(p, 1/1000):.3f}" if p > 0 else "p<0.001"
        else:
            p_txt = "p=n/a (too many users)"
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{gname:38s} diff {d.mean():+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]  {p_txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="config folders that hold seed*_ranks.npz")
    ap.add_argument("--base", help="config folder to compare the others against")
    ap.add_argument("--ts_item", type=int, default=4)
    ap.add_argument("--ts_user", type=int, default=9)
    ap.add_argument("--k", type=int, default=10, help="cut-off for HR/NDCG (use 20 too with --full_rank runs)")
    a = ap.parse_args()
    global K
    K = a.k
    loaded = {d: load(d) for d in a.dirs}
    for d, runs in loaded.items():
        table(d, runs, a.ts_item, a.ts_user)
    if a.base:
        base = loaded.get(a.base) or load(a.base)
        for d, runs in loaded.items():
            if os.path.normpath(d) != os.path.normpath(a.base):
                compare(d, runs, base, a.ts_item, a.ts_user)


if __name__ == "__main__":
    main()
