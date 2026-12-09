"""Paper-style table (LLM-ESR Table 1 columns) for the upstream reproduction,
non-causal (original code) vs causal (fixed), next to the numbers in the paper.

    python repro/summarize.py                     # all datasets found
    python repro/summarize.py --datasets fashion  # one dataset
    python repro/summarize.py --csv results/repro_table.csv

Reads results/<ds>/<RUN>/<model>/ada/seed*_ranks.npz written by
run_experiments.py. Group definitions are the upstream code's
(utils/utils.py metric_pop_report / metric_len_report):
  tail item = target popularity (all interactions) < ts_item, head = the rest
  tail user = input length < ts_user, head = the rest
including upstream's quirk that the first test user's hit is not counted in
the item groups (it is in the denominator). Overall = all test users.
"""
import argparse, csv, glob, os
import numpy as np

TS = {"yelp": (12, 13), "fashion": (3, 4), "beauty": (9, 4)}   # (ts_user, ts_item), experiments/<ds>.bash upstream
COLS = ["Overall", "Tail Item", "Head Item", "Tail User", "Head User"]
# arXiv 2405.20646v2 Table 1, (H@10, N@10) per column. Transcribed; check against the PDF before quoting.
PAPER = {
    "yelp": {"SASRec": [(.5940, .3597), (.1142, .0495), (.7353, .4511), (.5893, .3578), (.6122, .3672)],
             "LLM-ESR": [(.6673, .4208), (.1893, .0845), (.8080, .5199), (.6685, .4229), (.6627, .4128)]},
    "fashion": {"SASRec": [(.4956, .4429), (.0454, .0235), (.6748, .6099), (.3967, .3390), (.6239, .5777)],
                "LLM-ESR": [(.5619, .4743), (.1095, .0520), (.7420, .6424), (.4811, .3769), (.6668, .6005)]},
    "beauty": {"SASRec": [(.4388, .3030), (.0870, .0649), (.5227, .3598), (.4270, .2941), (.4926, .3438)],
               "LLM-ESR": [(.5672, .3713), (.2257, .1108), (.6486, .4334), (.5581, .3643), (.6087, .4032)]},
}
MODELS = [("SASRec", "sasrec"), ("LLM-ESR", "llmesr_sasrec")]


def run_metrics(z, ts_user, ts_item, k=10):
    r = z["rank"].astype(float)
    hit = (r < k).astype(float)
    ndcg = np.where(r < k, 1.0 / np.log2(r + 2.0), 0.0)
    tp = z["item_pop"][z["target"].astype(int)]
    L = z["seq_len"]
    tail_i, tail_u = tp < ts_item, L < ts_user
    hit_i, ndcg_i = hit.copy(), ndcg.copy()
    hit_i[0] = ndcg_i[0] = 0.0          # upstream skips i == 0 in the item-group loop
    out = [(hit.mean(), ndcg.mean())]
    for m, h, n in ((tail_i, hit_i, ndcg_i), (~tail_i, hit_i, ndcg_i), (tail_u, hit, ndcg), (~tail_u, hit, ndcg)):
        out.append((h[m].sum() / max(m.sum(), 1), n[m].sum() / max(m.sum(), 1)))
    return np.array(out)            # (5, 2)


def load(ds, run, model):
    files = sorted(glob.glob(f"results/{ds}/{run}/{model}/ada/seed*_ranks.npz"))
    ts_user, ts_item = TS[ds]
    return [run_metrics(np.load(f), ts_user, ts_item) for f in files]


def fmt(m, s=None):
    return f"{m:.4f}" + (f"±{s:.4f}" if s is not None else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="yelp,fashion,beauty")
    ap.add_argument("--runs", default="up_nc,up_c", help="non-causal run, causal run")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    run_nc, run_c = a.runs.split(",")
    rows = []
    for ds in a.datasets.split(","):
        table = {}
        for name, _ in MODELS:
            table[("paper", name)] = (np.array(PAPER[ds][name]), None, 0)
        for run, label in ((run_nc, "non-causal"), (run_c, "causal")):
            for name, model in MODELS:
                res = load(ds, run, model)
                if res:
                    R = np.stack(res)
                    table[(label, name)] = (R.mean(0), R.std(0, ddof=1) if len(res) > 1 else None, len(res))
        if len(table) == 2:
            print(f"\n[{ds}] no finished runs yet"); continue
        print(f"\n===== {ds}  (ts_user={TS[ds][0]}, ts_item={TS[ds][1]}; H@10 / N@10, mean±std over seeds) =====")
        print(f"{'setting':12s} {'model':8s} {'n':>2s} " + " ".join(f"{c:>27s}" for c in COLS))
        for (label, name), (mean, sd, n) in table.items():
            cells = []
            for j in range(5):
                h = fmt(mean[j, 0], None if sd is None else sd[j, 0])
                g = fmt(mean[j, 1], None if sd is None else sd[j, 1])
                cells.append(f"{h:>13s}/{g:<13s}")
            print(f"{label:12s} {name:8s} {n:>2d} " + " ".join(cells))
            for j, c in enumerate(COLS):
                rows.append({"dataset": ds, "setting": label, "model": name, "seeds": n, "group": c,
                             "HR@10": mean[j, 0], "NDCG@10": mean[j, 1],
                             "HR@10_sd": "" if sd is None else sd[j, 0], "NDCG@10_sd": "" if sd is None else sd[j, 1]})
        print("LLM-ESR gain over SASRec (relative %, N@10 / H@10):")
        for label in ("paper", "non-causal", "causal"):
            if (label, "SASRec") in table and (label, "LLM-ESR") in table:
                b, e = table[(label, "SASRec")][0], table[(label, "LLM-ESR")][0]
                g = (e - b) / np.maximum(b, 1e-12) * 100
                print(f"  {label:12s} " + " ".join(f"{c}: {g[j,1]:+6.1f}% / {g[j,0]:+6.1f}%" for j, c in enumerate(COLS)))
    if a.csv and rows:
        os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
