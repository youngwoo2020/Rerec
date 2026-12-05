"""Go/no-go check A (hypothesis H1): how many usable reviews do tail items have?

For each protocol it prints, per item group, the share of items with 0 / 1-2 /
3-9 / 10+ usable reviews, and the same for the *test targets* (what actually
gets evaluated). No LLM, no GPU; takes seconds.

    DATASET=beauty python art/01_review_stats.py

Reading it: if most tail test targets have 0-2 usable reviews, appending review
text cannot help them, which explains why s+s4 tied with s, and motivates
transferring review knowledge from head items (ART).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DS = C.dataset()
ev = C.load_events(DS)
meta = C.split_meta(DS)
N = meta["n_items"]
out = {}

for proto in ("loo", "temporal"):
    mask = C.available(ev, proto, meta)
    n = C.item_count(ev, mask, N)                       # usable reviews per item
    nonempty = C.item_count(ev, mask & (ev.review.str.strip().str.len() > 0), N)
    head = C.head_tail(n)                               # popularity = training interactions = reviews
    if proto == "loo":
        last = ev[(ev.seq_len >= 3) & (ev.pos == ev.seq_len - 1)]
    else:
        last = ev[ev.ts >= meta["T2"]].sort_values(["uid", "ts"]).groupby("uid").head(1)
        last = last[last.uid.isin(ev[ev.ts < meta["T2"]].uid)]
    tgt = last["iid"].to_numpy()

    rows = []
    for gname, items in [("all items", np.arange(1, N + 1)),
                         ("head items (top 20%)", np.where(head)[0]),
                         ("tail items (bottom 80%)", np.where(~head[1:])[0] + 1),
                         ("test targets: all", tgt),
                         ("test targets: head", tgt[head[tgt]]),
                         ("test targets: tail", tgt[~head[tgt]])]:
        b = pd.Series(C.evidence_bucket(n[items])).value_counts(normalize=True)
        rows.append({"group": gname, "count": len(items),
                     **{f"{name} reviews": f"{b.get(name, 0):.1%}" for _, _, name in C.EVIDENCE_BUCKETS},
                     "median": float(np.median(n[items])) if len(items) else np.nan})
    tab = pd.DataFrame(rows).set_index("group")
    print(f"\n=== {DS} / {proto}: usable reviews per item "
          f"({int(mask.sum()):,} usable of {len(ev):,}; {int((nonempty != n).sum()):,} items have empty review texts) ===")
    print(tab.to_string())
    tail_tgt = tgt[~head[tgt]]
    share = float((n[tail_tgt] <= 2).mean()) if len(tail_tgt) else float("nan")
    out[proto] = {"tail_targets_with_le2_reviews": share, "table": tab.reset_index().to_dict("records")}
    print(f"-> {share:.1%} of tail test targets have <= 2 usable reviews")

verdict = out["temporal"]["tail_targets_with_le2_reviews"]
print("\nH1 verdict:", "SUPPORTED (review evidence is scarce exactly where it is needed)" if verdict >= 0.5
      else "WEAK (tail items still have several reviews; appending reviews might still help)")
json.dump(out, open(os.path.join(C.adir(DS), "check_A_review_stats.json"), "w"), indent=1, default=str)
