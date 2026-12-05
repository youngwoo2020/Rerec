"""Shared helpers for the ART pipeline (Aspect-bridged Review Transfer).

Everything ART writes lives in data/<dataset>/handled/art/.

Two evaluation protocols decide which reviews a model may see:

  loo       leave-one-out, as main.py has always done: for users with >= 3
            items the last two interactions are validation/test, and their
            reviews are never used. Reviews that *other* users wrote later in
            time are still visible (the residual leak the paper must state).
  temporal  global time split: train < T1 <= validation < T2 <= test.
            Only reviews written before T1 are used. Nothing from the future.

`available(ev, proto)` returns the boolean mask of review rows a model may use
under that protocol. Every ART script goes through it.
"""
import json
import os

import numpy as np
import pandas as pd

PROTOCOLS = ("loo", "temporal")


def dataset():
    return os.environ.get("DATASET", "beauty")


def hdir(ds=None):
    return f"data/{ds or dataset()}/handled"


def adir(ds=None):
    d = os.path.join(hdir(ds), "art")
    os.makedirs(d, exist_ok=True)
    return d


def load_events(ds=None):
    """One row per interaction (= one review): uid, iid, ts, rating, pos, seq_len, review."""
    p = os.path.join(adir(ds), "events.parquet")
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}: run `python art/00_build_events.py` first")
    return pd.read_parquet(p)


def split_meta(ds=None):
    return json.load(open(os.path.join(adir(ds), "split_meta.json")))


def available(ev, proto, meta=None):
    """Rows whose review may be used to build item features under `proto`."""
    if proto == "loo":
        # same rule as Generator._load_dataset: users with < 3 items are all-train
        return (ev["seq_len"] < 3) | (ev["pos"] < ev["seq_len"] - 2)
    if proto == "temporal":
        meta = meta or split_meta()
        return ev["ts"] < meta["T1"]
    if proto == "all":          # leaky on purpose: only for the leakage experiment (RQ0)
        return pd.Series(True, index=ev.index)
    raise ValueError(proto)


def item_count(ev, mask, n_items):
    """Number of usable reviews per item id (index 0 = padding)."""
    c = np.bincount(ev.loc[mask, "iid"].to_numpy(), minlength=n_items + 1)
    return c[: n_items + 1]


def n_items(ds=None):
    id_map = json.load(open(os.path.join(hdir(ds), "id_map.json")))
    return len(id_map["id2item"])


def head_tail(pop, head_ratio=0.2):
    """Boolean head mask over item ids 1..N: top `head_ratio` of items with pop > 0."""
    pop = np.asarray(pop)
    order = np.argsort(-pop[1:], kind="stable") + 1
    k = max(1, int(round(head_ratio * (pop[1:] > 0).sum())))
    head = np.zeros_like(pop, dtype=bool)
    head[order[:k]] = True
    return head


EVIDENCE_BUCKETS = [(0, 0, "0"), (1, 2, "1-2"), (3, 9, "3-9"), (10, 10**9, "10+")]


def evidence_bucket(n):
    n = np.asarray(n)
    out = np.empty(n.shape, dtype=object)
    for lo, hi, name in EVIDENCE_BUCKETS:
        out[(n >= lo) & (n <= hi)] = name
    return out


def save_matrix(name, X, ds=None):
    """Item feature matrix, rows = item ids 1..N (no padding row), as main.py expects."""
    import pickle
    p = os.path.join(adir(ds), name)
    with open(p + ".tmp", "wb") as f:
        pickle.dump(np.asarray(X, dtype=np.float32), f)
    os.replace(p + ".tmp", p)
    print(f"saved {p} {np.asarray(X).shape}")
    return p


def item_meta_text(iid, item2meta):
    """Metadata text (title/brand/price/categories/description), as 8.item_embedding.py PARTS=s,s2,s3."""
    m = item2meta.get(str(iid), {}) or {}
    g = lambda k: (m.get(k) or "unknown")
    return (f"The item has following attributes:\n name is {g('title')}; brand is {g('brand')}; "
            f"price is {g('price')}.\nThe item has following features: {g('categories')[:2048]}.\n"
            f"The item has following descriptions: {g('description')}.\n")
