"""Go/no-go check B: is there review knowledge that (1) metadata lacks and
(2) can be predicted from metadata, so it can be moved to tail items?

No LLM calls. One sentence encoder (default all-MiniLM-L6-v2, ~1-3 min on a
GPU for a 1-year Amazon category) embeds item metadata text and the usable
reviews of each item (mean of review embeddings, training reviews only).

Test 1, held-out rich items ("pseudo-tail"): items with >= N_MIN usable
reviews are split 80/20. A ridge map g: metadata -> review embedding is fit
on the 80%. On training transitions a -> b with b in the held-out 20%, we
measure AUC of telling the true next item b from a random held-out item:
    meta        cos(meta_a, meta_b)
    review      cos(rev_a, rev_b)            (oracle: b's real reviews)
    predicted   cos(rev_a, g(meta_b))        (what ART can do for a tail item)
    meta+pred   mean of meta and predicted
Test 2, real tail: validation targets b with <= 2 usable reviews,
query = the last input item, negatives = random tail items. meta vs meta+pred.

GO if the 95% CI of review - meta is above 0 (signal exists) and the CI of
meta+pred - meta is above 0 on both tests (signal transfers).
META_EMB=<pkl> uses that metadata embedding (e.g. the OpenAI one ART uses)
instead of encoding metadata with ENCODER; reviews still use ENCODER. Otherwise the paper becomes the analysis paper (see
design doc).

    DATASET=beauty python art/02_signal_check.py
    ENCODER=BAAI/bge-base-en-v1.5 MAX_REV=50 N_MIN=10 python art/02_signal_check.py

Also saves profile_<proto>_revemb.pkl (mean review embedding per item, zeros
when an item has no usable review) for the "raw reviews" ablation of ART.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DS = C.dataset()
ENCODER = os.environ.get("ENCODER", "sentence-transformers/all-MiniLM-L6-v2")
MAX_REV = int(os.environ.get("MAX_REV", 50))       # most recent usable reviews per item
N_MIN = int(os.environ.get("N_MIN", 10))           # "rich" item = at least this many usable reviews
SEED = int(os.environ.get("SEED", 0))
MAX_CHARS = 1000
A = C.adir(DS)
enc_tag = ENCODER.split("/")[-1]
rng = np.random.default_rng(SEED)

ev = C.load_events(DS)
meta = C.split_meta(DS)
N = meta["n_items"]
item2meta = json.load(open(os.path.join(C.hdir(DS), "item2meta.json"), encoding="utf-8"))


def encoder():
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[encoder] {ENCODER} on {dev}")
    return SentenceTransformer(ENCODER, device=dev)


_model = None


def encode(texts, cache):
    global _model
    if os.path.exists(cache):
        X = np.load(cache)
        if len(X) == len(texts):
            return X
    _model = _model or encoder()
    X = _model.encode(texts, batch_size=256, show_progress_bar=True,
                      normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    np.save(cache, X)
    return X


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


# ---- metadata embedding, all items ----
meta_txt = [C.item_meta_text(i, item2meta)[:4000] for i in range(1, N + 1)]
if os.environ.get("META_EMB"):     # e.g. data/beauty/handled/itm_emb_np_s_s2_s3.pkl (OpenAI, what ART uses)
    import pickle
    M = np.asarray(pickle.load(open(os.environ["META_EMB"], "rb")), np.float32)
    assert len(M) == N, (M.shape, N)
    print(f"[meta] {os.environ['META_EMB']} {M.shape}")
else:
    M = encode(meta_txt, os.path.join(A, f"enc_meta_{enc_tag}.npy"))
M = np.vstack([np.zeros((1, M.shape[1]), np.float32), M])          # row = item id

# ---- review rows to encode: the MAX_REV most recent usable ones per item, any protocol ----
sel = {}
for proto in ("loo", "temporal"):
    m = C.available(ev, proto, meta) & (ev.review.str.strip().str.len() > 0)
    s = ev[m].sort_values("ts").groupby("iid").tail(MAX_REV).index.to_numpy()
    sel[proto] = s
rows = np.unique(np.concatenate(list(sel.values())))
cache = os.path.join(A, f"enc_reviews_{enc_tag}_max{MAX_REV}.npz")
if os.path.exists(cache) and np.array_equal(np.load(cache)["rows"], rows):
    R_rows = np.load(cache)["X"]
else:
    R_rows = encode(ev.loc[rows, "review"].str.slice(0, MAX_CHARS).tolist(), cache + ".part.npy")
    np.savez(cache, rows=rows, X=R_rows)
    os.remove(cache + ".part.npy")
row_pos = {r: k for k, r in enumerate(rows)}


def pair_ind(score, a, b, negs):
    """Per pair: 1 if s(a,b_true) > s(a,b_neg), 0.5 on ties (mean = AUC)."""
    sp, sn = score(a, b), score(a, negs)
    return (sp > sn) + 0.5 * (sp == sn)


def summarize(ind, base="meta", n_boot=1000):
    """AUC per scorer, and its paired difference to `base` with a bootstrap 95% CI."""
    out = {}
    idx = rng.integers(0, len(ind[base]), (n_boot, len(ind[base])))
    for name, v in ind.items():
        d = v - ind[base]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5]) if name != base else (0.0, 0.0)
        out[name] = {"auc": float(v.mean()), "diff": float(d.mean()), "ci": [float(lo), float(hi)]}
    return out


report = {}
for proto in ("loo", "temporal"):
    s = sel[proto]
    Rv = np.zeros((N + 1, R_rows.shape[1]), np.float32)
    cnt = np.zeros(N + 1, int)
    for iid, r in zip(ev.loc[s, "iid"].to_numpy(), s):
        Rv[iid] += R_rows[row_pos[r]]
        cnt[iid] += 1
    Rv[cnt > 0] /= cnt[cnt > 0, None]
    C.save_matrix(f"profile_{proto}_revemb.pkl", Rv[1:])
    n_use = C.item_count(ev, C.available(ev, proto, meta), N)

    rich = np.where(n_use >= N_MIN)[0]
    rich = rich[rich > 0]
    rng.shuffle(rich)
    k = int(0.8 * len(rich))
    fit_items, held = rich[:k], rich[k:]
    from sklearn.linear_model import RidgeCV
    g = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(M[fit_items], Rv[fit_items])
    P = np.zeros_like(Rv)
    P[1:] = g.predict(M[1:])
    r2 = g.score(M[held], Rv[held])

    Mu, Ru, Pu = unit(M), unit(Rv), unit(P)
    cos = lambda X, Y: lambda a, b: np.sum(X[a] * Y[b], axis=1)
    sc = {
        "meta": cos(Mu, Mu),
        "review (oracle)": cos(Ru, Ru),
        "predicted": cos(Ru, Pu),
        "meta+pred": lambda a, b: 0.5 * (np.sum(Mu[a] * Mu[b], 1) + np.sum(Ru[a] * Pu[b], 1)),
    }

    # training transitions a -> b, both usable under this protocol
    tr = ev[C.available(ev, proto, meta)].sort_values(["uid", "pos"])
    a_all = tr.iid.to_numpy()[:-1]
    b_all = tr.iid.to_numpy()[1:]
    same = tr.uid.to_numpy()[:-1] == tr.uid.to_numpy()[1:]
    a_all, b_all = a_all[same], b_all[same]
    held_set = np.zeros(N + 1, bool); held_set[held] = True
    keep = held_set[b_all] & (n_use[a_all] >= N_MIN) & (a_all != b_all)
    a1, b1 = a_all[keep], b_all[keep]
    neg1 = rng.choice(held, len(b1))
    t1 = summarize({name: pair_ind(f, a1, b1, neg1) for name, f in sc.items()}) if len(a1) else {}

    # real tail: validation targets with <= 2 usable reviews
    if proto == "loo":
        v = ev[(ev.seq_len >= 3) & (ev.pos == ev.seq_len - 2)]
        prev = ev[(ev.seq_len >= 3) & (ev.pos == ev.seq_len - 3)]
    else:
        v = ev[(ev.ts >= meta["T1"]) & (ev.ts < meta["T2"])].sort_values(["uid", "ts"]).groupby("uid").head(1)
        prev = ev[ev.ts < meta["T1"]].sort_values(["uid", "ts"]).groupby("uid").tail(1)
    vv = v.merge(prev[["uid", "iid"]], on="uid", suffixes=("", "_prev"))
    tail_items = np.where((n_use <= 2))[0]
    tail_items = tail_items[tail_items > 0]
    vv = vv[n_use[vv.iid.to_numpy()] <= 2]
    a2 = vv.iid_prev.to_numpy(); b2 = vv.iid.to_numpy()
    # the query item uses its real reviews if it has any, else its prediction
    Q = np.where((cnt > 0)[:, None], Ru, Pu)
    sc2 = {"meta": cos(Mu, Mu),
           "meta+pred": lambda a, b: 0.5 * (np.sum(Mu[a] * Mu[b], 1) + np.sum(Q[a] * Pu[b], 1))}
    neg2 = rng.choice(tail_items, len(b2)) if len(tail_items) else b2
    t2 = summarize({name: pair_ind(f, a2, b2, neg2) for name, f in sc2.items()}) if len(a2) else {}

    lo = lambda t, k: t.get(k, {}).get("ci", [-1, -1])[0]
    go_signal = lo(t1, "review (oracle)") > 0                       # CI of the gain excludes 0
    go_transfer = lo(t1, "meta+pred") > 0 and lo(t2, "meta+pred") > 0
    report[proto] = {"rich_items": int(len(rich)), "held_out": int(len(held)), "ridge_R2_heldout": float(r2),
                     "test1_pairs": int(len(a1)), "test1_auc": t1, "test2_pairs": int(len(a2)), "test2_auc": t2,
                     "GO_signal": bool(go_signal), "GO_transfer": bool(go_transfer)}
    print(f"\n=== {DS} / {proto} ({ENCODER}) ===")
    print(f"rich items (>= {N_MIN} reviews): {len(rich):,}; held out {len(held):,}; ridge R2 on held-out = {r2:.3f}")
    print(f"Test 1 (held-out rich items, {len(a1):,} transitions):")
    for kname, v in t1.items():
        print(f"   {kname:16s} AUC {v['auc']:.4f}   vs meta {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
    print(f"Test 2 (validation targets with <= 2 reviews, {len(a2):,} cases):")
    for kname, v in t2.items():
        print(f"   {kname:16s} AUC {v['auc']:.4f}   vs meta {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
    print(f"-> signal exists: {'YES' if go_signal else 'NO'};  transfers to tail: {'YES' if go_transfer else 'NO'}")

json.dump(report, open(os.path.join(A, "check_B_signal.json"), "w"), indent=1)
ok = all(r["GO_signal"] and r["GO_transfer"] for r in report.values())
print("\nOVERALL:", "GO - build the aspect profiles (03-05)" if ok else
      "NO-GO or mixed - review the numbers; consider the analysis-paper route")
