"""Step 5: aspect profiles, the metadata -> profile predictor g, and shrinkage.

For each protocol (and "all" when 04 ran with LABEL_ALL=1):
  a_i   observed profile = mean over item i's usable labelled reviews of
        [positive(aspect_1..A), negative(aspect_1..A)]  (2A rates in [0, 1])
  n_i   number of usable labelled reviews
  g     ridge regression metadata embedding -> a_i, fit on rich items only
        (n_i >= N_MIN, training reviews only, so no leak)
  shrink  a~_i = (n_i a_i + kappa g(m_i)) / (n_i + kappa)
        kappa is chosen without any recommendation run: on held-out rich
        items we keep only k in {1,2,3,5} random reviews and pick the kappa
        whose estimate is closest (MSE) to the profile from all their reviews.

Writes to data/<dataset>/handled/art/:
  profile_<proto>_obs.pkl / _pred.pkl / _shrink.pkl   (N x 2A, z-scored with the
                                                       same mean/std, rows = items 1..N)
  count_<proto>.npy        usable reviews per item (index 0 = padding), for the gate
  profiles_report.json     R2 of g, per-aspect correlation, kappa table

    DATASET=beauty python art/05_build_profiles.py
    META=openai META_TAG=s_s2_s3 python art/05_build_profiles.py   # itm_emb_np_<TAG>.pkl from 8.item_embedding.py
    META=encoder python art/05_build_profiles.py                    # enc_meta_*.npy from 02_signal_check.py
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DS = C.dataset()
N_MIN = int(os.environ.get("N_MIN", 10))
KAPPAS = [0.25, 0.5, 1, 2, 4, 8, 16, 32]
KS = [1, 2, 3, 5]
A = C.adir(DS)
H = C.hdir(DS)
rng = np.random.default_rng(0)

ev = C.load_events(DS)
meta = C.split_meta(DS)
N = meta["n_items"]
aspects = json.load(open(os.path.join(A, "aspects.json"), encoding="utf-8"))
NA = len(aspects)

# ---- labels -> per-row 0/1 matrix ----
lab = {}
for line in open(os.path.join(A, "labels.jsonl")):
    e = json.loads(line)
    lab[e["rid"]] = e
rids = np.array(sorted(lab))
L = np.zeros((len(rids), 2 * NA), np.float32)
for k, r in enumerate(rids):
    L[k, lab[r]["p"]] = 1
    L[k, [NA + j for j in lab[r]["n"]]] = 1
lab_iid = ev.loc[rids, "iid"].to_numpy()
print(f"{len(rids):,} labelled reviews, {NA} aspects, mean mentions/review {L.sum(1).mean():.2f}")

# ---- metadata features ----
META = os.environ.get("META", "auto")
tag = os.environ.get("META_TAG", "")
cands = ([os.path.join(H, f"itm_emb_np_{tag}.pkl")] if tag else
         [os.path.join(H, f"itm_emb_np_{t}.pkl") for t in ("s_s2_s3", "s_s2", "s")])
openai_path = next((p for p in cands if os.path.exists(p)), None)
enc_path = next(iter(sorted(glob.glob(os.path.join(A, "enc_meta_*.npy")))), None)
if META in ("auto", "openai") and openai_path:
    Mraw = np.asarray(pickle.load(open(openai_path, "rb")), np.float32); src = openai_path
elif META in ("auto", "encoder") and enc_path:
    Mraw = np.load(enc_path); src = enc_path
else:
    sys.exit("no metadata embedding found: run 8.item_embedding.py (PARTS=s,s2,s3) or 02_signal_check.py")
assert len(Mraw) == N, (Mraw.shape, N)
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
Mz = (Mraw - Mraw.mean(0)) / (Mraw.std(0) + 1e-6)
M = np.vstack([np.zeros((1, min(256, Mz.shape[1])), np.float32),
               PCA(n_components=min(256, Mz.shape[1]), random_state=0).fit_transform(Mz).astype(np.float32)])
print(f"metadata features: {src} -> {M.shape[1]} dims")


def profiles(mask_rows):
    """observed mean profile and count per item from the labelled rows in mask_rows."""
    S = np.zeros((N + 1, 2 * NA), np.float64)
    np.add.at(S, lab_iid[mask_rows], L[mask_rows])
    n = np.bincount(lab_iid[mask_rows], minlength=N + 1)[: N + 1]
    a = np.where(n[:, None] > 0, S / np.maximum(n, 1)[:, None], 0.0)
    return a, n


report = {"meta_source": src, "aspects": [x["name"] for x in aspects], "protocols": {}}
protos = ["loo", "temporal"]
never_usable = ~(C.available(ev, "loo", meta) | C.available(ev, "temporal", meta)).loc[rids]
if never_usable.sum() > 0:
    protos.append("all")    # 04 ran with LABEL_ALL=1: leaky profile for the leakage experiment (RQ0)
for proto in protos:
    usable = C.available(ev, proto, meta).to_numpy()
    mrow = usable[rids]
    a, n = profiles(mrow)
    rich = np.where(n >= N_MIN)[0]; rich = rich[rich > 0]
    rng.shuffle(rich)
    fit, held = rich[: int(0.8 * len(rich))], rich[int(0.8 * len(rich)):]
    g_fit = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(M[fit], a[fit])
    P_held = g_fit.predict(M[held])
    r2 = float(g_fit.score(M[held], a[held]))
    corr = []
    for j in range(2 * NA):
        x, y = P_held[:, j], a[held, j]
        corr.append(float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan"))

    # ---- kappa by subsampling held-out rich items ----
    rows_of = {}
    for k in np.where(mrow)[0]:
        rows_of.setdefault(lab_iid[k], []).append(k)
    held_pred = dict(zip(held, P_held))
    mse = {kap: [] for kap in ["obs"] + KAPPAS + ["pred"]}
    for kk in KS:
        errs = {kap: [] for kap in mse}
        for i in held:
            sub = rng.choice(rows_of[i], kk, replace=False)
            obs = L[sub].mean(0)
            for kap in mse:
                est = obs if kap == "obs" else held_pred[i] if kap == "pred" else (kk * obs + kap * held_pred[i]) / (kk + kap)
                errs[kap].append(np.mean((est - a[i]) ** 2))
        for kap in mse:
            mse[kap].append(float(np.mean(errs[kap])))
    kappa = min(KAPPAS, key=lambda kap: np.mean(mse[kap]))

    # ---- final g on all rich items, outputs ----
    g = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(M[rich], a[rich])
    pred = np.zeros_like(a); pred[1:] = g.predict(M[1:])
    shrink = (n[:, None] * a + kappa * pred) / (n[:, None] + kappa)
    mu, sd = shrink[1:].mean(0), shrink[1:].std(0) + 1e-6
    z = lambda X: ((X - mu) / sd)[1:]
    obs = a.copy(); obs[n == 0] = mu          # no review -> neutral (0 after z-scoring)
    for name, X in (("obs", obs), ("pred", pred), ("shrink", shrink)):
        C.save_matrix(f"profile_{proto}_{name}.pkl", z(X))
    cnt = C.item_count(ev, C.available(ev, proto, meta), N)
    np.save(os.path.join(A, f"count_{proto}.npy"), cnt)

    report["protocols"][proto] = {
        "labelled_usable_reviews": int(mrow.sum()), "items_with_profile": int((n > 0).sum()),
        "rich_items": int(len(rich)), "g_R2_heldout": r2, "g_corr_per_dim": corr,
        "kappa": kappa, "kappa_mse_by_k": {str(k): v for k, v in mse.items()}, "ks": KS,
    }
    print(f"\n=== {DS} / {proto} ===")
    print(f"items with >=1 labelled review: {(n > 0).sum():,}/{N:,};  rich (>= {N_MIN}): {len(rich):,}")
    print(f"g: held-out R2 {r2:.3f}; median per-dimension corr {np.nanmedian(corr):.3f}")
    print(f"profile MSE vs full profile on held-out rich items, keeping k reviews (lower is better):")
    print("   estimator  " + "  ".join(f"k={k:<5d}" for k in KS))
    for kap, v in mse.items():
        lab_ = kap if isinstance(kap, str) else f"kappa={kap}"
        print(f"   {lab_:10s} " + "  ".join(f"{x:.5f}" for x in v) + ("   <- chosen" if kap == kappa else ""))
    best_obs = np.mean(mse["obs"]); best = np.mean(mse[kappa])
    print(f"-> shrinkage beats observed-only by {100 * (1 - best / best_obs):.1f}% MSE (H3 offline evidence)")

json.dump(report, open(os.path.join(A, "profiles_report.json"), "w"), indent=1)
print(f"\nsaved profiles and {A}/profiles_report.json")
