"""Build the ART event table and the global temporal split.

Input  (made by the existing pipeline, steps 1-7):
  data/handled/<recent>kcore3_kreps<K>_<dataset>_aff.parquet   one row per interaction,
                                                               with timestamp and review text
  data/<dataset>/handled/id_map.json, inter_seq.txt
Output (data/<dataset>/handled/art/):
  events.parquet    uid, iid, ts, rating, pos (index in the user's sequence), seq_len, review
  inter_time.txt    "uid iid ts" lines, sequence order (read by main.py --split temporal)
  split_meta.json   T1, T2 of the global temporal split and their counts

The row order inside each user must match inter_seq.txt exactly, so the
leave-one-out positions used here are the ones main.py uses. The script stops
if they differ.

    DATASET=beauty MONTHS=12 python art/00_build_events.py
    TEST_FRAC=0.1  (default) -> validation = next 10% of interactions by time,
                                 test = last 10%
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DS = C.dataset()
MONTHS = os.environ.get("MONTHS", "")
K_REPS = int(os.environ.get("K_REPS", 5))
RECENT = f"recent{MONTHS}_" if MONTHS else ""
AFF = os.environ.get("AFF", f"data/handled/{RECENT}kcore3_kreps{K_REPS}_{DS}_aff.parquet")
TEST_FRAC = float(os.environ.get("TEST_FRAC", 0.1))
H = C.hdir(DS)
A = C.adir(DS)

if not os.path.exists(AFF):
    sys.exit(f"missing {AFF}. Set MONTHS (and K_REPS) to the values used for 5.data_filtering.py, "
             f"or AFF=<path to the *_aff.parquet>.")

id_map = json.load(open(os.path.join(H, "id_map.json")))
user2id, item2id = id_map["user2id"], id_map["item2id"]

df = pd.read_parquet(AFF, columns=["reviewerID", "asin", "unixReviewTime", "overall", "reviewText"])
df["uid"] = df["reviewerID"].astype(str).map(user2id)
df["iid"] = df["asin"].astype(str).map(item2id)
miss = df["uid"].isna() | df["iid"].isna()
if miss.any():
    print(f"[warn] {int(miss.sum()):,} rows have no id in id_map.json; dropped")
df = df[~miss].copy()
df["uid"] = df["uid"].astype(int)
df["iid"] = df["iid"].astype(int)
df = df.rename(columns={"unixReviewTime": "ts", "overall": "rating", "reviewText": "review"})
df["ts"] = df["ts"].astype("int64")
df["review"] = df["review"].fillna("").astype(str)

# ---- align with inter_seq.txt (the sequences main.py trains on) ----
seqs = {}
with open(os.path.join(H, "inter_seq.txt")) as f:
    for line in f:
        p = line.split()
        seqs[int(p[0])] = [int(x) for x in p[1:]]

df["_row"] = np.arange(len(df))
df = df.sort_values(["uid", "ts", "_row"], kind="stable")      # 5.data_filtering sorts by ts (stable)
got = df.groupby("uid", sort=False)["iid"].apply(list).to_dict()
bad = [u for u, s in seqs.items() if got.get(u) != s]
if bad:
    u = bad[0]
    sys.exit(f"[error] {len(bad):,}/{len(seqs):,} users differ from inter_seq.txt "
             f"(e.g. uid {u}: inter_seq {seqs[u][:8]} vs aff {got.get(u, [])[:8]}). "
             f"Is AFF the file of the same run?")
df = df[df["uid"].isin(seqs.keys())]
df["pos"] = df.groupby("uid").cumcount()
df["seq_len"] = df.groupby("uid")["iid"].transform("size")
ev = df[["uid", "iid", "ts", "rating", "pos", "seq_len", "review"]].reset_index(drop=True)
ev.to_parquet(os.path.join(A, "events.parquet"), index=False)

# ---- global temporal split ----
ts = np.sort(ev["ts"].to_numpy())
T1 = int(ts[int((1 - 2 * TEST_FRAC) * len(ts))])
T2 = int(ts[int((1 - TEST_FRAC) * len(ts))])
first_val = ev[(ev.ts >= T1) & (ev.ts < T2)].groupby("uid").size()
first_test = ev[ev.ts >= T2].groupby("uid").size()
has_hist_val = ev[ev.ts < T1].groupby("uid").size()
has_hist_test = ev[ev.ts < T2].groupby("uid").size()
meta = {
    "T1": T1, "T2": T2, "test_frac": TEST_FRAC,
    "T1_date": str(pd.to_datetime(T1, unit="s").date()), "T2_date": str(pd.to_datetime(T2, unit="s").date()),
    "n_events": int(len(ev)), "n_users": int(ev.uid.nunique()), "n_items": int(len(id_map["id2item"])),
    "val_users": int(first_val.index.isin(has_hist_val.index).sum()),
    "test_users": int(first_test.index.isin(has_hist_test.index).sum()),
    "reviews_before_T1": int((ev.ts < T1).sum()),
    "aff": AFF,
}
json.dump(meta, open(os.path.join(A, "split_meta.json"), "w"), indent=1)

with open(os.path.join(A, "inter_time.txt"), "w") as f:
    for u, i, t in ev[["uid", "iid", "ts"]].itertuples(index=False):
        f.write(f"{u} {i} {t}\n")

print(json.dumps(meta, indent=1))
print(f"saved {A}/events.parquet, inter_time.txt, split_meta.json")
