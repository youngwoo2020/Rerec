"""Step 4: label reviews with aspect sentiment (positive / negative / not mentioned).

Which reviews: for each protocol (loo, temporal) the MAX_PER_ITEM most recent
usable reviews of every item; the union is labelled once. LABEL_ALL=1 also
labels the reviews that are NOT usable (validation/test), needed only for the
leakage experiment RQ0 (profile_all_*).

Resumable: results are appended to art/labels.jsonl; rerunning skips done rows.

    DATASET=beauty DRY_RUN=1 python art/04_aspect_label.py     # counts and token estimate only
    DATASET=beauty N_WORKERS=8 python art/04_aspect_label.py
    EXPORT_SAMPLE=200 python art/04_aspect_label.py            # CSV for a human agreement check

Line format: {"rid": <row in events.parquet>, "p": [aspect idx...], "n": [aspect idx...]}
A labelled review with empty p and n mentions none of the aspects.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DS = C.dataset()
MAX_PER_ITEM = int(os.environ.get("MAX_PER_ITEM", 30))
PER_CALL = int(os.environ.get("PER_CALL", 10))
N_WORKERS = int(os.environ.get("N_WORKERS", 8))
MAX_CHARS = int(os.environ.get("MAX_CHARS", 600))
LABEL_ALL = os.environ.get("LABEL_ALL", "0") == "1"
A = C.adir(DS)
LABELS = os.path.join(A, "labels.jsonl")

aspects = json.load(open(os.path.join(A, "aspects.json"), encoding="utf-8"))
names = [a["name"] for a in aspects]
name2i = {n: k for k, n in enumerate(names)}
ev = C.load_events(DS)
meta = C.split_meta(DS)
has_text = ev.review.str.strip().str.len() > 0


def select(proto):
    m = C.available(ev, proto, meta) & has_text
    return ev[m].sort_values("ts").groupby("iid").tail(MAX_PER_ITEM).index.to_numpy()


protos = ["loo", "temporal"] + (["all"] if LABEL_ALL else [])
rows = np.unique(np.concatenate([select(p) for p in protos]))


def done_rows():
    if not os.path.exists(LABELS):
        return set()
    s = set()
    with open(LABELS) as f:
        for line in f:
            try:
                s.add(json.loads(line)["rid"])
            except Exception:
                pass
    return s


if os.environ.get("EXPORT_SAMPLE"):
    k = int(os.environ["EXPORT_SAMPLE"])
    lab = [json.loads(l) for l in open(LABELS)]
    rng = np.random.default_rng(1)
    pick = rng.choice(len(lab), min(k, len(lab)), replace=False)
    out = pd.DataFrame([{"rid": lab[i]["rid"], "review": ev.at[lab[i]["rid"], "review"][:MAX_CHARS],
                         "llm_positive": "; ".join(names[j] for j in lab[i]["p"]),
                         "llm_negative": "; ".join(names[j] for j in lab[i]["n"]),
                         "human_positive": "", "human_negative": ""} for i in pick])
    p = os.path.join(A, "labels_sample.csv")
    out.to_csv(p, index=False)
    sys.exit(f"wrote {p}: fill the human_* columns with aspect names (; separated), "
             f"then compare with the llm_* columns (per-aspect agreement / Cohen's kappa)")

todo = [r for r in rows if r not in done_rows()]
chars = ev.loc[todo, "review"].str.slice(0, MAX_CHARS).str.len().sum() if todo else 0
schema_chars = sum(len(a["name"]) + len(a.get("description", "")) for a in aspects)
n_calls = (len(todo) + PER_CALL - 1) // PER_CALL
est_in = (chars + n_calls * (schema_chars + 600)) / 4
print(f"aspects={len(names)}  reviews to label={len(rows):,} (left {len(todo):,})  calls={n_calls:,}  "
      f"~input tokens={est_in / 1e6:.1f}M  ~output tokens={len(todo) * 15 / 1e6:.1f}M  model={os.environ.get('ASPECT_MODEL', 'gpt-5-mini')}")
if os.environ.get("DRY_RUN") == "1" or not todo:
    sys.exit(0)

import llm  # noqa: E402

aspect_list = "\n".join(f"{k}. {a['name']}: {a.get('description', '')}" for k, a in enumerate(aspects))
SYSTEM = ("You label product reviews with aspect-level sentiment. For each review, list the aspects "
          "the reviewer clearly judges positively and the ones judged negatively. Use ONLY the aspect "
          "numbers given. Leave an aspect out if the review does not mention it.\n\nAspects:\n" + aspect_list)


def label(chunk):
    body = "\n".join(f"[{j}] {ev.at[r, 'review'][:MAX_CHARS]}" for j, r in enumerate(chunk))
    out, usage = llm.chat_json(SYSTEM, f"Reviews:\n{body}\n\nReturn JSON "
                               "{\"labels\": [{\"id\": int, \"pos\": [aspect numbers], \"neg\": [aspect numbers]}]} "
                               "with one entry per review id.")
    res = {}
    for e in out.get("labels", []):
        try:
            j = int(e.get("id"))
        except Exception:
            continue
        if 0 <= j < len(chunk):
            ok = lambda xs: sorted({int(x) for x in (xs or []) if str(x).lstrip("-").isdigit() and 0 <= int(x) < len(names)})
            p, n = ok(e.get("pos")), ok(e.get("neg"))
            res[int(chunk[j])] = (p, [x for x in n if x not in p])
    return res, usage


chunks = [todo[i:i + PER_CALL] for i in range(0, len(todo), PER_CALL)]
tok_in = tok_out = n_done = n_missing = 0
with open(LABELS, "a") as f, ThreadPoolExecutor(N_WORKERS) as pool:
    futs = [pool.submit(label, c) for c in chunks]
    for k, fu in enumerate(as_completed(futs), 1):
        try:
            res, usage = fu.result()
        except Exception as e:
            print(f"[skip chunk] {e}")
            continue
        for rid, (p, n) in res.items():
            f.write(json.dumps({"rid": rid, "p": p, "n": n}) + "\n")
        f.flush()
        n_done += len(res); n_missing += PER_CALL - len(res) if k < len(chunks) else 0
        tok_in += usage["in"]; tok_out += usage["out"]
        if k % 50 == 0 or k == len(chunks):
            print(f"{k}/{len(chunks)} calls, {n_done:,} reviews labelled, tokens in {tok_in/1e6:.2f}M out {tok_out/1e6:.2f}M",
                  flush=True)
print(f"done. Rerun to retry rows the model skipped (~{n_missing}).")
