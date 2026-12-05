"""Item text -> OpenAI embedding -> itm_emb_np.pkl  (script version of notebook 8).

Same item text as notebook 8 (cell 7, PARTS / LEGACY_ID_TEXT), but:
  * runs as one command, resumable (checkpoints to handled/item_emb_<tag>.pkl)
  * batches by size so a request never exceeds the API token limit
  * writes handled/itm_emb_np.pkl (what data/pca.py reads) and also a copy
    handled/itm_emb_np_<tag>.pkl so Base / RERec / ablations don't overwrite
    each other.

Run from the repo root:
    PARTS=s python 8.item_embedding.py              # Base
    PARTS=s,s2,s3,s4 python 8.item_embedding.py     # RERec
Needs OPENAI_API_KEY in the environment.
"""
import os, json, time, pickle, random, shutil
import numpy as np
from tqdm import tqdm
from openai import OpenAI

DATASET = os.environ.get("DATASET", "beauty")
PARTS = [p.strip() for p in os.environ.get("PARTS", "s,s2,s3,s4").split(",") if p.strip()]
LEGACY_ID_TEXT = os.environ.get("LEGACY_ID_TEXT", "0") == "1"
MODEL = os.environ.get("EMB_MODEL", "text-embedding-3-small")
MAX_LEN = 15000            # chars per item (as in notebook 8)
BATCH_SIZE = 100
BATCH_CHARS = 400_000      # ~100k tokens per request, below the 300k limit
P = f"data/{DATASET}/handled"
assert set(PARTS) <= {"s", "s2", "s3", "s4"}, PARTS
TAG = "_".join(PARTS) + ("_legacy" if LEGACY_ID_TEXT else "")

# ===== item text (identical to notebook 8 cell 7) =====
prompt_template = "The item has following attributes:\n name is <TITLE>; brand is <BRAND>; price is <PRICE>.\n"
feat_template   = "The item has following features: <CATEGORIES>.\n"
desc_template   = "The item has following descriptions: <DESCRIPTION>.\n"
review_template = "The item has following reviews : <REVIEW>.\n"

id2item   = json.load(open(os.path.join(P, "id_map.json"), "r"))["id2item"]
items2rep = {str(k): v for k, v in json.load(open(os.path.join(P, "items2rep_sentences.json"), "r", encoding="utf-8")).items()}
if LEGACY_ID_TEXT:
    item2attributes = {str(k): v for k, v in json.load(open(os.path.join(P, "item2attributes.json"), "r", encoding="utf-8")).items()}
else:
    item2meta = json.load(open(os.path.join(P, "item2meta.json"), "r", encoding="utf-8"))

def fields(iid):
    if LEGACY_ID_TEXT:
        ids = "; ".join(map(str, item2attributes.get(iid, [])))
        return dict(title=ids, brand=ids, price=ids, categories=ids, description=ids)
    m = item2meta.get(iid, {})
    return {k: (m.get(k) or "unknown") for k in ["title", "brand", "price", "categories", "description"]}

def build(iid):
    f = fields(iid)
    reps = items2rep.get(iid, [])
    part = {
        "s":  prompt_template.replace("<TITLE>", f["title"]).replace("<BRAND>", f["brand"]).replace("<PRICE>", f["price"]),
        "s2": feat_template.replace("<CATEGORIES>", f["categories"])[:2048],
        "s3": desc_template.replace("<DESCRIPTION>", f["description"]),
        "s4": review_template.replace("<REVIEW>", str(reps)) if reps else "",
    }
    return "".join(part[k] for k in PARTS)

item_data = {iid: build(iid) for iid in sorted(id2item.keys(), key=int)}
n_no_rep = sum(1 for iid in item_data if not items2rep.get(iid))
n_chars = sum(len(v) for v in item_data.values())
print(f"PARTS={PARTS} LEGACY_ID_TEXT={LEGACY_ID_TEXT} items={len(item_data):,} "
      f"no-review items={n_no_rep:,} ~tokens={n_chars/4/1e6:.1f}M (model {MODEL})")
print("sample:", item_data[next(iter(item_data))][:400])
with open(os.path.join(P, f"item_str_{TAG}.json"), "w") as f:
    json.dump(item_data, f)

# ===== embed (resumable) =====
ckpt = os.path.join(P, f"item_emb_{TAG}.pkl")
item_emb = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
if item_emb:
    print(f"[resume] {len(item_emb):,} embeddings already done")

def save():
    tmp = ckpt + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(item_emb, f)
    os.replace(tmp, ckpt)

client = OpenAI()
todo = [k for k in item_data if k not in item_emb]
batches, cur, cur_chars = [], [], 0
for k in todo:
    t = item_data[k][:MAX_LEN - 1] or " "
    if cur and (len(cur) >= BATCH_SIZE or cur_chars + len(t) > BATCH_CHARS):
        batches.append(cur); cur, cur_chars = [], 0
    cur.append((k, t)); cur_chars += len(t)
if cur: batches.append(cur)

last_save = time.time()
for b in tqdm(batches, desc="Embedding(items)", unit="batch"):
    for attempt in range(1, 9):
        try:
            resp = client.embeddings.create(model=MODEL, input=[t for _, t in b])
            for (k, _), d in zip(b, resp.data):
                item_emb[k] = d.embedding
            break
        except Exception as e:
            if attempt == 8:
                save(); raise
            delay = min(60, 2 ** attempt) * (0.5 + random.random() * 0.5)
            print(f"[warn] {e} -> retry in {delay:.0f}s")
            time.sleep(delay)
    if time.time() - last_save > 60:
        save(); last_save = time.time()
save()

# ===== numpy array in item-id order (1..N), as notebook 8 last cell =====
emb = np.array([item_emb[str(i)] for i in range(1, len(item_data) + 1)])
out_tag = os.path.join(P, f"itm_emb_np_{TAG}.pkl")
pickle.dump(emb, open(out_tag, "wb"))
shutil.copy(out_tag, os.path.join(P, "itm_emb_np.pkl"))
print(f"saved {emb.shape} -> {out_tag} and {P}/itm_emb_np.pkl")
