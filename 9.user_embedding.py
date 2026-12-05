"""User text -> OpenAI embedding -> user_emb_np.pkl  (script version of notebook 9).

Same user prompt as notebook 9 (training part of each sequence, items as
attribute names from item2attributes.json), but:
  * resumable (checkpoints to handled/user_emb.pkl)
  * rows of user_emb_np.pkl are in user-id order 1..N, which is what
    data/retrival_users.py assumes (row = user_id - 1). The notebook sorted
    the ids as strings ("1","10","100",...), which misaligns the rows.
Only depends on the interactions, so run it once per dataset/period.

Run from the repo root:  python 9.user_embedding.py   (needs OPENAI_API_KEY)

SPLIT=temporal uses only interactions before T1 of the global time split
(art/00_build_events.py) and writes user_emb_np_temporal.pkl, so LLM-ESR's
similar users carry no validation/test information under --split temporal.
"""
import os, json, time, pickle, random
from collections import defaultdict
import numpy as np
from tqdm import tqdm
from openai import OpenAI

DATASET = os.environ.get("DATASET", "beauty")
MODEL = os.environ.get("EMB_MODEL", "text-embedding-3-small")
MAX_LEN = 15000
BATCH_SIZE = 100
BATCH_CHARS = 400_000
P = f"data/{DATASET}/handled"

# ===== training part of each user sequence (notebook 9 load_dataset) =====
User = defaultdict(list)
with open(os.path.join(P, "inter.txt")) as f:
    for line in f:
        u, i = line.rstrip().split(" ")
        User[int(u)].append(int(i))
user_train = {u: (s[:-2] if len(s) >= 3 else s) for u, s in User.items()}
SPLIT = os.environ.get("SPLIT", "loo")
SUF = "_temporal" if SPLIT == "temporal" else ""
if SPLIT == "temporal":
    T1 = json.load(open(os.path.join(P, "art", "split_meta.json")))["T1"]
    user_train = {u: [] for u in User}
    with open(os.path.join(P, "art", "inter_time.txt")) as f:
        for line in f:
            u, i, t = map(int, line.split())
            if t < T1:
                user_train[u].append(i)

# ===== prompt (notebook 9 cells 8-9) =====
id_map = json.load(open(os.path.join(P, "id_map.json")))
item_dict = json.load(open(os.path.join(P, "item2attributes.json")))
id2attr = id_map["id2attribute"]

def item_text(iid):
    attr_ids = item_dict.get(str(iid)) or item_dict.get(iid) or []
    names = [id2attr.get(a) or id2attr.get(str(a)) for a in attr_ids]
    names = [n for n in names if n]
    return "; ".join(names) if names else f"[iid={iid}]"

def user_prompt(history):
    tmpl = "The user has visited following fashions: \n<HISTORY> \nplease conclude the user's perference."
    h = ", ".join(item_text(i) for i in history) or "nothing yet"
    if len(h) > 8000:
        h = h[-8000:]
    return tmpl.replace("<HISTORY>", h)

user_data = {str(u): user_prompt(h) for u, h in user_train.items()}
n_users = max(User)
assert set(user_data) == {str(i) for i in range(1, n_users + 1)}, "user ids are not 1..N"
print(f"users={len(user_data):,} ~tokens={sum(map(len, user_data.values()))/4/1e6:.1f}M (model {MODEL})")
with open(os.path.join(P, f"user_str{SUF}.json"), "w") as f:
    json.dump(user_data, f)

# ===== embed (resumable) =====
ckpt = os.path.join(P, f"user_emb{SUF}.pkl")
user_emb = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
user_emb = {str(k): v for k, v in user_emb.items()}
if user_emb:
    print(f"[resume] {len(user_emb):,} embeddings already done")

def save():
    with open(ckpt + ".tmp", "wb") as f:
        pickle.dump(user_emb, f)
    os.replace(ckpt + ".tmp", ckpt)

client = OpenAI()
batches, cur, cur_chars = [], [], 0
for k in sorted((k for k in user_data if k not in user_emb), key=int):
    t = user_data[k][:MAX_LEN - 1] or " "
    if cur and (len(cur) >= BATCH_SIZE or cur_chars + len(t) > BATCH_CHARS):
        batches.append(cur); cur, cur_chars = [], 0
    cur.append((k, t)); cur_chars += len(t)
if cur: batches.append(cur)

last_save = time.time()
for b in tqdm(batches, desc="Embedding(users)", unit="batch"):
    for attempt in range(1, 9):
        try:
            resp = client.embeddings.create(model=MODEL, input=[t for _, t in b])
            for (k, _), d in zip(b, resp.data):
                user_emb[k] = d.embedding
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

emb = np.array([user_emb[str(i)] for i in range(1, n_users + 1)])
pickle.dump(emb, open(os.path.join(P, f"user_emb_np{SUF}.pkl"), "wb"))
print(f"saved {emb.shape} -> {P}/user_emb_np{SUF}.pkl")
