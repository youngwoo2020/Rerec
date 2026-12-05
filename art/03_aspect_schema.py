"""Step 3: propose the aspect schema of a domain from head-item training reviews.

Samples reviews of head items (top 20% by training interactions) that are
usable under BOTH protocols (so the schema never depends on validation/test
reviews), asks the LLM for aspects in a few batches, then asks it to merge the
candidates into one list of 20-40 aspects.

Output: data/<dataset>/handled/art/aspects.json
        [{"name": "moisturizing", "description": "..."}, ...]
Open the file, delete/merge aspects by hand if needed (the design doc says a
person fixes the schema once), then run 04_aspect_label.py.

    DATASET=beauty python art/03_aspect_schema.py
    N_BATCHES=4 PER_BATCH=80 python art/03_aspect_schema.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import llm  # noqa: E402

DS = C.dataset()
N_BATCHES = int(os.environ.get("N_BATCHES", 4))
PER_BATCH = int(os.environ.get("PER_BATCH", 80))
MIN_AS, MAX_AS = 20, 40
A = C.adir(DS)
out_path = os.path.join(A, "aspects.json")
if os.path.exists(out_path) and os.environ.get("FORCE") != "1":
    sys.exit(f"{out_path} exists (edit it by hand, or FORCE=1 to regenerate)")

ev = C.load_events(DS)
meta = C.split_meta(DS)
N = meta["n_items"]
ok = C.available(ev, "loo", meta) & C.available(ev, "temporal", meta) & (ev.review.str.len() > 40)
head = C.head_tail(C.item_count(ev, ok, N))
pool = ev[ok & head[ev.iid.to_numpy()]]
rng = np.random.default_rng(0)
idx = rng.choice(pool.index.to_numpy(), min(len(pool), N_BATCHES * PER_BATCH), replace=False)
print(f"sampling {len(idx)} reviews from {int(head.sum()):,} head items ({len(pool):,} usable reviews)")

SYSTEM = ("You design aspect schemas for e-commerce reviews. An aspect is a product property "
          "or usage experience that buyers judge as good or bad (e.g. 'scent', 'skin irritation', "
          "'durability'). Aspects must be reusable across many products of the category, not "
          "product names, and must be things a buyer could not reliably learn from the product "
          "title or description alone whenever possible.")

cands = []
for b in range(N_BATCHES):
    chunk = idx[b * PER_BATCH:(b + 1) * PER_BATCH]
    text = "\n".join(f"- {ev.at[i, 'review'][:400]}" for i in chunk)
    out, _ = llm.chat_json(SYSTEM, f"Category: {DS}.\nReviews:\n{text}\n\n"
                           f"Return JSON {{\"aspects\": [{{\"name\": str, \"description\": str}}]}} "
                           f"with 15-30 aspects found in these reviews. Names: lowercase, 1-3 words.")
    cands += out.get("aspects", [])
    print(f"batch {b + 1}/{N_BATCHES}: {len(out.get('aspects', []))} aspects")

merged, _ = llm.chat_json(SYSTEM, "Merge these candidate aspects into ONE schema of "
                          f"{MIN_AS}-{MAX_AS} non-overlapping aspects for the category {DS}. Keep the most "
                          "frequent and useful ones; merge synonyms.\n" + json.dumps(cands, ensure_ascii=False) +
                          "\nReturn JSON {\"aspects\": [{\"name\": str, \"description\": str}]}.")
aspects = merged.get("aspects", [])
seen, clean = set(), []
for a in aspects:
    n = str(a.get("name", "")).strip().lower()
    if n and n not in seen:
        seen.add(n)
        clean.append({"name": n, "description": str(a.get("description", "")).strip()})
json.dump(clean, open(out_path, "w"), indent=1, ensure_ascii=False)
print(f"\n{len(clean)} aspects -> {out_path}")
for a in clean:
    print(f"  {a['name']:24s} {a['description'][:80]}")
print("\nCheck the list by hand before labelling (04_aspect_label.py).")
