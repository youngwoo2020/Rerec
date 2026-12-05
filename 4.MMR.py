# !pip install -U sentence-transformers pysbd
#
# Fast + resumable version of the MMR representative-sentence step.
# Selection logic is the same as the original per-item script:
#   reviews -> sentences (pysbd) -> MiniLM embeddings (L2 norm)
#   -> greedy cosine dedup (> DUP_THR) -> recency weights -> MMR top-K
# What changed is only *how* it runs:
#   A) sentence splitting for all items, multiprocess, saved in parts
#   B) every unique sentence is embedded once, in big GPU batches,
#      saved in chunks (.npy)
#   C) dedup + MMR per item (block-wise matmul on GPU for big items),
#      results saved in parts
# Every stage writes its parts into a cache folder next to OUT_PATH
# (on Drive), so a runtime disconnect resumes from the last finished part.
# Delete the cache folder (or set MMR_RESET=1) to start from scratch.

# ==== Imports ====
import os, re, json, glob, time, pickle, unicodedata, shutil
import numpy as np, pandas as pd
from typing import List
import pysbd

recent_month = f"recent{os.environ['MONTHS']}_" if os.environ.get('MONTHS') else ''
k_core = 3
k_reps = int(os.environ.get('K_REPS', 5))
dataset = os.environ.get('DATASET', 'beauty')

# ==== Config ====

IN_PATH  = f"data/handled/{recent_month}kcore{k_core}_{dataset}_af.parquet"
OUT_PATH = f"data/handled/{recent_month}kcore{k_core}_kreps{k_reps}_{dataset}_af.parquet"
K_REPS   = k_reps
MIN_TOK  = 4
MAX_TOK  = 100
LAMBDA   = 0.7     # MMR λ
DUP_THR  = 0.90    # cosine duplicate threshold
DIVERGE  = 0.85    # max similarity among selected reps
TAU_DAYS = 180     # recency decay constant (days)

# ==== Leakage control / ablation switches ====
# Leave-one-out uses each user's last 2 interactions as validation/test.
# Their reviews must NOT be used to build item text, otherwise the test
# review leaks into the item representation.
EXCLUDE_LAST_N = 2        # 0 = old (leaky) behaviour
SELECT_MODE    = os.environ.get("SELECT_MODE", "mmr")    # "mmr" | "random" | "all"  (ablation)
RANDOM_SEED    = 42

# ==== Speed / checkpoint settings ====
ENC_BATCH      = int(os.environ.get("ENC_BATCH", 1024))      # GPU encode batch (A100: 1024~2048)
ENC_CHUNK      = int(os.environ.get("ENC_CHUNK", 200_000))   # sentences per saved embedding chunk
ITEMS_PER_PART = int(os.environ.get("ITEMS_PER_PART", 2000)) # items per sentence/result part
N_WORKERS      = int(os.environ.get("N_WORKERS", os.cpu_count() or 1))
CACHE_DIR      = os.environ.get("MMR_CACHE", OUT_PATH.replace(".parquet", "_cache"))

# ==== Sentence Split / Clean (unchanged) ====
SEG = pysbd.Segmenter(language="en", clean=False)
_word = re.compile(r"\w+")

def clean(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "")
    t = re.sub(r"[^\S\r\n]+", " ", t)                   # collapse whitespace
    t = re.sub(r"[\x00-\x08\x0B-\x0C\x0E-\x1F]", "", t) # remove control chars (keep \r,\n)
    return t.strip()

def split_en(t: str) -> List[str]:
    return [s.strip() for s in SEG.segment(t) if s.strip()]

def toklen(s: str) -> int:
    return len(_word.findall(s))

def split_long(s: str, max_tokens: int) -> List[str]:
    if toklen(s) <= max_tokens: return [s]
    parts = re.split(r"([;:])", s)
    if toklen("".join(parts)) > max_tokens:
        parts = re.split(r"(,)", s)
    out, buf = [], []
    for p in parts:
        buf.append(p)
        if toklen("".join(buf)) >= max_tokens:
            out.append("".join(buf).strip()); buf = []
    if buf: out.append("".join(buf).strip())
    res = []
    for c in out:
        if toklen(c) > max_tokens:
            w = c.split()
            res += [" ".join(w[:max_tokens]), " ".join(w[max_tokens:])]
        else:
            res.append(c)
    return [x for x in res if x]

# ==== Step1: reviews -> sentences (per item, unchanged logic) ====
def reviews_to_sentences(df_item: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cache = {}  # text -> List[str] (분할 결과 캐시)
    def _likely_single_sentence(t: str) -> bool:
        if len(t) < 220:
            p = t.count('.') + t.count('!') + t.count('?')
            return p <= 1
        return False

    for r in df_item.itertuples(index=False):
        txt = clean(r.reviewText)
        if not txt:
            continue

        if txt in cache:
            sent_list = cache[txt]
        else:
            if _likely_single_sentence(txt):
                sent_list = [txt]
            else:
                sent_list = [s.strip() for s in SEG.segment(txt) if s.strip()]
            cache[txt] = sent_list

        sent_idx = 0
        for s in sent_list:
            if toklen(s) > MAX_TOK:
                pieces = split_long(s, MAX_TOK)
            else:
                pieces = [s]

            for piece in pieces:
                if toklen(piece) < MIN_TOK:
                    continue
                rows.append((r.asin, r.reviewerID, r.unixReviewTime, sent_idx, piece))
                sent_idx += 1

    return pd.DataFrame(rows, columns=["asin","reviewerID","unixReviewTime","sent_idx","sentence"])


# ==== Step3: dedup by cosine > DUP_THR (keep indices) ====
# Same greedy rule as the original: walk sentences in order and keep i
# iff its cosine to every already-kept sentence is <= thr.
def dedup_keep_ref(embs: np.ndarray, thr: float = DUP_THR) -> List[int]:
    """Original implementation (kept for verification)."""
    keep, K = [], None
    for i, e in enumerate(embs):
        if K is None:
            keep.append(i); K = e[None, :]
        else:
            sims = K @ e
            if (sims <= thr).all():
                keep.append(i); K = np.vstack([K, e])
    return keep

_TORCH = None
def _torch():
    global _TORCH
    if _TORCH is None:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False   # keep fp32 exact on A100
        torch.backends.cudnn.allow_tf32 = False
        _TORCH = torch
    return _TORCH

def dedup_keep(embs: np.ndarray, thr: float = DUP_THR, block: int = 2048) -> List[int]:
    n = len(embs)
    if n == 0:
        return []
    if n <= block:
        S = embs @ embs.T
        blocked = np.zeros(n, dtype=bool)
        keep = []
        for i in range(n):
            if not blocked[i]:
                keep.append(i)
                blocked |= S[i] > thr
        return keep
    # big item: block-wise on GPU (or CPU torch)
    torch = _torch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = torch.from_numpy(np.ascontiguousarray(embs)).to(dev)
    blocked = torch.zeros(n, dtype=torch.bool, device=dev)
    keep = []
    for s in range(0, n, block):
        e = min(s + block, n)
        bb = blocked[s:e].cpu().numpy().copy()
        Sb = (E[s:e] @ E[s:e].T).cpu().numpy()
        local = []
        for j in range(e - s):
            if not bb[j]:
                local.append(j)
                bb |= Sb[j] > thr
        keep.extend(s + j for j in local)
        if local and e < n:
            K = E[s + torch.tensor(local, device=dev)]
            for c in range(e, n, 65536):
                c2 = min(c + 65536, n)
                blocked[c:c2] |= ((K @ E[c:c2].T) > thr).any(0)
    return keep

# ==== Step4: recency weights (unchanged) ====
def recency_weights(ts_series: pd.Series) -> np.ndarray:
    # NOTE: unixReviewTime is in seconds but is parsed here without unit="s"
    # (as in the CIKM version), so the weights are effectively constant.
    # Kept unchanged so results stay comparable; see check_leakage notes.
    ts = pd.to_datetime(ts_series, errors="coerce", utc=True)
    now = pd.Timestamp.utcnow()
    days = (now - ts).dt.total_seconds() / 86400.0
    w = np.exp(-days.fillna(days.max()) / TAU_DAYS)
    w = (w - w.min()) / (w.max() - w.min() + 1e-9)
    return w.to_numpy(dtype=np.float32)

# ==== Step5: MMR select K sentences (unchanged) ====
def mmr_select(embs: np.ndarray, weights: np.ndarray, k: int, lam: float, diverge: float) -> List[int]:
    if len(embs) == 0: return []
    q = (embs * (weights[:, None] + 1e-6)).sum(axis=0)
    q = q / (np.linalg.norm(q) + 1e-12)                    # guard zero-norm
    sims_q = embs @ q
    selected: List[int] = []
    while len(selected) < min(k, len(embs)):
        if not selected:
            i = int(np.argmax(sims_q)); selected.append(i); continue
        sel = embs[selected]
        max_sim = (embs @ sel.T).max(axis=1)
        scores = lam * sims_q - (1 - lam) * max_sim
        scores[selected] = -1e9
        i = int(np.argmax(scores))
        # diversity guard
        if (embs[i] @ sel.T).max() > diverge:
            scores[i] = -1e9
            if scores.max() <= -1e8: break
            i = int(np.argmax(scores))
        selected.append(i)
    return selected


# ==== helpers ====
def _atomic_write(path, write_fn):
    tmp = path + ".tmp"
    write_fn(tmp)
    os.replace(tmp, path)

def _log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)

def load_reviews(in_path: str, out_path: str) -> pd.DataFrame:
    df = pd.read_parquet(in_path)[[
        "asin", "reviewerID", "unixReviewTime",
        "reviewText", "verified_purchase"
    ]]
    df["verified_purchase"] = df["verified_purchase"].astype(bool)

    # ---- drop each user's validation/test reviews (leakage fix) ----
    # The input comes from 3.data_preprocess.py, where rows are written
    # per user in chronological order, so the last N rows of a user are
    # exactly the validation/test interactions of the leave-one-out split.
    if EXCLUDE_LAST_N > 0:
        n_user = df.groupby("reviewerID", sort=False)["asin"].transform("size")
        pos_from_end = df.groupby("reviewerID", sort=False).cumcount(ascending=False)
        eval_mask = (n_user >= 3) & (pos_from_end < EXCLUDE_LAST_N)
        df[eval_mask][["reviewerID", "asin"]].to_parquet(
            out_path.replace(".parquet", "_eval_pairs.parquet"), index=False)
        print(f"[leakage fix] excluded {int(eval_mask.sum()):,} val/test reviews "
              f"out of {len(df):,}")
        df = df[~eval_mask].copy()
    return df


# ---- Stage A worker ----
def _split_part(args):
    part_id, items, path = args
    sent_frames, status = [], []
    for asin, g in items:
        if g["reviewText"].isna().all() or (g["reviewText"].str.len() == 0).all():
            status.append((asin, 0, 0)); continue          # skipped (not in output)
        sd = reviews_to_sentences(g)
        status.append((asin, 1, len(sd)))
        if len(sd):
            sent_frames.append(sd[["asin", "unixReviewTime", "sentence"]])
    sents = (pd.concat(sent_frames, ignore_index=True) if sent_frames
             else pd.DataFrame({"asin": pd.Series(dtype=object),
                                "unixReviewTime": pd.Series(dtype="int64"),
                                "sentence": pd.Series(dtype=object)}))
    with open(path + ".tmp", "wb") as f:
        pickle.dump({"status": status, "sents": sents}, f, protocol=4)
    os.replace(path + ".tmp", path)
    return part_id, len(sents)


def run(IN_PATH: str, OUT_PATH: str):
    print(f"**파켓 파일 경로:** {IN_PATH}")
    t0 = time.time()

    if os.environ.get("MMR_RESET") == "1" and os.path.isdir(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)

    # cache signature: wipe stale cache if input/config changed
    st = os.stat(IN_PATH)
    sig = {"in": os.path.abspath(IN_PATH), "size": st.st_size, "mtime": int(st.st_mtime),
           "excl": EXCLUDE_LAST_N, "min": MIN_TOK, "max": MAX_TOK,
           "ipp": ITEMS_PER_PART, "chunk": ENC_CHUNK}
    sig_path = os.path.join(CACHE_DIR, "signature.json")
    if os.path.exists(sig_path):
        with open(sig_path) as f:
            if json.load(f) != sig:
                _log("input/config changed -> clearing old cache")
                shutil.rmtree(CACHE_DIR); os.makedirs(CACHE_DIR)
    with open(sig_path, "w") as f:
        json.dump(sig, f)

    df = load_reviews(IN_PATH, OUT_PATH)

    # ---------- Stage A: sentence split ----------
    sdir = os.path.join(CACHE_DIR, "sents"); os.makedirs(sdir, exist_ok=True)
    groups = list(df.groupby("asin"))                      # sorted by asin, as original
    n_items = len(groups)
    n_parts = (n_items + ITEMS_PER_PART - 1) // ITEMS_PER_PART
    part_path = lambda p: os.path.join(sdir, f"part_{p:05d}.pkl")
    todo = [p for p in range(n_parts) if not os.path.exists(part_path(p))]
    _log(f"[A] items={n_items:,} parts={n_parts} (todo {len(todo)}) workers={N_WORKERS}")
    jobs = ((p, groups[p*ITEMS_PER_PART:(p+1)*ITEMS_PER_PART], part_path(p)) for p in todo)
    done = n_parts - len(todo)
    if todo:
        if N_WORKERS > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(N_WORKERS) as pool:
                for _ in pool.imap_unordered(_split_part, jobs):
                    done += 1
                    if done % 10 == 0 or done == n_parts:
                        _log(f"[A] {done}/{n_parts} parts")
        else:
            for j in jobs:
                _split_part(j); done += 1
                if done % 10 == 0 or done == n_parts:
                    _log(f"[A] {done}/{n_parts} parts")
    del groups, df

    status, sframes = [], []
    for p in range(n_parts):
        with open(part_path(p), "rb") as f:
            d = pickle.load(f)
        status += d["status"]; sframes.append(d["sents"])
    sents = pd.concat(sframes, ignore_index=True); del sframes
    _log(f"[A] sentences={len(sents):,}")

    # ---------- Stage B: embed unique sentences ----------
    edir = os.path.join(CACHE_DIR, "emb"); os.makedirs(edir, exist_ok=True)
    codes, uniq = pd.factorize(sents["sentence"], sort=False)
    uniq = list(uniq)
    n_u = len(uniq)
    n_chunks = (n_u + ENC_CHUNK - 1) // ENC_CHUNK
    chunk_path = lambda c: os.path.join(edir, f"chunk_{c:04d}.npy")
    todo = [c for c in range(n_chunks) if not os.path.exists(chunk_path(c))]
    _log(f"[B] unique sentences={n_u:,} chunks={n_chunks} (todo {len(todo)})")
    if todo:
        from sentence_transformers import SentenceTransformer
        torch = _torch()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _log(f"[B] device={dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
        for c in todo:
            tc = time.time()
            E = model.encode(uniq[c*ENC_CHUNK:(c+1)*ENC_CHUNK], batch_size=ENC_BATCH,
                             convert_to_numpy=True, normalize_embeddings=True,
                             show_progress_bar=False).astype(np.float32)
            _atomic_write(chunk_path(c), lambda t: np.save(open(t, "wb"), E))
            _log(f"[B] chunk {c+1}/{n_chunks} done ({time.time()-tc:.0f}s)")
        del model
    U = np.concatenate([np.load(chunk_path(c)) for c in range(n_chunks)]) if n_chunks \
        else np.zeros((0, 384), np.float32)
    del uniq

    # ---------- Stage C: dedup + MMR per item ----------
    mode_tag = SELECT_MODE if SELECT_MODE == "mmr" else f"{SELECT_MODE}_seed{RANDOM_SEED}"
    rdir = os.path.join(CACHE_DIR, f"res_{mode_tag}_k{K_REPS}"); os.makedirs(rdir, exist_ok=True)
    res_path = lambda p: os.path.join(rdir, f"part_{p:05d}.pkl")

    ts_all = sents["unixReviewTime"]
    sent_texts = sents["sentence"].to_numpy()
    counts = np.array([s[2] for s in status], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    rng = np.random.default_rng(RANDOM_SEED)

    out_rows = []
    for p in range(n_parts):
        lo, hi = p * ITEMS_PER_PART, min((p + 1) * ITEMS_PER_PART, n_items)
        if os.path.exists(res_path(p)):
            with open(res_path(p), "rb") as f:
                d = pickle.load(f)
            out_rows += d["rows"]; rng.bit_generator.state = d["rng"]
            continue
        rows = []
        for it in range(lo, hi):
            asin, ok, n = status[it]
            if not ok:
                continue
            if n == 0:
                rows.append((asin, [])); continue
            a, b = offsets[it], offsets[it + 1]
            texts = sent_texts[a:b]
            embs = U[codes[a:b]]

            keep_idx = dedup_keep(embs, DUP_THR)
            if len(keep_idx) == 0:
                rows.append((asin, [])); continue
            texts_k = [texts[i] for i in keep_idx]
            embs_k = embs[keep_idx]
            w = recency_weights(ts_all.iloc[a:b].iloc[keep_idx])

            if SELECT_MODE == "mmr":
                idx = mmr_select(embs_k, w, K_REPS, LAMBDA, DIVERGE)
            elif SELECT_MODE == "random":
                idx = sorted(rng.choice(len(texts_k), size=min(K_REPS, len(texts_k)), replace=False).tolist())
            elif SELECT_MODE == "all":
                idx = list(range(len(texts_k)))
            else:
                raise ValueError(SELECT_MODE)
            rows.append((asin, [texts_k[i] for i in idx]))
        with open(res_path(p) + ".tmp", "wb") as f:
            pickle.dump({"rows": rows, "rng": rng.bit_generator.state}, f, protocol=4)
        os.replace(res_path(p) + ".tmp", res_path(p))
        out_rows += rows
        if (p + 1) % 10 == 0 or p + 1 == n_parts:
            _log(f"[C] {p+1}/{n_parts} parts ({hi:,}/{n_items:,} items)")

    pd.DataFrame(out_rows, columns=["asin", "rep_sentences"]).to_parquet(OUT_PATH, index=False)
    _log(f"done in {(time.time()-t0)/60:.1f} min, items written={len(out_rows):,}")


# ==== Execute ====
if __name__ == "__main__":
    run(IN_PATH, OUT_PATH)
    print("Saved:", OUT_PATH)
