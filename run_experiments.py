"""Resumable Base / RERec training runs (replaces looping over experiments/*.bash).

Each (TAG, seed) is one run of main.py with the settings of
experiments/beauty.bash. A finished run leaves results/<dataset>/<TAG>/seed<seed>.log
containing a "[TEST]" line; rerunning this script skips those, so after a
Colab disconnect just run it again (an interrupted run restarts from epoch 0).

    python run_experiments.py                       # TAGS=s,s_s2_s3_s4  SEEDS=42,43,44
    TAGS=s_s2 SEEDS=42 python run_experiments.py
    python run_experiments.py --summary             # only print the results table

Extra knobs (all optional; the defaults reproduce the earlier runs):
    RUN=causal EXTRA_ARGS="--causal" python run_experiments.py
        RUN names a separate results folder results/<dataset>/<RUN>/<TAG>/ so
        new settings never mix with old logs; EXTRA_ARGS go to main.py.
    MODEL_NAME=sasrec TAGS=s RUN=causal EXTRA_ARGS="--causal" python run_experiments.py
        plain ID-only SASRec baseline (the TAG only satisfies the file check).
Each finished run also leaves seed<N>_ranks.npz (per-user test ranks) next
to its log, for analysis/breakdown.py.

Epoch-level resume: while a seed trains, its full training state is saved
after every epoch to results/.../<TAG>/seed<N>.resume.pt (on Drive, next to
the log). If Colab disconnects, run the same cell again: the unfinished seed
continues from the epoch after the last saved one (its log is appended to,
not overwritten). The file is deleted when the seed finishes. RESUME=0
turns this off (an interrupted seed then restarts from epoch 0 as before).

TAG is the suffix of data/<dataset>/handled/itm_emb_np_<TAG>.pkl made by
8.item_embedding.py (PARTS=s -> "s", PARTS=s,s2,s3,s4 -> "s_s2_s3_s4").
"""
import os, re, sys, shutil, pickle, subprocess, statistics

DATASET = os.environ.get("DATASET", "beauty")
TAGS = [t for t in os.environ.get("TAGS", "s,s_s2_s3_s4").split(",") if t]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44").split(",") if s]
MODEL = os.environ.get("MODEL_NAME", "llmesr_sasrec")
H = f"data/{DATASET}/handled"
RUN = os.environ.get("RUN", "")
EXTRA = os.environ.get("EXTRA_ARGS", "").split()
RES = os.path.join(f"results/{DATASET}", RUN, MODEL) if (RUN or MODEL != "llmesr_sasrec") else f"results/{DATASET}"

# settings from experiments/beauty.bash. BATCH / EPOCHS / PATIENCE / TS_USER /
# TS_ITEM override them (the LLM-ESR upstream reproduction in repro/ uses the
# upstream values: batch 128, 200 epochs, per-dataset thresholds).
E = os.environ.get
ARGS = ["--dataset", DATASET, "--model_name", MODEL, "--hidden_size", "64",
        "--train_batch_size", E("BATCH", "512"), "--max_len", "200", "--gpu_id", "0",
        "--num_workers", E("NUM_WORKERS", str(min(2, os.cpu_count() or 1))),
        "--num_train_epochs", E("EPOCHS", "50"), "--patience", E("PATIENCE", "20"),
        "--ts_user", E("TS_USER", "9"), "--ts_item", E("TS_ITEM", "4"), "--freeze", "--log",
        "--user_sim_func", "kd", "--alpha", "0.1", "--use_cross_att"]

RESUME = os.environ.get("RESUME", "1") != "0"

TEST_RE = re.compile(r"\[TEST\].*")

def log_path(tag, seed):
    return os.path.join(RES, tag, f"seed{seed}.log")

def resume_path(tag, seed):
    return os.path.join(RES, tag, f"seed{seed}.resume.pt")

def test_line(path):
    if not os.path.exists(path):
        return None
    m = TEST_RE.findall(open(path, encoding="utf-8", errors="ignore").read())
    return m[-1] if m else None

def prepare_embeddings(tag):
    """Put this TAG's item embedding (and its PCA, cached per TAG) in place."""
    src = os.path.join(H, f"itm_emb_np_{tag}.pkl")
    if not os.path.exists(src):
        sys.exit(f"missing {src}: run 8.item_embedding.py with the matching PARTS first")
    shutil.copy(src, os.path.join(H, "itm_emb_np.pkl"))
    p64, p128 = os.path.join(H, f"pca64_itm_emb_np_{tag}.pkl"), os.path.join(H, f"pca_itm_emb_np_{tag}.pkl")
    missing = [(n, p) for n, p in ((64, p64), (128, p128)) if not os.path.exists(p)]
    if missing:     # only the missing ones, so a released pca64 file is never replaced
        from sklearn.decomposition import PCA          # same as data/pca.py
        X = pickle.load(open(src, "rb"))
        for n, p in missing:
            pickle.dump(PCA(n_components=n).fit_transform(X), open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
        print(f"[pca] {tag} done", flush=True)
    shutil.copy(p64, os.path.join(H, "pca64_itm_emb_np.pkl"))
    shutil.copy(p128, os.path.join(H, "pca_itm_emb_np.pkl"))

def summary():
    print(f"\n=== {DATASET} / {MODEL} {RUN} {' '.join(EXTRA)} ===")
    for tag in TAGS:
        vals = {}
        for seed in SEEDS:
            line = test_line(log_path(tag, seed))
            status = line.split("] ", 1)[1] if line else "not finished"
            if line:
                text = open(log_path(tag, seed), encoding="utf-8", errors="ignore").read()
                best = re.findall(r"The best epoch is (\d+)", text)
                n_eval = len(set(re.findall(r"\[EVAL\] epoch=(-?\d+)", text)))  # a resumed run may log an epoch twice
                status += f"  (best epoch {best[-1] if best else '?'}, {n_eval} epochs trained)"
            print(f"{tag:>14} seed{seed}: {status}")
            if line:
                for k, v in re.findall(r"(\S+@\d+)=([\d.]+)", line):
                    vals.setdefault(k, []).append(float(v))
        for k, v in vals.items():
            sd = statistics.stdev(v) if len(v) > 1 else 0.0
            print(f"{tag:>14} {k}: mean {statistics.mean(v):.5f} ± {sd:.5f} (n={len(v)})")

def main():
    if "--summary" in sys.argv:
        return summary()
    for tag in TAGS:
        todo = [s for s in SEEDS if not test_line(log_path(tag, s))]
        if not todo:
            print(f"[skip] {tag}: all seeds done", flush=True); continue
        prepare_embeddings(tag)
        os.makedirs(os.path.join(RES, tag), exist_ok=True)
        for seed in todo:
            lp = log_path(tag, seed)
            print(f"[run] {tag} seed{seed} -> {lp}", flush=True)
            ck = f"{RUN + '_' if RUN else ''}{tag}_seed{seed}"
            cmd = [sys.executable, "-u", "main.py", *ARGS, *EXTRA, "--seed", str(seed),
                   "--check_path", ck]
            rp = resume_path(tag, seed)
            resuming = RESUME and os.path.exists(rp)
            if RESUME:
                cmd += ["--resume_file", rp]
            if resuming:
                print(f"   resuming from {rp}", flush=True)
            with open(lp + ".part", "a" if resuming else "w", encoding="utf-8") as f:
                if resuming:
                    f.write("\n===== resumed after a disconnect =====\n"); f.flush()
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in p.stdout:
                    f.write(line); f.flush()
                    if "[TEST]" in line or "Error" in line or "Traceback" in line:
                        print("   ", line.rstrip(), flush=True)
                p.wait()
            if p.returncode == 0 and test_line(lp + ".part"):
                os.replace(lp + ".part", lp)
                for x in (rp, rp + ".tmp"):
                    if os.path.exists(x):
                        os.remove(x)
                rk = os.path.join("saved", DATASET, MODEL, ck, "test_ranks.npz")
                if os.path.exists(rk):
                    shutil.copy(rk, os.path.join(RES, tag, f"seed{seed}_ranks.npz"))
                print(f"[done] {tag} seed{seed}", flush=True)
            else:
                tail = open(lp + ".part", encoding="utf-8", errors="ignore").read().splitlines()[-25:]
                print("\n".join(tail))
                hint = " (killed by a signal: usually out of RAM)" if p.returncode < 0 else ""
                sys.exit(f"[fail] {tag} seed{seed} (exit {p.returncode}{hint}); see {lp}.part")
    summary()

if __name__ == "__main__":
    main()
