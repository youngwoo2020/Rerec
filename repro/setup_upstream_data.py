"""Put LLM-ESR's released preprocessed files (Google Drive id
1MpBUjCDLiFIEODTnopSCzDAnS8RzO9aV, linked from the upstream README) into
data/<ds>/handled/ of this checkout, under the TAG "ada" that run_experiments.py
expects, and check the dataset statistics against the paper (Table 3).

    python repro/setup_upstream_data.py <archive or extracted folder>

Use a separate clone for this (not the RERec working copy): data/beauty/handled
here is overwritten with upstream's Beauty.

Needed per dataset: inter.txt, itm_emb_np.pkl, pca64_itm_emb_np.pkl,
sim_user_100.pkl (usr_emb_np.pkl is copied too if present; training does not read it).
"""
import os, sys, shutil, pickle, tempfile, glob
import numpy as np

PAPER = {"yelp": (15720, 11383), "fashion": (9049, 4722), "beauty": (52204, 57289)}
NEED = ["inter.txt", "itm_emb_np.pkl", "pca64_itm_emb_np.pkl", "sim_user_100.pkl"]
OPTIONAL = ["usr_emb_np.pkl"]


def unpack(src):
    if os.path.isdir(src):
        return src
    out = tempfile.mkdtemp(prefix="llmesr_up_")
    shutil.unpack_archive(src, out)
    # archives inside the archive (e.g. one zip per dataset)
    for inner in glob.glob(os.path.join(out, "**", "*.zip"), recursive=True) + \
                 glob.glob(os.path.join(out, "**", "*.tar.gz"), recursive=True):
        shutil.unpack_archive(inner, os.path.splitext(inner)[0])
    return out


def find_dirs(root):
    """dataset name -> folder holding its inter.txt"""
    found = {}
    for p in glob.glob(os.path.join(root, "**", "inter.txt"), recursive=True):
        if "__MACOSX" in p:
            continue
        parts = [x.lower() for x in os.path.normpath(p).split(os.sep)]
        ds = next((d for d in PAPER if d in parts), None)
        if ds is None:
            print(f"[?] cannot tell the dataset of {p}; skipped")
            continue
        found[ds] = os.path.dirname(p)
    return found


def stats(inter):
    users, items, n = set(), set(), 0
    with open(inter) as f:
        for line in f:
            u, i = line.split()[:2]
            users.add(int(u)); items.add(int(i)); n += 1
    return len(users), len(items), n, max(items)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = unpack(sys.argv[1])
    found = find_dirs(root)
    if not found:
        os.system(f"find {root} -maxdepth 4 | head -50")
        sys.exit("no inter.txt found; the listing above shows what the archive holds")
    for ds, src in sorted(found.items()):
        dst = os.path.join("data", ds, "handled")
        os.makedirs(dst, exist_ok=True)
        miss = [f for f in NEED if not os.path.exists(os.path.join(src, f))]
        if miss:
            print(f"[{ds}] MISSING {miss} in {src}; skipped"); continue
        for f in NEED + OPTIONAL:
            if os.path.exists(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), os.path.join(dst, f))
        # run_experiments.py copies itm_emb_np_<TAG>.pkl / pca64_itm_emb_np_<TAG>.pkl into place
        shutil.copy(os.path.join(dst, "itm_emb_np.pkl"), os.path.join(dst, "itm_emb_np_ada.pkl"))
        shutil.copy(os.path.join(dst, "pca64_itm_emb_np.pkl"), os.path.join(dst, "pca64_itm_emb_np_ada.pkl"))
        nu, ni, n, imax = stats(os.path.join(dst, "inter.txt"))
        emb = pickle.load(open(os.path.join(dst, "itm_emb_np.pkl"), "rb"))
        pca = pickle.load(open(os.path.join(dst, "pca64_itm_emb_np.pkl"), "rb"))
        sim = pickle.load(open(os.path.join(dst, "sim_user_100.pkl"), "rb"))
        pu, pi = PAPER[ds]
        ok = "OK" if (nu, ni) == (pu, pi) else "DIFFERS FROM PAPER"
        print(f"[{ds}] users {nu} (paper {pu})  items {ni} (paper {pi})  interactions {n}  "
              f"avg len {n / nu:.2f}  -> {ok}")
        print(f"[{ds}] item emb {np.shape(emb)}  pca64 {np.shape(pca)}  sim users {np.shape(sim)}  max item id {imax}")
    print("done. Next: run_experiments.py with TAGS=ada (see repro/COLAB.md)")


if __name__ == "__main__":
    main()
