"""ART: Aspect-bridged Review Transfer on a SASRec backbone.

Item representation (used for the input sequence AND for scoring, as in SASRec):

    e_i = E_id[i] + gate(n_i) * f(side_i)

  side_i  frozen side features of item i, chosen with --art_feats:
            profile       aspect profile from art/05_build_profiles.py
                          (--art_profile picks the file: loo_shrink, temporal_obs, loo_revemb, ...)
            meta          metadata text embedding (data/<ds>/handled/itm_emb_np.pkl, i.e. the
                          TAG that run_experiments.py put in place)
            meta+profile  both, concatenated
  f       2-layer MLP to hidden_size
  n_i     usable reviews of item i under the protocol (art/count_<proto>.npy)
  gate    --art_gate none     1
          --art_gate count    sigmoid(a - b * log(1 + n_i)), a, b learned per dimension;
                              lets the model lean on side information for items
                              with little evidence (tail) and on E_id for head items
          --art_gate learned  sigmoid(W [E_id[i]; f(side_i)])  (FAERec-style, ablation)

With --art_feats meta and --art_gate none this is "SASRec + metadata text",
the fair same-architecture baseline for the profile variants.
"""
import os
import pickle

import numpy as np
import torch
import torch.nn as nn

from models.SASRec import SASRec_seq


def _load_rows(path, item_num):
    X = np.asarray(pickle.load(open(path, "rb")), dtype=np.float32)
    assert len(X) == item_num, f"{path}: {len(X)} rows, expected {item_num} items"
    # row 0 = padding, row item_num+1 = mask token
    return np.vstack([np.zeros((1, X.shape[1]), np.float32), X, np.zeros((1, X.shape[1]), np.float32)])


class ART_SASRec(SASRec_seq):

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        H = args.hidden_size
        base = os.path.join("data", args.dataset, "handled")
        feats = []
        if "meta" in args.art_feats:
            feats.append(_load_rows(os.path.join(base, "itm_emb_np.pkl"), item_num))
        if "profile" in args.art_feats:
            feats.append(_load_rows(os.path.join(base, "art", f"profile_{args.art_profile}.pkl"), item_num))
        if not feats:
            raise ValueError(f"--art_feats {args.art_feats}")
        side = np.concatenate(feats, axis=1)
        self.side_emb = nn.Embedding.from_pretrained(torch.tensor(side), freeze=True)
        d = side.shape[1]
        self.side_proj = nn.Sequential(nn.Linear(d, max(H, min(4 * H, d))), nn.GELU(),
                                       nn.Linear(max(H, min(4 * H, d)), H))

        self.gate_type = args.art_gate
        proto = args.art_profile.split("_")[0] if "profile" in args.art_feats else args.split
        cnt_path = os.path.join(base, "art", f"count_{proto}.npy")
        if self.gate_type != "none" and not os.path.exists(cnt_path):
            raise FileNotFoundError(f"{cnt_path} (run art/05_build_profiles.py)")
        cnt = np.load(cnt_path).astype(np.float32) if os.path.exists(cnt_path) else np.zeros(item_num + 1, np.float32)
        cnt = np.concatenate([cnt[: item_num + 1], np.zeros(1, np.float32)])
        self.register_buffer("log_cnt", torch.log1p(torch.tensor(cnt)))
        if self.gate_type == "count":
            self.gate_a = nn.Parameter(torch.zeros(H))
            self.gate_b = nn.Parameter(torch.full((H,), 0.5))
        elif self.gate_type == "learned":
            self.gate_net = nn.Linear(2 * H, H)

        self.filter_init_modules = ["side_emb", "gate_a", "gate_b"]
        self._init_weights()

    def _get_embedding(self, log_seqs):
        e_id = self.item_emb(log_seqs)
        e_side = self.side_proj(self.side_emb(log_seqs))
        if self.gate_type == "none":
            gate = 1.0
        elif self.gate_type == "count":
            gate = torch.sigmoid(self.gate_a - self.gate_b * self.log_cnt[log_seqs].unsqueeze(-1))
        else:
            gate = torch.sigmoid(self.gate_net(torch.cat([e_id, e_side], dim=-1)))
        return e_id + gate * e_side
