"""Does position t see the items after it? (CPU, no data needed, ~1 min)

SASRecBackbone called nn.MultiheadAttention without attn_mask (the mask line was
commented out) and Multi_CrossAttention only masks padding. Training uses the
seq-to-seq loss: the target at position t is the input item at t+1. Without a
causal mask the model can read that item directly, so training can be solved
by copying, which does not help at test time (the last position has nothing
after it).

Part 1: change only the item at position t+1 and see whether the output at
        position t changes.
Part 2: train plain SASRec on random sequences (nothing to learn). Without the
        mask the training loss still falls far below chance because it copies
        the next input; with --causal it stays near chance.

    python analysis/check_causal.py
"""
import os, sys
from types import SimpleNamespace
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.SASRec import SASRecBackbone, SASRec_seq   # noqa: E402
from models.utils import Multi_CrossAttention          # noqa: E402

torch.manual_seed(0)
dev = torch.device("cpu")


def args(causal):
    return SimpleNamespace(hidden_size=32, trm_num=2, num_heads=1, dropout_rate=0.0,
                           max_len=20, causal=causal)


def part1():
    L, t = 20, 10
    seqs = torch.randint(1, 50, (4, L))
    x = torch.randn(4, L, 32)
    x2 = x.clone(); x2[:, t + 1] = torch.randn(4, 32)           # change only position t+1
    seqs2 = seqs.clone(); seqs2[:, t + 1] = (seqs[:, t + 1] % 49) + 1
    print("Part 1: does output at position t change when only the item at t+1 changes?")
    for causal in (False, True):
        bb = SASRecBackbone(dev, args(causal)).eval()
        ca = Multi_CrossAttention(32, 32, 2, causal=causal).eval()
        with torch.no_grad():
            d_bb = (bb(x.clone(), seqs)[:, t] - bb(x2.clone(), seqs2)[:, t]).abs().max().item()
            d_ca = (ca(x, x, seqs)[:, t] - ca(x, x2, seqs2)[:, t]).abs().max().item()
        print(f"  causal={causal!s:5}  self-attention diff={d_bb:.4f}  cross-attention diff={d_ca:.4f}")


def part2(steps=300):
    n_item, L, bs = 500, 20, 128
    print(f"\nPart 2: SASRec on random sequences ({n_item} items, no pattern), BCE with 1 negative")
    print("  the sequences are random, so an honest model cannot beat 2*ln2 = 1.386 on this loss")
    for causal in (False, True):
        torch.manual_seed(0)
        m = SASRec_seq(0, n_item, dev, args(causal))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        pos_ids = torch.arange(1, L + 1).repeat(bs, 1)
        for step in range(steps):
            full = torch.randint(1, n_item + 1, (bs, L + 1))
            seq, pos = full[:, :-1], full[:, 1:]
            neg = torch.randint(1, n_item + 1, (bs, L))
            loss = m(seq, pos, neg, pos_ids)
            opt.zero_grad(); loss.backward(); opt.step()
        # held-out next-item ranking at the LAST position (what test measures)
        m.eval()
        with torch.no_grad():
            full = torch.randint(1, n_item + 1, (1000, L + 1))
            cand = torch.cat([full[:, -1:], torch.randint(1, n_item + 1, (1000, 100))], 1)
            logits = m.predict(full[:, :-1], cand, pos_ids[:1].repeat(1000, 1))
            rank = (logits[:, 1:] > logits[:, :1]).sum(1)
            hr10 = (rank < 10).float().mean().item()
        print(f"  causal={causal!s:5}  final train loss={loss.item():.3f}   test HR@10 (1+100 cands)={hr10:.3f} (random ≈ 0.099)")


if __name__ == "__main__":
    part1()
    part2()
