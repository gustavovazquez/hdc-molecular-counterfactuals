"""
MLP baseline for the linear-approximation gap experiment.

We train a small MLP on ECFP 1024-bit fingerprints and compute counterfactuals
two ways:

  EXACT BIT-FLIP GREEDY
      At each step, for every active bit j, set bit j -> 0, re-evaluate the
      MLP, and keep the bit-flip that most moves the score toward flipping.
      Repeat until prediction flips. (Equivalent of greedy_unbind for the MLP.)

  GRADIENT GREEDY
      At each step, compute df/dx at the current bit vector. The predicted
      score change from setting active bit j to 0 is delta_j = -df/dx_j
      (since the delta is -1 for that coordinate). Pick the argmax in the
      flipping direction, set the bit to 0, check the EXACT score, stop on
      flip. (Equivalent of linear_saliency_greedy for the MLP.)

The gap |S|(gradient) - |S|(exact) measures how much the linear approximation
costs on a non-linear classifier. We then compare this MLP gap to the HDC gap
from baselines.py — the central claim of the paper is that the HDC algebraic
advantage is more conceptual than quantitative on this shallow HDC classifier,
but should be more pronounced on classifiers with more non-linearities. This
script tests that claim.

MLP architecture is intentionally small: 1024 -> 128 -> 64 -> 2, ReLU, dropout
0.2. We are not trying to beat SOTA; we want a comparable accuracy classifier
on the SAME features so the counterfactual comparison is apples-to-apples.
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402

from Counterfactual_HDC.encoder import SubstructureEncoder

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


DATASETS = ["bbbp", "bace", "clintox"]
SEEDS_TO_RUN = [0, 1, 2, 3, 4]
SAMPLE_SIZE = 200
N_BITS = 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


class MLP(nn.Module):
    def __init__(self, in_dim=N_BITS, hidden1=128, hidden2=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X_tr, y_tr, X_val, y_val, epochs=80, batch=128, lr=1e-3,
              weight_decay=1e-4, seed=0):
    torch.manual_seed(seed)
    model = MLP().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xtr = torch.from_numpy(X_tr.astype(np.float32))
    ytr = torch.from_numpy(y_tr.astype(np.float32))
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch, shuffle=True)
    Xv = torch.from_numpy(X_val.astype(np.float32)).to(DEVICE)
    best_auc = -1; best_state = None; patience = 15; bad = 0
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            sv = torch.sigmoid(model(Xv)).cpu().numpy()
        try:
            auc = roc_auc_score(y_val, sv)
        except Exception:
            auc = float("nan")
        if auc > best_auc:
            best_auc = auc; bad = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_auc


def score(model, x):
    """Score = logit (positive class). x is (N, D) or (D,) numpy."""
    model.eval()
    if x.ndim == 1:
        xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return float(model(xt).cpu().item())
    xt = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    with torch.no_grad():
        return model(xt).cpu().numpy()


def score_grad(model, x):
    """Return (score, gradient). x is 1D numpy bit vector."""
    model.eval()
    xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(DEVICE).requires_grad_(True)
    s = model(xt)
    s.backward()
    g = xt.grad.detach().cpu().numpy().squeeze(0)
    return float(s.item()), g


def exact_bitflip_greedy(model, x_bits, decision_thresh=0.0):
    """Greedy bit-flip using exact MLP score at every step."""
    x = x_bits.astype(np.float32).copy()
    active = list(np.flatnonzero(x))
    if not active: return None, None
    s0 = score(model, x)
    pred0 = int(s0 > decision_thresh)
    sign_dir = -1.0 if pred0 == 1 else +1.0
    removed = []
    raw = x.copy()
    while active:
        # try setting each active bit to 0
        best_j = None; best_delta = -np.inf; best_score = None
        for j in active:
            raw[j] = 0.0
            s = score(model, raw)
            raw[j] = 1.0  # restore
            delta = sign_dir * (s - s0)
            if delta > best_delta:
                best_delta = delta; best_j = j; best_score = s
        raw[best_j] = 0.0
        removed.append(int(best_j))
        active.remove(best_j)
        s0 = best_score
        if int(s0 > decision_thresh) != pred0:
            return removed, float(s0)
    return None, None


def gradient_greedy(model, x_bits, decision_thresh=0.0):
    """Greedy bit removal using local gradient × removal as the ranking."""
    x = x_bits.astype(np.float32).copy()
    active = list(np.flatnonzero(x))
    if not active: return None, None
    s0 = score(model, x)
    pred0 = int(s0 > decision_thresh)
    sign_dir = -1.0 if pred0 == 1 else +1.0
    removed = []
    raw = x.copy()
    while active:
        s_cur, grad = score_grad(model, raw)
        # predicted score change from setting bit j to 0: -grad[j] * 1 (raw change = -1)
        # we want sign_dir * (delta_score) to be maximised
        pred_flip = sign_dir * (-grad[active])
        local_best = int(np.argmax(pred_flip))
        j = active[local_best]
        raw[j] = 0.0
        removed.append(int(j))
        active.remove(j)
        s_new = score(model, raw)
        if int(s_new > decision_thresh) != pred0:
            return removed, float(s_new)
    return None, None


def evaluate_dataset(name, seed=0, sample_size=SAMPLE_SIZE, verbose=True):
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]; mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]
    encoder = SubstructureEncoder(n_bits=N_BITS, D=10000, seed=seed)
    bits = np.stack([encoder.fp_bits(m) for m in mols_k]).astype(np.float32)

    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)
    Xtr, ytr = bits[tr_full], y[tr_full]
    Xte, yte = bits[te_full], y[te_full]
    # validation split from train (for early stopping)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Xtr))
    cut = int(0.85 * len(perm))
    Xtr_t, Xtr_v = Xtr[perm[:cut]], Xtr[perm[cut:]]
    ytr_t, ytr_v = ytr[perm[:cut]], ytr[perm[cut:]]

    model, val_auc = train_mlp(Xtr_t, ytr_t, Xtr_v, ytr_v, seed=seed)
    sc_te = score(model, Xte)
    pred_te = (sc_te > 0).astype(int)
    test_auc = roc_auc_score(yte, sc_te)
    acc = float((pred_te == yte).mean())
    if verbose:
        print(f"  MLP: val_auc={val_auc:.3f}  test_auc={test_auc:.3f}  acc={acc:.3f}")

    # sample correctly classified
    correct_idx = np.where(pred_te == yte)[0]
    if len(correct_idx) > sample_size:
        correct_idx = rng.choice(correct_idx, size=sample_size, replace=False)

    res = {k: dict(success=[], sizes=[], times=[]) for k in ["exact", "gradient"]}
    for i in correct_idx:
        x = Xte[i]
        # exact bit-flip
        t0 = time.perf_counter()
        rmv, _ = exact_bitflip_greedy(model, x)
        res["exact"]["times"].append(time.perf_counter() - t0)
        res["exact"]["success"].append(rmv is not None)
        res["exact"]["sizes"].append(len(rmv) if rmv is not None else np.nan)
        # gradient
        t0 = time.perf_counter()
        rmv, _ = gradient_greedy(model, x)
        res["gradient"]["times"].append(time.perf_counter() - t0)
        res["gradient"]["success"].append(rmv is not None)
        res["gradient"]["sizes"].append(len(rmv) if rmv is not None else np.nan)

    return dict(test_auc=test_auc, n_eval=len(correct_idx), results=res)


def aggregate(runs):
    agg = {}
    for algo in ["exact", "gradient"]:
        succ, sizes, times = [], [], []
        for r in runs:
            succ.append(float(np.mean(r["results"][algo]["success"])))
            sok = [s for s, ok in zip(r["results"][algo]["sizes"],
                                       r["results"][algo]["success"]) if ok]
            sizes.append(float(np.mean(sok)) if sok else float("nan"))
            times.append(float(np.mean(r["results"][algo]["times"])))
        agg[algo] = dict(
            success_mean=float(np.mean(succ)),
            success_std=float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
            size_mean=float(np.nanmean(sizes)),
            size_std=float(np.nanstd(sizes, ddof=1)) if len(sizes) > 1 else 0.0,
            time_mean=float(np.mean(times)),
            time_std=float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        )
    agg["mlp_auc_mean"] = float(np.mean([r["test_auc"] for r in runs]))
    agg["mlp_auc_std"] = float(np.std([r["test_auc"] for r in runs], ddof=1)) \
                            if len(runs) > 1 else 0.0
    return agg


def main():
    import pickle
    print(f"MLP baseline (linear-approximation gap test). "
          f"Device={DEVICE}, sample={SAMPLE_SIZE}, seeds={SEEDS_TO_RUN}\n")
    all_summary = {}
    all_raw = {}
    for name in DATASETS:
        print(f"=== {name} ===")
        runs = []
        for s in SEEDS_TO_RUN:
            print(f"  seed={s}")
            runs.append(evaluate_dataset(name, seed=s))
        agg = aggregate(runs)
        all_summary[name] = agg
        all_raw[name] = runs
        e = agg["exact"]; g = agg["gradient"]
        gap = g["size_mean"] - e["size_mean"]
        print(f"\n  MLP test AUC: {agg['mlp_auc_mean']:.3f} ± {agg['mlp_auc_std']:.3f}")
        print(f"  exact    : success={e['success_mean']:.3f}±{e['success_std']:.3f}  "
              f"|S|={e['size_mean']:.2f}±{e['size_std']:.2f}  "
              f"time={e['time_mean']*1000:.1f} ms")
        print(f"  gradient : success={g['success_mean']:.3f}±{g['success_std']:.3f}  "
              f"|S|={g['size_mean']:.2f}±{g['size_std']:.2f}  "
              f"time={g['time_mean']*1000:.1f} ms")
        print(f"  GAP (gradient - exact) = {gap:+.2f} substructures\n")

    print("\n======== MLP COUNTERFACTUAL COMPARISON ========")
    hdr = (f"{'dataset':>8} {'MLP AUC':>8} | {'exact |S|':>10} {'grad |S|':>10} "
           f"{'gap':>6} | {'time(ms)':>9} ")
    print(hdr); print("-" * len(hdr))
    for name, m in all_summary.items():
        e = m["exact"]; g = m["gradient"]
        gap = g["size_mean"] - e["size_mean"]
        print(f"{name:>8} {m['mlp_auc_mean']:>8.3f} | "
              f"{e['size_mean']:>4.2f}±{e['size_std']:.2f}  "
              f"{g['size_mean']:>4.2f}±{g['size_std']:.2f}  "
              f"{gap:>+6.2f} | "
              f"e={e['time_mean']*1000:.1f} / g={g['time_mean']*1000:.1f}")

    out_path = os.path.join(RESULTS_DIR, "mlp_baseline.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(summary=all_summary, raw=all_raw,
                          datasets=DATASETS, seeds=SEEDS_TO_RUN,
                          sample_size=SAMPLE_SIZE), f)
    print(f"\nsaved raw results to {out_path}")


if __name__ == "__main__":
    main()
