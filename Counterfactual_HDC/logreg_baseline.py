"""
ECFP + LogReg baseline for counterfactual sparsity comparison.

The critical question a reviewer will ask: a logistic regression on ECFP bits
*already* has an exact unbind — for a linear classifier f(x) = w·x + b,
"remove bit j" is exact subtraction f(x - e_j) = f(x) - w_j. So LogReg has
the algebraic property HDC claims as its advantage, for free.

If HDC's counterfactual is sparser than LogReg's, the substructure-bundle
encoder is buying something concrete (e.g., the prototype geometry captures
substructure interactions that the linear LogReg cannot). If they're
similar, the algebraic-unbind story is mostly about the *encoder choice*
in HDC, not about an HDC-specific algebra advantage.

Algorithm. Train LogReg on scaffold-split train fold. For each correctly-
classified test molecule:
  s_0 = w · x + b
  pred_0 = (s_0 > 0)
  At each step, for every active bit j, predicted score change from
    flipping bit j: 1->0 is delta_j = -w_j.
  Pick j with the largest flip-direction delta.
  Flip the bit (set to 0).
  Update score = s - w_j.
  If sign flips, stop.

By construction, this is identical to gradient-greedy and to exact-bit-flip
greedy: for a linear model, the gradient IS the exact change. We therefore
report a single algorithm; the "gap" with gradient is zero by definition.

We use the same datasets and scaffold split as the rest of the paper, plus
3 random projection seeds (for fair comparison — though LogReg doesn't have
random projections, we use the seed for the val/sample selection).
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402

from Counterfactual_HDC.encoder import SubstructureEncoder


DATASETS = ["bbbp", "bace", "clintox"]
SEEDS_TO_RUN = [0, 1, 2, 3, 4]
SAMPLE_SIZE = 200
N_BITS = 1024
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def exact_logreg_greedy(w, b, x_bits):
    """Greedy bit-removal on a LogReg classifier f(x) = w·x + b."""
    x = x_bits.astype(np.float32).copy()
    active = list(np.flatnonzero(x))
    if not active: return None, None
    s = float(x @ w + b)
    pred0 = int(s > 0)
    sign_dir = -1.0 if pred0 == 1 else +1.0
    removed = []
    while active:
        idx = np.asarray(active, dtype=np.int64)
        # predicted score change for flipping bit j (1->0) is -w[j]
        # flip-direction component = sign_dir * (-w[j])
        delta = sign_dir * (-w[idx])
        local = int(np.argmax(delta))
        j = active[local]
        # apply
        x[j] = 0.0
        s = s - float(w[j])
        removed.append(int(j))
        active.remove(j)
        if int(s > 0) != pred0:
            return removed, float(s)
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
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(Xtr, ytr)
    w = clf.coef_[0].astype(np.float64)
    b = float(clf.intercept_[0])

    s_te = Xte @ w + b
    pred_te = (s_te > 0).astype(int)
    test_auc = roc_auc_score(yte, s_te)
    acc = float((pred_te == yte).mean())
    if verbose:
        print(f"  LogReg: test AUC={test_auc:.3f}  acc={acc:.3f}")

    correct = np.where(pred_te == yte)[0]
    rng = np.random.default_rng(seed)
    if len(correct) > sample_size:
        correct = rng.choice(correct, size=sample_size, replace=False)

    results = dict(success=[], sizes=[], times=[])
    for i in correct:
        t0 = time.perf_counter()
        rmv, _ = exact_logreg_greedy(w, b, Xte[i])
        results["times"].append(time.perf_counter() - t0)
        results["success"].append(rmv is not None)
        results["sizes"].append(len(rmv) if rmv is not None else np.nan)
    return dict(test_auc=test_auc, n_eval=len(correct), results=results)


def aggregate(runs):
    succ, sizes, times = [], [], []
    for r in runs:
        succ.append(float(np.mean(r["results"]["success"])))
        sok = [s for s, ok in zip(r["results"]["sizes"], r["results"]["success"]) if ok]
        sizes.append(float(np.mean(sok)) if sok else float("nan"))
        times.append(float(np.mean(r["results"]["times"])))
    return dict(
        test_auc_mean=float(np.mean([r["test_auc"] for r in runs])),
        test_auc_std=float(np.std([r["test_auc"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        success_mean=float(np.mean(succ)),
        success_std=float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
        size_mean=float(np.nanmean(sizes)),
        size_std=float(np.nanstd(sizes, ddof=1)) if len(sizes) > 1 else 0.0,
        time_mean=float(np.mean(times)),
        time_std=float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
    )


def main():
    import pickle
    print(f"LogReg baseline (ECFP + linear logistic) counterfactual sparsity.")
    print(f"sample={SAMPLE_SIZE}, seeds={SEEDS_TO_RUN}\n")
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
        print(f"\n  LogReg test AUC: {agg['test_auc_mean']:.3f} ± {agg['test_auc_std']:.3f}")
        print(f"  exact bit-flip greedy: success={agg['success_mean']:.3f}±{agg['success_std']:.3f}  "
              f"|S|={agg['size_mean']:.2f}±{agg['size_std']:.2f}  "
              f"time={agg['time_mean']*1000:.2f}±{agg['time_std']*1000:.2f} ms\n")

    print("\n======== LOGREG COUNTERFACTUAL ========")
    hdr = (f"{'dataset':>8} {'AUC':>6} | {'success':>11} {'|S|':>11} {'time (ms)':>10}")
    print(hdr); print("-" * len(hdr))
    for name, m in all_summary.items():
        print(f"{name:>8} {m['test_auc_mean']:>6.3f} | "
              f"{m['success_mean']:.3f}±{m['success_std']:.3f}  "
              f"{m['size_mean']:>4.2f}±{m['size_std']:.2f}  "
              f"{m['time_mean']*1000:.2f}±{m['time_std']*1000:.2f}")

    out_path = os.path.join(RESULTS_DIR, "logreg_baseline.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(summary=all_summary, raw=all_raw,
                          datasets=DATASETS, seeds=SEEDS_TO_RUN,
                          sample_size=SAMPLE_SIZE), f)
    print(f"\nsaved raw results to {out_path}")


if __name__ == "__main__":
    main()
