"""
CONTROL (referee hardening): demonstrate the *mechanism* behind LogReg's
counterfactual non-existence, rather than merely asserting it.

Claim in the paper (Sec. existence): the linear model fails to find a
counterfactual for some molecules because its score is monotone under bit
removals -- once every flip-ward bit is removed, the score cannot move
further, and if it has not crossed the boundary, no counterfactual exists.

This is *checkable directly*. For a linear score f(x) = w.x + b on a binary
fingerprint x (active bits = 1), removing any subset of active bits can move
the score by at most the sum of the flip-ward weights. The most flip-ward
score reachable by ANY subset removal is therefore:

  pred0 = 1 (want s <= 0):  s_min = s0 - sum_{j active, w_j > 0} w_j
  pred0 = 0 (want s  > 0):  s_max = s0 - sum_{j active, w_j < 0} w_j

A counterfactual EXISTS  iff  this extreme crosses the boundary. Because the
greedy removes bits in flip-ward order, greedy is in fact OPTIMAL for the
linear model, so:

  * every greedy FAILURE should coincide with "extreme does not cross 0"
    (failure is structural, not a greedy-suboptimality artifact), and
  * every greedy SUCCESS should coincide with "extreme crosses 0".

We verify both, per dataset, pooled over the 5 seeds. This converts the
asserted mechanism into a verified one and simultaneously shows greedy is
optimal for LR (so the existence gap vs HDC is not an algorithmic artifact).

Run:  python -m Counterfactual_HDC.control_existence
"""
from __future__ import annotations
import os
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402
from Counterfactual_HDC.encoder import SubstructureEncoder  # noqa: E402
from Counterfactual_HDC.logreg_baseline import exact_logreg_greedy  # noqa: E402

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

DATASETS = ["bbbp", "bace", "clintox"]
SEEDS = [0, 1, 2, 3, 4]
SAMPLE_SIZE = 200
N_BITS = 1024


def extreme_reachable_score(s0, w, x_active_bits, pred0):
    """Most flip-ward score reachable by removing any subset of active bits."""
    w_active = w[x_active_bits]
    if pred0 == 1:          # want score down
        return s0 - w_active[w_active > 0].sum()
    else:                   # want score up
        return s0 - w_active[w_active < 0].sum()


def eval_dataset(name, seed):
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]; mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]
    enc = SubstructureEncoder(n_bits=N_BITS, D=10000, seed=seed)
    bits = np.stack([enc.fp_bits(m) for m in mols_k]).astype(np.float32)
    tr, te, _ = scaffold_split(smiles_k, train_frac=0.6)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(bits[tr], y[tr])
    w = clf.coef_[0].astype(np.float64); b = float(clf.intercept_[0])
    s_te = bits[te] @ w + b
    pred = (s_te > 0).astype(int)
    correct = np.where(pred == y[te])[0]
    rng = np.random.default_rng(seed)
    if len(correct) > SAMPLE_SIZE:
        correct = rng.choice(correct, size=SAMPLE_SIZE, replace=False)

    rows = []  # (greedy_success, extreme_crosses, extreme_score, pred0)
    for i in correct:
        x = bits[te][i]
        active = np.flatnonzero(x)
        s0 = float(x @ w + b); pred0 = int(s0 > 0)
        rmv, _ = exact_logreg_greedy(w, b, x)
        greedy_succ = rmv is not None
        s_ext = extreme_reachable_score(s0, w, active, pred0)
        crosses = (s_ext <= 0) if pred0 == 1 else (s_ext > 0)
        rows.append((greedy_succ, bool(crosses), float(s_ext), pred0))
    return rows


def main():
    print("CONTROL: LogReg counterfactual EXISTENCE mechanism")
    print("Does greedy-failure coincide with 'no subset removal crosses the boundary'?\n")
    for name in DATASETS:
        all_rows = []
        for s in SEEDS:
            all_rows.extend(eval_dataset(name, s))
        succ = np.array([r[0] for r in all_rows])
        cross = np.array([r[1] for r in all_rows])
        n = len(all_rows)
        n_fail = int((~succ).sum())
        # consistency: greedy_succ == extreme_crosses for every molecule?
        agree = int((succ == cross).sum())
        # of the FAILURES, how many are explained by non-crossing extreme?
        fail_nocross = int(((~succ) & (~cross)).sum())
        # of the SUCCESSES, how many have a crossing extreme (sanity)?
        succ_cross = int((succ & cross).sum())
        # how far above the boundary do failures sit (margin that cannot be closed)?
        fail_ext = np.array([r[2] for r in all_rows if not r[0]])
        print(f"[{name}]  n={n}  greedy success={succ.mean():.3f}  failures={n_fail}")
        print(f"   greedy_success == extreme_crosses (per-mol agreement): "
              f"{agree}/{n} = {agree/n:.3f}")
        print(f"   of {n_fail} failures, {fail_nocross} have a NON-crossing extreme "
              f"({(fail_nocross/n_fail if n_fail else 1.0):.3f}) "
              f"-> failure is structural, not greedy-suboptimality")
        print(f"   of successes, {succ_cross}/{int(succ.sum())} have a crossing extreme")
        if n_fail:
            print(f"   failed molecules' best-reachable score: mean={fail_ext.mean():+.3f} "
                  f"(stays on original side; cannot reach 0)")
        print()


if __name__ == "__main__":
    main()
