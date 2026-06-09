"""
Evaluate counterfactual algorithms on BBBP / BACE / ClinTox.

Pipeline per dataset:
  1. Load molecules and labels.
  2. Encode with SubstructureEncoder (D=10k, ECFP4-1024).
  3. Scaffold split, fit ProtoClassifier on train.
  4. For each CORRECTLY-CLASSIFIED test molecule:
       - greedy_unbind     (HDC-native algorithm)
       - brute_force_min   (exhaustive over top-N candidates up to k_max)
       - random_baseline   (random removal)
     and record |S|, success flag, time, final score.
  5. Report sparsity, success rate, mean time.

Use sample_size to keep runtime reasonable while v3 paper-quality numbers
can be regenerated with larger samples.
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402

from Counterfactual_HDC.encoder import SubstructureEncoder
from Counterfactual_HDC.classifier import ProtoClassifier
from Counterfactual_HDC.explainer import (
    greedy_unbind, brute_force_min, random_baseline,
)


DATASETS = ["bbbp", "bace", "clintox"]
D_HV = 10000
N_BITS = 1024
SAMPLE_SIZE = 50          # number of correctly-classified test mols to explain
SEEDS_TO_RUN = [0, 1, 2]  # multi-seed for CIs
BRUTE_TOP_SINGLES = 15    # restrict brute pool to top-N by single-step delta
BRUTE_K_MAX = 3           # max subset size for exhaustive search


def evaluate_dataset(name, sample_size=SAMPLE_SIZE, seed=0, verbose=True):
    mols, smiles, Y, tasks = load_dataset(name)
    # use the first single-task label column (drop rows where it is NaN)
    col = Y[:, 0]
    mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]
    if verbose:
        print(f"  {name}: {len(mols_k)} valid+labeled mols  "
              f"(pos={y.sum()} neg={len(y)-y.sum()})")

    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)

    encoder = SubstructureEncoder(n_bits=N_BITS, D=D_HV, seed=seed)
    Hs, raws, actives = encoder.encode_batch(mols_k)

    clf = ProtoClassifier()
    clf.fit(Hs[tr_full], y[tr_full])

    test_scores = clf.score(Hs[te_full])
    test_preds = (test_scores > 0).astype(int)
    test_auc = roc_auc_score(y[te_full], test_scores)
    test_acc = (test_preds == y[te_full]).mean()
    if verbose:
        print(f"  test AUC={test_auc:.3f}  acc={test_acc:.3f}")

    # pick correctly-classified test molecules
    correct_idx = te_full[test_preds == y[te_full]]
    if len(correct_idx) > sample_size:
        rng = np.random.default_rng(seed)
        correct_idx = rng.choice(correct_idx, size=sample_size, replace=False)

    results = {
        "greedy": dict(success=[], sizes=[], rel_sizes=[], scores=[], times=[]),
        "brute":  dict(success=[], sizes=[], rel_sizes=[], scores=[], times=[]),
        "random": dict(success=[], sizes=[], rel_sizes=[], scores=[], times=[]),
    }
    for i in correct_idx:
        n_active = len(actives[i])
        for algo_name, algo in [
            ("greedy", lambda: greedy_unbind(raws[i], actives[i], encoder, clf)),
            ("brute",  lambda: brute_force_min(raws[i], actives[i], encoder, clf,
                                               k_max=BRUTE_K_MAX,
                                               top_singles=BRUTE_TOP_SINGLES)),
            ("random", lambda: random_baseline(raws[i], actives[i], encoder, clf,
                                               seed=seed)),
        ]:
            t0 = time.perf_counter()
            removed, final = algo()
            dt = time.perf_counter() - t0
            results[algo_name]["times"].append(dt)
            if removed is None:
                results[algo_name]["success"].append(False)
                results[algo_name]["sizes"].append(np.nan)
                results[algo_name]["rel_sizes"].append(np.nan)
                results[algo_name]["scores"].append(np.nan)
            else:
                results[algo_name]["success"].append(True)
                results[algo_name]["sizes"].append(len(removed))
                results[algo_name]["rel_sizes"].append(len(removed) / max(n_active, 1))
                results[algo_name]["scores"].append(final)
    return dict(name=name, test_auc=test_auc, test_acc=test_acc,
                n_eval=len(correct_idx), results=results)


def aggregate(seed_runs):
    """Aggregate metrics across seeds; report mean ± std."""
    agg = {}
    for algo in ["greedy", "brute", "random"]:
        succ_means, size_means, time_means = [], [], []
        for run in seed_runs:
            r = run["results"][algo]
            succ_means.append(float(np.mean(r["success"])))
            sizes_ok = [s for s, ok in zip(r["sizes"], r["success"]) if ok]
            size_means.append(float(np.mean(sizes_ok)) if sizes_ok else float("nan"))
            time_means.append(float(np.mean(r["times"])))
        agg[algo] = dict(
            success_mean=float(np.mean(succ_means)),
            success_std=float(np.std(succ_means, ddof=1)) if len(succ_means) > 1 else 0.0,
            size_mean=float(np.nanmean(size_means)),
            size_std=float(np.nanstd(size_means, ddof=1)) if len(size_means) > 1 else 0.0,
            time_mean=float(np.mean(time_means)),
            time_std=float(np.std(time_means, ddof=1)) if len(time_means) > 1 else 0.0,
        )
    return agg


def main():
    print(f"Counterfactual evaluation: {DATASETS}, D_HV={D_HV}, N_BITS={N_BITS}, "
          f"sample={SAMPLE_SIZE}, seeds={SEEDS_TO_RUN}\n")
    all_summary = {}
    for name in DATASETS:
        print(f"=== {name} ===")
        seed_runs = []
        for s in SEEDS_TO_RUN:
            print(f" seed={s}")
            seed_runs.append(evaluate_dataset(name, seed=s))
        agg = aggregate(seed_runs)
        all_summary[name] = dict(seed_runs=seed_runs, agg=agg)
        print(f"\n{name} aggregated over {len(SEEDS_TO_RUN)} seeds:")
        for algo, m in agg.items():
            print(f"  {algo:>7}: success={m['success_mean']:.3f}±{m['success_std']:.3f}  "
                  f"size={m['size_mean']:.2f}±{m['size_std']:.2f}  "
                  f"time={m['time_mean']*1000:.1f}±{m['time_std']*1000:.1f} ms")
        print()

    print("\n======== SUMMARY TABLE ========")
    print(f"{'dataset':>8} {'algo':>7} | {'success':>10} {'avg |S|':>9} {'time (ms)':>11}")
    print("-" * 55)
    for name, info in all_summary.items():
        for algo, m in info["agg"].items():
            print(f"{name:>8} {algo:>7} | "
                  f"{m['success_mean']:>5.3f}±{m['success_std']:.3f}  "
                  f"{m['size_mean']:>4.2f}±{m['size_std']:.2f}  "
                  f"{m['time_mean']*1000:>6.1f}±{m['time_std']*1000:.1f}")


if __name__ == "__main__":
    main()
