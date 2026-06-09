"""
Comparison: exact-unbind vs linear-saliency vs random vs brute-force vs hybrid.

Linear-saliency is the natural "gradient × input" interpretability baseline on
the SAME HDC classifier: it ranks candidate substructure removals by the
LINEAR approximation of score change (∇f · (-H_sub[j])), then greedily removes
the highest-ranked candidate until the EXACT prediction flips.

Exact greedy_unbind re-evaluates the EXACT score for each candidate at every
step. The difference between the two is exactly the "approximation error"
that gradient-based interpretability incurs when applied to a non-linear
(sign-quantized) classifier.

Hypothesis: linear-saliency produces larger |S| than exact unbind because the
linear approximation breaks at sign transitions of the bipolar HV.

Hybrid (brute then greedy) is the practical recommendation: brute first
(k≤3, finds the truly minimal set when it exists), fall back to greedy
(always succeeds with modest |S|).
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
from Counterfactual_HDC.classifier import ProtoClassifier
from Counterfactual_HDC.explainer import (
    greedy_unbind, brute_force_min, random_baseline,
    linear_saliency_greedy, hybrid_brute_then_greedy,
)


DATASETS = ["bbbp", "bace", "clintox"]
D_HV = 10000
N_BITS = 1024
SAMPLE_SIZE = 200
SEEDS_TO_RUN = [0, 1, 2, 3, 4]
BRUTE_TOP_SINGLES = 15
BRUTE_K_MAX = 3
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_dataset(name, sample_size=SAMPLE_SIZE, seed=0, verbose=True):
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]; mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]
    if verbose:
        print(f"  {name}: {len(mols_k)} valid+labeled  "
              f"(pos={y.sum()} neg={len(y)-y.sum()})")
    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)
    encoder = SubstructureEncoder(n_bits=N_BITS, D=D_HV, seed=seed)
    Hs, raws, actives = encoder.encode_batch(mols_k)
    clf = ProtoClassifier().fit(Hs[tr_full], y[tr_full])
    te_scores = clf.score(Hs[te_full])
    te_preds = (te_scores > 0).astype(int)
    if verbose:
        print(f"  test AUC={roc_auc_score(y[te_full], te_scores):.3f}  "
              f"acc={(te_preds == y[te_full]).mean():.3f}")
    correct_idx = te_full[te_preds == y[te_full]]
    rng = np.random.default_rng(seed)
    if len(correct_idx) > sample_size:
        correct_idx = rng.choice(correct_idx, size=sample_size, replace=False)

    res = {k: dict(success=[], sizes=[], times=[]) for k in
           ["greedy", "linear_sal", "brute", "random", "hybrid"]}
    hybrid_used_brute = []

    for i in correct_idx:
        # exact greedy (our method)
        t0 = time.perf_counter()
        rmv, _ = greedy_unbind(raws[i], actives[i], encoder, clf)
        res["greedy"]["times"].append(time.perf_counter() - t0)
        res["greedy"]["success"].append(rmv is not None)
        res["greedy"]["sizes"].append(len(rmv) if rmv is not None else np.nan)

        # linear-saliency baseline
        t0 = time.perf_counter()
        rmv, _ = linear_saliency_greedy(raws[i], actives[i], encoder, clf)
        res["linear_sal"]["times"].append(time.perf_counter() - t0)
        res["linear_sal"]["success"].append(rmv is not None)
        res["linear_sal"]["sizes"].append(len(rmv) if rmv is not None else np.nan)

        # brute force
        t0 = time.perf_counter()
        rmv, _ = brute_force_min(raws[i], actives[i], encoder, clf,
                                  k_max=BRUTE_K_MAX, top_singles=BRUTE_TOP_SINGLES)
        res["brute"]["times"].append(time.perf_counter() - t0)
        res["brute"]["success"].append(rmv is not None)
        res["brute"]["sizes"].append(len(rmv) if rmv is not None else np.nan)

        # random
        t0 = time.perf_counter()
        rmv, _ = random_baseline(raws[i], actives[i], encoder, clf, seed=seed)
        res["random"]["times"].append(time.perf_counter() - t0)
        res["random"]["success"].append(rmv is not None)
        res["random"]["sizes"].append(len(rmv) if rmv is not None else np.nan)

        # hybrid brute-then-greedy
        t0 = time.perf_counter()
        used, rmv, _ = hybrid_brute_then_greedy(
            raws[i], actives[i], encoder, clf,
            k_max=BRUTE_K_MAX, top_singles=BRUTE_TOP_SINGLES)
        res["hybrid"]["times"].append(time.perf_counter() - t0)
        res["hybrid"]["success"].append(rmv is not None)
        res["hybrid"]["sizes"].append(len(rmv) if rmv is not None else np.nan)
        hybrid_used_brute.append(used == "brute")
    res["_hybrid_brute_frac"] = float(np.mean(hybrid_used_brute))
    return res


def aggregate(runs):
    agg = {}
    for algo in ["greedy", "linear_sal", "brute", "random", "hybrid"]:
        succ, sizes, times = [], [], []
        for r in runs:
            succ.append(float(np.mean(r[algo]["success"])))
            sok = [s for s, ok in zip(r[algo]["sizes"], r[algo]["success"]) if ok]
            sizes.append(float(np.mean(sok)) if sok else float("nan"))
            times.append(float(np.mean(r[algo]["times"])))
        agg[algo] = dict(
            success_mean=float(np.mean(succ)),
            success_std=float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
            size_mean=float(np.nanmean(sizes)),
            size_std=float(np.nanstd(sizes, ddof=1)) if len(sizes) > 1 else 0.0,
            time_mean=float(np.mean(times)),
            time_std=float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        )
    agg["_hybrid_brute_frac"] = float(np.mean([r["_hybrid_brute_frac"] for r in runs]))
    return agg


def main():
    import pickle
    print(f"Counterfactual baselines: {DATASETS}, sample={SAMPLE_SIZE}, "
          f"seeds={SEEDS_TO_RUN}\n")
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
        print(f"\n  hybrid: brute succeeded on {agg['_hybrid_brute_frac']*100:.1f}% of mols\n")

    print("\n======== COUNTERFACTUAL ALGORITHM COMPARISON ========")
    hdr = (f"{'dataset':>8} {'algorithm':>12} | {'success':>11} "
           f"{'|S|':>10} {'time (ms)':>11}")
    print(hdr); print("-" * len(hdr))
    for name, m in all_summary.items():
        for algo in ["greedy", "linear_sal", "brute", "random", "hybrid"]:
            a = m[algo]
            print(f"{name:>8} {algo:>12} | "
                  f"{a['success_mean']:.3f}±{a['success_std']:.3f}  "
                  f"{a['size_mean']:>4.2f}±{a['size_std']:.2f}  "
                  f"{a['time_mean']*1000:>5.1f}±{a['time_std']*1000:.1f}")
        print()

    print("Notes:")
    print(" - greedy (exact unbind): our method")
    print(" - linear_sal: ranks by linear approximation of score change at each step")
    print(" - brute: exhaustive over top-15 singles up to k=3")
    print(" - random: random removal until flip")
    print(" - hybrid: brute first, fall back to greedy if brute fails")

    out_path = os.path.join(RESULTS_DIR, "baselines.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(summary=all_summary, raw=all_raw,
                          datasets=DATASETS, sample_size=SAMPLE_SIZE,
                          seeds=SEEDS_TO_RUN), f)
    print(f"\nsaved raw results to {out_path}")


if __name__ == "__main__":
    main()
