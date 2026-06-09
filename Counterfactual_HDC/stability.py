"""
Stability of HDC unbind counterfactuals across item-memory random seeds.

Question: if we re-build the substructure encoder with a different Rademacher
seed for the item memory H_sub, does the SAME molecule get the SAME set of
removed substructures from greedy_unbind?

Why this matters: the substructure-bundle encoder uses a random projection
H_sub. If greedy_unbind's output depends heavily on the seed, the explanation
is "encoding-faithful" — it explains the random encoding, not the molecule.
If the outputs across seeds overlap heavily, the explanation is
"property-faithful" — it reflects something intrinsic to the model/property.

Procedure:
  1. For each dataset, encode all molecules under K item-memory seeds.
  2. Train a separate ProtoClassifier under each seed.
  3. For each correctly-classified test molecule (under EVERY seed), run
     greedy_unbind under each seed -> K removed-substructure sets per molecule.
  4. Report mean pairwise Jaccard similarity across seeds, per molecule
     and aggregated per dataset.

A high Jaccard (>0.5 say) means the same substructures are flagged across
seeds. A low Jaccard (<0.2) means the random encoding dominates.
"""
from __future__ import annotations
import os
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402

from Counterfactual_HDC.encoder import SubstructureEncoder
from Counterfactual_HDC.classifier import ProtoClassifier
from Counterfactual_HDC.explainer import greedy_unbind


DATASETS = ["bbbp", "bace", "clintox"]
SEEDS = [0, 1, 2, 3, 4]   # 5 item-memory seeds
SAMPLE_SIZE = 200         # molecules per dataset to test
D_HV = 10000
N_BITS = 1024
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def jaccard(a: list[int] | set[int], b: list[int] | set[int]) -> float:
    A, B = set(a), set(b)
    if not A and not B: return 1.0
    return len(A & B) / max(len(A | B), 1)


def pairwise_jaccards(sets: list[list[int]]) -> list[float]:
    K = len(sets)
    vals = []
    for i in range(K):
        for j in range(i + 1, K):
            vals.append(jaccard(sets[i], sets[j]))
    return vals


def run_dataset(name, seeds=SEEDS, sample_size=SAMPLE_SIZE, verbose=True):
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]; mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]
    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)

    # encode all molecules under EACH seed and train a classifier per seed
    enc_per_seed = {}
    clf_per_seed = {}
    raws_per_seed = {}
    actives_per_seed = {}
    preds_per_seed = {}
    for s in seeds:
        enc = SubstructureEncoder(n_bits=N_BITS, D=D_HV, seed=s)
        Hs, raws, actives = enc.encode_batch(mols_k)
        clf = ProtoClassifier().fit(Hs[tr_full], y[tr_full])
        te_scores = clf.score(Hs[te_full])
        te_preds = (te_scores > 0).astype(int)
        if verbose:
            auc = roc_auc_score(y[te_full], te_scores)
            print(f"  seed {s}: test AUC={auc:.3f}")
        enc_per_seed[s] = enc
        clf_per_seed[s] = clf
        raws_per_seed[s] = raws
        actives_per_seed[s] = actives
        preds_per_seed[s] = te_preds

    # pick test molecules CORRECTLY classified under EVERY seed
    correct_under_all = np.ones(len(te_full), dtype=bool)
    for s in seeds:
        correct_under_all &= (preds_per_seed[s] == y[te_full])
    eligible = te_full[correct_under_all]
    if verbose:
        print(f"  eligible (correct under all {len(seeds)} seeds): "
              f"{len(eligible)} / {len(te_full)}")

    rng = np.random.default_rng(0)
    if len(eligible) > sample_size:
        eligible = rng.choice(eligible, size=sample_size, replace=False)

    per_mol = []
    for i in eligible:
        removed_sets = []
        size_per_seed = []
        for s in seeds:
            rmv, _ = greedy_unbind(raws_per_seed[s][i], actives_per_seed[s][i],
                                    enc_per_seed[s], clf_per_seed[s])
            if rmv is None:
                size_per_seed.append(np.nan)
                continue
            removed_sets.append(rmv)
            size_per_seed.append(len(rmv))
        if len(removed_sets) < 2:
            continue
        jacc_pairs = pairwise_jaccards(removed_sets)
        per_mol.append(dict(
            mol_idx=int(i),
            seed_sizes=size_per_seed,
            mean_jaccard=float(np.mean(jacc_pairs)),
            max_jaccard=float(np.max(jacc_pairs)),
            min_jaccard=float(np.min(jacc_pairs)),
            removed_union=sorted(set().union(*[set(r) for r in removed_sets])),
            removed_intersection=sorted(set.intersection(*[set(r) for r in removed_sets])),
        ))
    return per_mol


def main():
    import pickle
    print(f"Stability across item-memory seeds {SEEDS}, "
          f"sample {SAMPLE_SIZE} mols/dataset, D_HV={D_HV}\n")
    all_summary = {}
    all_raw = {}
    for name in DATASETS:
        print(f"=== {name} ===")
        per_mol = run_dataset(name)
        if not per_mol:
            print("  no eligible molecules"); continue
        mean_jacc = float(np.mean([m["mean_jaccard"] for m in per_mol]))
        std_jacc = float(np.std([m["mean_jaccard"] for m in per_mol], ddof=1))
        intersection_size = float(np.mean([len(m["removed_intersection"]) for m in per_mol]))
        union_size = float(np.mean([len(m["removed_union"]) for m in per_mol]))
        size_mean = float(np.mean([np.nanmean(m["seed_sizes"]) for m in per_mol]))
        all_summary[name] = dict(
            n_mols=len(per_mol),
            mean_jaccard=mean_jacc, std_jaccard=std_jacc,
            mean_intersection=intersection_size,
            mean_union=union_size,
            mean_size=size_mean,
        )
        all_raw[name] = per_mol
        print(f"  n_eval={len(per_mol)}  mean |S|={size_mean:.2f}  "
              f"mean Jaccard={mean_jacc:.3f} ± {std_jacc:.3f}  "
              f"mean |intersection|={intersection_size:.2f}  "
              f"mean |union|={union_size:.2f}\n")

    print("\n======== STABILITY SUMMARY ========")
    print(f"{'dataset':>8} {'n':>4} {'|S|':>5} {'Jaccard':>10} "
          f"{'|inter|':>8} {'|union|':>8}")
    print("-" * 50)
    for name, m in all_summary.items():
        print(f"{name:>8} {m['n_mols']:>4} {m['mean_size']:>5.2f} "
              f"{m['mean_jaccard']:.3f}±{m['std_jaccard']:.3f} "
              f"{m['mean_intersection']:>8.2f} {m['mean_union']:>8.2f}")

    print("\nInterpretation:")
    print("  mean Jaccard > 0.5 -> counterfactuals are property-faithful (substructures")
    print("                       are recovered across encodings)")
    print("  mean Jaccard < 0.2 -> counterfactuals depend on the random encoding")
    print("  ratio intersection/union -> how much the explanation is invariant")

    out_path = os.path.join(RESULTS_DIR, "stability.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(summary=all_summary, raw=all_raw,
                          datasets=DATASETS, seeds=SEEDS,
                          sample_size=SAMPLE_SIZE), f)
    print(f"\nsaved raw results to {out_path}")


if __name__ == "__main__":
    main()
