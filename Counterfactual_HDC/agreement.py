"""
Cross-method agreement: do different counterfactual algorithms identify the
SAME substructures on the same molecule, or different chemistry?

For each correctly-classified test molecule that ALL methods succeed on, we
compute the Jaccard overlap of the substructure sets returned by:
  - HDC greedy unbind
  - LogReg exact bit-flip greedy
  - MLP exact bit-flip greedy
  - GIN exact atom-mask greedy  (mapped back to ECFP bits via shared
                                 atom-environment lookup)

High Jaccard means the methods are explaining the same chemistry through
different geometries. Low Jaccard means each method's substructure ranking
is driven by *its own* inductive bias and the counterfactual sets are
explaining different chemistry. Either finding is informative for the paper.

We restrict to molecules correctly classified by every method, so the
agreement comparison is apples-to-apples (no method gets credit for
explaining a molecule another method got wrong).
"""
from __future__ import annotations
import os
import sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402
from molnet_utils.extract_molclr_views import (  # noqa: E402
    mol_to_data, load_molclr,
)

from Counterfactual_HDC.encoder import SubstructureEncoder
from Counterfactual_HDC.classifier import ProtoClassifier
from Counterfactual_HDC.explainer import greedy_unbind
from Counterfactual_HDC.logreg_baseline import exact_logreg_greedy
from Counterfactual_HDC.mlp_baseline import MLP, train_mlp, exact_bitflip_greedy as mlp_exact_bitflip
from Counterfactual_HDC.gin_baseline import (
    greedy_exact_gin, fingerprint_with_info, atoms_for_bit,
)

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


DATASETS = ["bbbp", "bace", "clintox"]
SEEDS_TO_RUN = [0, 1, 2, 3, 4]
SAMPLE_SIZE = 200
N_BITS = 1024
D_HV = 10000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def jaccard(a, b):
    A, B = set(a or []), set(b or [])
    if not A and not B: return 1.0
    return len(A & B) / max(len(A | B), 1)


def evaluate_dataset(name, seed=0, sample_size=SAMPLE_SIZE, verbose=True):
    # ---- load & encode -------------------------------------------------- #
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]; mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]

    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)

    encoder = SubstructureEncoder(n_bits=N_BITS, D=D_HV, seed=seed)
    bits_full = np.stack([encoder.fp_bits(m) for m in mols_k]).astype(np.float32)
    H_full = np.zeros((len(mols_k), D_HV), dtype=np.float32)
    raws_full = np.zeros((len(mols_k), D_HV), dtype=np.float32)
    actives_full = []
    for i, m in enumerate(mols_k):
        H, r, a = encoder.encode(m)
        H_full[i] = H; raws_full[i] = r; actives_full.append(a)

    # HDC
    clf_hdc = ProtoClassifier().fit(H_full[tr_full], y[tr_full])
    s_hdc_te = clf_hdc.score(H_full[te_full])
    pred_hdc_te = (s_hdc_te > 0).astype(int)
    auc_hdc = roc_auc_score(y[te_full], s_hdc_te)

    # LogReg
    Xtr = bits_full[tr_full]; ytr = y[tr_full]
    clf_lr = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf_lr.fit(Xtr, ytr)
    w_lr = clf_lr.coef_[0].astype(np.float64); b_lr = float(clf_lr.intercept_[0])
    s_lr_te = bits_full[te_full] @ w_lr + b_lr
    pred_lr_te = (s_lr_te > 0).astype(int)
    auc_lr = roc_auc_score(y[te_full], s_lr_te)

    # MLP
    torch.manual_seed(seed)
    Xtr_t = bits_full[tr_full]; ytr_t = y[tr_full]
    rng_np = np.random.default_rng(seed)
    perm = rng_np.permutation(len(Xtr_t))
    cut = int(0.85 * len(perm))
    mlp, _ = train_mlp(Xtr_t[perm[:cut]], ytr_t[perm[:cut]],
                       Xtr_t[perm[cut:]], ytr_t[perm[cut:]], seed=seed)
    with torch.no_grad():
        s_mlp_te = mlp(torch.from_numpy(bits_full[te_full]).to(DEVICE)).cpu().numpy()
    pred_mlp_te = (s_mlp_te > 0).astype(int)
    auc_mlp = roc_auc_score(y[te_full], s_mlp_te)

    # GIN encoder + logreg head (reuse the encode + train pipeline)
    gin = load_molclr().to(DEVICE).eval()
    data_objs = []
    for m in mols_k:
        d = mol_to_data(m)
        data_objs.append(d if (d is not None and d.edge_index.shape[1] > 0) else None)
    valid_mask = np.array([d is not None for d in data_objs], dtype=bool)
    embeddings = np.zeros((len(mols_k), 512), dtype=np.float32)
    with torch.no_grad():
        for i in range(len(mols_k)):
            if valid_mask[i]:
                d = data_objs[i].to(DEVICE)
                d.batch = torch.zeros(d.x.size(0), dtype=torch.long, device=DEVICE)
                h, _ = gin(d)
                embeddings[i] = h.squeeze(0).cpu().numpy()
    tr_keep = np.intersect1d(tr_full, np.where(valid_mask)[0])
    head_clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    head_clf.fit(embeddings[tr_keep], y[tr_keep])
    head_w = head_clf.coef_[0].astype(np.float32); head_b = float(head_clf.intercept_[0])
    s_gin_te = embeddings[te_full] @ head_w + head_b
    pred_gin_te = (s_gin_te > 0).astype(int)
    auc_gin = roc_auc_score(y[te_full], s_gin_te)

    if verbose:
        print(f"  AUCs:  HDC={auc_hdc:.3f}  LR={auc_lr:.3f}  "
              f"MLP={auc_mlp:.3f}  GIN={auc_gin:.3f}")

    # ---- pick molecules correctly classified by all four classifiers ---- #
    correct = (
        (pred_hdc_te == y[te_full]) &
        (pred_lr_te  == y[te_full]) &
        (pred_mlp_te == y[te_full]) &
        (pred_gin_te == y[te_full]) &
        valid_mask[te_full]
    )
    candidates_local = np.where(correct)[0]
    if verbose:
        print(f"  correctly classified by all 4: {len(candidates_local)}/{len(te_full)}")
    rng = np.random.default_rng(seed)
    if len(candidates_local) > sample_size:
        candidates_local = rng.choice(candidates_local, size=sample_size, replace=False)

    pairwise = {pair: [] for pair in [("hdc", "lr"), ("hdc", "mlp"),
                                       ("hdc", "gin"), ("lr", "mlp"),
                                       ("lr", "gin"), ("mlp", "gin")]}
    sizes = {k: [] for k in ["hdc", "lr", "mlp", "gin"]}
    successes = {k: 0 for k in ["hdc", "lr", "mlp", "gin"]}
    n_mol = 0

    for i_local in candidates_local:
        full_i = te_full[i_local]
        n_mol += 1
        # HDC
        rmv_hdc, _ = greedy_unbind(raws_full[full_i], actives_full[full_i],
                                    encoder, clf_hdc)
        if rmv_hdc is not None: successes["hdc"] += 1
        # LR
        rmv_lr, _ = exact_logreg_greedy(w_lr, b_lr, bits_full[full_i])
        if rmv_lr is not None: successes["lr"] += 1
        # MLP
        rmv_mlp, _ = mlp_exact_bitflip(mlp, bits_full[full_i])
        if rmv_mlp is not None: successes["mlp"] += 1
        # GIN
        mol = mols_k[full_i]
        d = data_objs[full_i]
        bits_one, bit_info = fingerprint_with_info(mol, n_bits=N_BITS, radius=2)
        active_bits = [b for b in np.flatnonzero(bits_one)
                       if atoms_for_bit(mol, b, bit_info)]
        rmv_gin, _ = greedy_exact_gin(gin, d, mol, bit_info, active_bits,
                                       head_w, head_b)
        if rmv_gin is not None: successes["gin"] += 1
        # log sizes
        for nm, rmv in [("hdc", rmv_hdc), ("lr", rmv_lr),
                         ("mlp", rmv_mlp), ("gin", rmv_gin)]:
            if rmv is not None:
                sizes[nm].append(len(rmv))
        # pairwise jaccard (only if both succeeded)
        sets = dict(hdc=rmv_hdc, lr=rmv_lr, mlp=rmv_mlp, gin=rmv_gin)
        for (a, bk) in pairwise:
            if sets[a] is not None and sets[bk] is not None:
                pairwise[(a, bk)].append(jaccard(sets[a], sets[bk]))
    return dict(
        sizes=sizes, successes=successes, n_mol=n_mol,
        pairwise=pairwise,
        aucs=dict(hdc=auc_hdc, lr=auc_lr, mlp=auc_mlp, gin=auc_gin),
    )


def main():
    import pickle
    print(f"Cross-method counterfactual agreement: {DATASETS}, "
          f"sample={SAMPLE_SIZE}, seeds={SEEDS_TO_RUN}\n")
    all_out = {}
    all_raw = {}
    for name in DATASETS:
        print(f"=== {name} ===")
        runs = []
        for s in SEEDS_TO_RUN:
            print(f"  seed={s}")
            runs.append(evaluate_dataset(name, seed=s))
        # aggregate across seeds: merge per-mol jaccards into one list per pair
        merged = dict(sizes={k: [] for k in ["hdc", "lr", "mlp", "gin"]},
                      successes={k: 0 for k in ["hdc", "lr", "mlp", "gin"]},
                      n_mol=0,
                      pairwise={p: [] for p in runs[0]["pairwise"]})
        for run in runs:
            for k in merged["sizes"]:
                merged["sizes"][k].extend(run["sizes"][k])
                merged["successes"][k] += run["successes"][k]
            merged["n_mol"] += run["n_mol"]
            for p in merged["pairwise"]:
                merged["pairwise"][p].extend(run["pairwise"][p])
        all_out[name] = merged
        all_raw[name] = runs
        r = merged
        print(f"\n  per-method |S| (mean ± std) on the {r['n_mol']} "
              f"co-correct mols:")
        for k in ["hdc", "lr", "mlp", "gin"]:
            ss = r["sizes"][k]
            if ss:
                print(f"    {k:>4}: |S|={np.mean(ss):.2f}±{np.std(ss, ddof=1):.2f}  "
                      f"success={r['successes'][k]}/{r['n_mol']}")
            else:
                print(f"    {k:>4}: no successes")
        print(f"\n  pairwise Jaccard (only molecules where both methods succeed):")
        for (a, bk), vals in r["pairwise"].items():
            if vals:
                print(f"    {a:>3} - {bk:<3}: {np.mean(vals):.3f}±{np.std(vals, ddof=1):.3f}  "
                      f"n_pairs={len(vals)}")
        print()

    print("\n======== AGREEMENT SUMMARY ========")
    print(f"{'dataset':>8} | " + " | ".join(f"{a}-{b}".rjust(8) for a, b in
        [("hdc","lr"),("hdc","mlp"),("hdc","gin"),("lr","mlp"),("lr","gin"),("mlp","gin")]))
    print("-" * 80)
    for name, r in all_out.items():
        cols = []
        for k in [("hdc","lr"),("hdc","mlp"),("hdc","gin"),
                  ("lr","mlp"),("lr","gin"),("mlp","gin")]:
            vals = r["pairwise"][k]
            cols.append(f"{np.mean(vals):.2f}" if vals else "  n/a ")
        print(f"{name:>8} | " + " | ".join(c.rjust(8) for c in cols))

    out_path = os.path.join(RESULTS_DIR, "agreement.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(summary=all_out, raw=all_raw,
                          datasets=DATASETS, seeds=SEEDS_TO_RUN,
                          sample_size=SAMPLE_SIZE), f)
    print(f"\nsaved raw results to {out_path}")


if __name__ == "__main__":
    main()
