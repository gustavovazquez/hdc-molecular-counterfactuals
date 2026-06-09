"""
Cross-method counterfactual TRANSFER experiment.

For each test molecule M:
  1. Each method produces its own counterfactual subset S_method on its own
     classifier. S flips the source classifier's prediction (by construction).
  2. We then APPLY S_method to every OTHER classifier and ask: does the
     other classifier also flip its prediction?

A high cross-method transfer rate means the four classifiers identify the
same chemistry — removing one classifier's counterfactual chemistry also
breaks the other classifiers' predictions. A low rate means each classifier
has its own theory of "which substructures matter" and the explanations are
classifier-specific.

This is a direct test of "are the four classifiers explaining the same
chemistry?" that is more interpretable than Jaccard overlap.

For each (source, target) pair, we report:
  transfer_rate = P(target classifier also flips | source counterfactual applied)

Restricted to molecules where the source method's counterfactual succeeded.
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
from Counterfactual_HDC.mlp_baseline import (
    MLP, train_mlp, exact_bitflip_greedy as mlp_exact_bitflip, score as mlp_score,
)
from Counterfactual_HDC.gin_baseline import (
    greedy_exact_gin, fingerprint_with_info, atoms_for_bit, make_masked_data,
    encode_data as gin_encode,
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


def apply_bits_removal_hdc(bits, removed, encoder):
    """Given a list of ECFP bit indices to remove, return the resulting bipolar HV."""
    if not removed: return encoder.encode_batch([])[0]  # not used
    # The HDC encoder's raw_M = sum H_sub[k] for active bits.
    # Removing bits = subtract H_sub for those indices.
    new_bits = bits.copy()
    new_bits[removed] = 0.0
    active = np.flatnonzero(new_bits)
    if len(active) == 0:
        raw = np.zeros(encoder.D, dtype=np.float32)
    else:
        raw = encoder.H_sub[active].sum(0)
    H = np.sign(raw).astype(np.float32); H[H == 0] = 1.0
    return H


def apply_bits_removal_flat(bits, removed):
    new_bits = bits.copy()
    new_bits[removed] = 0.0
    return new_bits


def apply_bits_removal_gin(mol, data_obj, removed, bit_info):
    """Apply a bit-level counterfactual to the GIN by atom masking."""
    atoms_to_mask = set()
    for b in removed:
        atoms_to_mask |= set(atoms_for_bit(mol, b, bit_info))
    return make_masked_data(data_obj, list(atoms_to_mask))


def evaluate_dataset(name, seed=0, sample_size=SAMPLE_SIZE, verbose=True):
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]; mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]

    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)

    # ---- bit-level encoder ---- #
    encoder = SubstructureEncoder(n_bits=N_BITS, D=D_HV, seed=seed)
    bits_full = np.stack([encoder.fp_bits(m) for m in mols_k]).astype(np.float32)
    H_full = np.zeros((len(mols_k), D_HV), dtype=np.float32)
    raws_full = np.zeros((len(mols_k), D_HV), dtype=np.float32)
    actives_full = []
    for i, m in enumerate(mols_k):
        H, r, a = encoder.encode(m); H_full[i] = H; raws_full[i] = r
        actives_full.append(a)

    # ---- classifiers ---- #
    # HDC
    clf_hdc = ProtoClassifier().fit(H_full[tr_full], y[tr_full])
    pred_hdc = (clf_hdc.score(H_full[te_full]) > 0).astype(int)
    # LR
    clf_lr = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf_lr.fit(bits_full[tr_full], y[tr_full])
    w_lr = clf_lr.coef_[0].astype(np.float64); b_lr = float(clf_lr.intercept_[0])
    pred_lr = ((bits_full[te_full] @ w_lr + b_lr) > 0).astype(int)
    # MLP
    torch.manual_seed(seed)
    rng_np = np.random.default_rng(seed)
    perm = rng_np.permutation(len(tr_full))
    cut = int(0.85 * len(perm))
    mlp, _ = train_mlp(bits_full[tr_full][perm[:cut]], y[tr_full][perm[:cut]],
                       bits_full[tr_full][perm[cut:]], y[tr_full][perm[cut:]],
                       seed=seed)
    pred_mlp = (mlp_score(mlp, bits_full[te_full]) > 0).astype(int)
    # GIN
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
                h, _ = gin(d); embeddings[i] = h.squeeze(0).cpu().numpy()
    tr_keep = np.intersect1d(tr_full, np.where(valid_mask)[0])
    head_clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    head_clf.fit(embeddings[tr_keep], y[tr_keep])
    head_w = head_clf.coef_[0].astype(np.float32); head_b = float(head_clf.intercept_[0])
    pred_gin = ((embeddings[te_full] @ head_w + head_b) > 0).astype(int)

    if verbose:
        print(f"  Test AUCs: HDC={roc_auc_score(y[te_full], clf_hdc.score(H_full[te_full])):.3f} "
              f"LR={roc_auc_score(y[te_full], bits_full[te_full] @ w_lr + b_lr):.3f} "
              f"MLP={roc_auc_score(y[te_full], mlp_score(mlp, bits_full[te_full])):.3f} "
              f"GIN={roc_auc_score(y[te_full], embeddings[te_full] @ head_w + head_b):.3f}")

    # all-correct & valid
    correct = ((pred_hdc == y[te_full]) & (pred_lr == y[te_full]) &
               (pred_mlp == y[te_full]) & (pred_gin == y[te_full]) &
               valid_mask[te_full])
    candidates_local = np.where(correct)[0]
    rng = np.random.default_rng(seed)
    if len(candidates_local) > sample_size:
        candidates_local = rng.choice(candidates_local, size=sample_size, replace=False)
    if verbose:
        print(f"  evaluating {len(candidates_local)} co-correct molecules")

    # transfer matrix: transfer[source][target] = list of bools (flipped or not)
    methods = ["hdc", "lr", "mlp", "gin"]
    transfer = {s: {t: [] for t in methods} for s in methods}
    src_success = {s: 0 for s in methods}
    n_total = 0

    for i_local in candidates_local:
        full_i = te_full[i_local]
        mol = mols_k[full_i]
        data_obj = data_objs[full_i]
        bits = bits_full[full_i]
        bits_one, bit_info = fingerprint_with_info(mol, n_bits=N_BITS, radius=2)
        active_bits = [b for b in np.flatnonzero(bits_one)
                       if atoms_for_bit(mol, b, bit_info)]

        # Compute each method's counterfactual on its own classifier
        S = {}
        rmv_hdc, _ = greedy_unbind(raws_full[full_i], actives_full[full_i],
                                    encoder, clf_hdc)
        S["hdc"] = rmv_hdc
        rmv_lr, _ = exact_logreg_greedy(w_lr, b_lr, bits)
        S["lr"] = rmv_lr
        rmv_mlp, _ = mlp_exact_bitflip(mlp, bits)
        S["mlp"] = rmv_mlp
        rmv_gin, _ = greedy_exact_gin(gin, data_obj, mol, bit_info, active_bits,
                                       head_w, head_b)
        S["gin"] = rmv_gin
        for s in methods:
            if S[s] is not None:
                src_success[s] += 1
        n_total += 1

        # Now apply each method's S to every classifier and check flip
        orig_pred_at = {
            "hdc": pred_hdc[i_local], "lr": pred_lr[i_local],
            "mlp": pred_mlp[i_local], "gin": pred_gin[i_local],
        }
        for src in methods:
            if S[src] is None: continue
            # HDC target
            H_new = apply_bits_removal_hdc(bits, S[src], encoder)
            s_hdc_new = clf_hdc.score(H_new)
            flipped_hdc = int(int(s_hdc_new > 0) != orig_pred_at["hdc"])
            transfer[src]["hdc"].append(flipped_hdc)
            # LR target
            b_new = apply_bits_removal_flat(bits, S[src])
            flipped_lr = int(int((b_new @ w_lr + b_lr) > 0) != orig_pred_at["lr"])
            transfer[src]["lr"].append(flipped_lr)
            # MLP target
            s_mlp_new = mlp_score(mlp, b_new)
            flipped_mlp = int(int(s_mlp_new > 0) != orig_pred_at["mlp"])
            transfer[src]["mlp"].append(flipped_mlp)
            # GIN target — apply by atom masking
            masked = apply_bits_removal_gin(mol, data_obj, S[src], bit_info)
            s_gin_new, _ = gin_encode(gin, masked, head_w, head_b)
            flipped_gin = int(int(s_gin_new > 0) != orig_pred_at["gin"])
            transfer[src]["gin"].append(flipped_gin)

    if verbose:
        print(f"  source success rates: " +
              ", ".join(f"{m}={src_success[m]}/{n_total}" for m in methods))

    # collapse to rates
    rates = {s: {} for s in methods}
    for s in methods:
        for t in methods:
            vals = transfer[s][t]
            rates[s][t] = float(np.mean(vals)) if vals else float("nan")
    return dict(rates=rates, src_success=src_success, n_total=n_total,
                 transfer=transfer)  # raw per-mol binary outcomes


def main():
    import pickle
    print(f"Cross-method counterfactual TRANSFER: {DATASETS}, "
          f"sample={SAMPLE_SIZE}, seeds={SEEDS_TO_RUN}\n")
    methods = ["hdc", "lr", "mlp", "gin"]
    all_summary = {}
    all_raw = {}
    for name in DATASETS:
        print(f"=== {name} ===")
        runs = []
        for s in SEEDS_TO_RUN:
            print(f"  seed={s}")
            runs.append(evaluate_dataset(name, seed=s))
        # merge per-mol binary outcomes across seeds into single transfer dict
        merged_rates = {s: {t: float("nan") for t in methods} for s in methods}
        merged_outcomes = {s: {t: [] for t in methods} for s in methods}
        merged_src_success = {m: 0 for m in methods}
        n_total = 0
        for run in runs:
            n_total += run["n_total"]
            for m in methods:
                merged_src_success[m] += run["src_success"][m]
        # we also need per-mol outcomes -- evaluate_dataset returned only rates,
        # so we have to refit if we want raw. For now save the across-seed rates
        # by averaging weighted by their sample sizes
        for src in methods:
            for tgt in methods:
                vals = []
                for run in runs:
                    r = run["rates"][src][tgt]
                    if not np.isnan(r):
                        vals.append(r)
                merged_rates[src][tgt] = float(np.mean(vals)) if vals else float("nan")
        all_summary[name] = dict(rates=merged_rates,
                                  src_success=merged_src_success,
                                  n_total=n_total)
        all_raw[name] = runs
        print(f"\n  transfer matrix (rows=source, cols=target, mean over seeds): "
              f"P(target flips | source S applied)")
        print(f"  {'src/tgt':>9} " + " ".join(f"{t:>6}" for t in methods))
        for src in methods:
            row = " ".join(f"{merged_rates[src][t]:>6.3f}" if not np.isnan(merged_rates[src][t]) else "     -"
                            for t in methods)
            print(f"  {src:>9} {row}")
        print()

    out_path = os.path.join(RESULTS_DIR, "transfer.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(summary=all_summary, raw=all_raw,
                          datasets=DATASETS, seeds=SEEDS_TO_RUN,
                          sample_size=SAMPLE_SIZE), f)
    print(f"\nsaved raw results to {out_path}")


if __name__ == "__main__":
    main()
