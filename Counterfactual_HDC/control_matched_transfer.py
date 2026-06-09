"""
CONTROL (referee hardening): is the counterfactual TRANSFER asymmetry a
genuine "different chemistry" effect, or merely an artifact of counterfactual
SIZE?

The transfer experiment shows the GIN is a "sink not a source": any flat
model's (large, |S|~8) counterfactual flips the GIN at a moderate-to-high
rate, but the GIN's own (tiny, |S|~1) counterfactual almost never flips a
flat model. A skeptic can say this is mechanical: a large bit-removal set
masks many atoms (so it disrupts the GIN), while a single-atom removal
changes little in a flat model. To separate "size" from "chemistry", we
re-measure transfer with EVERY source counterfactual TRUNCATED to its top-k
greedy removal (k=1) -- matching the GIN's natural size.

All four greedy searches append removals in greedy order, so S[:k] is the
k most impactful removals. We report, per dataset (seed 0, 200 co-correct
molecules):
  * FULL-size transfer (reproduces the paper), and
  * SIZE-1 transfer (every source truncated to its single top removal).

Interpretation:
  * If GIN->flat stays ~0 and flat->GIN drops toward GIN->flat at matched
    size, the asymmetry was largely SIZE.
  * If the asymmetry PERSISTS at matched size, the models genuinely target
    different chemistry (claim survives).

Run:  python -m Counterfactual_HDC.control_matched_transfer
"""
from __future__ import annotations
import os
import sys
import pickle
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402
from molnet_utils.extract_molclr_views import mol_to_data, load_molclr  # noqa: E402

from Counterfactual_HDC.encoder import SubstructureEncoder  # noqa: E402
from Counterfactual_HDC.classifier import ProtoClassifier  # noqa: E402
from Counterfactual_HDC.explainer import greedy_unbind  # noqa: E402
from Counterfactual_HDC.logreg_baseline import exact_logreg_greedy  # noqa: E402
from Counterfactual_HDC.mlp_baseline import (  # noqa: E402
    train_mlp, exact_bitflip_greedy as mlp_exact_bitflip, score as mlp_score,
)
from Counterfactual_HDC.gin_baseline import (  # noqa: E402
    greedy_exact_gin, fingerprint_with_info, atoms_for_bit, make_masked_data,
    encode_data as gin_encode,
)
from Counterfactual_HDC.transfer import (  # noqa: E402
    apply_bits_removal_hdc, apply_bits_removal_flat, apply_bits_removal_gin,
)

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

DATASETS = ["bbbp", "bace", "clintox"]
SEED = 0
SAMPLE_SIZE = 200
N_BITS = 1024
D_HV = 10000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
METHODS = ["hdc", "lr", "mlp", "gin"]


def evaluate(name, seed=SEED, sample_size=SAMPLE_SIZE):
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
        H, r, a = encoder.encode(m); H_full[i] = H; raws_full[i] = r
        actives_full.append(a)

    clf_hdc = ProtoClassifier().fit(H_full[tr_full], y[tr_full])
    pred_hdc = (clf_hdc.score(H_full[te_full]) > 0).astype(int)
    clf_lr = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(bits_full[tr_full], y[tr_full])
    w_lr = clf_lr.coef_[0].astype(np.float64); b_lr = float(clf_lr.intercept_[0])
    pred_lr = ((bits_full[te_full] @ w_lr + b_lr) > 0).astype(int)
    torch.manual_seed(seed)
    rng_np = np.random.default_rng(seed)
    perm = rng_np.permutation(len(tr_full)); cut = int(0.85 * len(perm))
    mlp, _ = train_mlp(bits_full[tr_full][perm[:cut]], y[tr_full][perm[:cut]],
                       bits_full[tr_full][perm[cut:]], y[tr_full][perm[cut:]], seed=seed)
    pred_mlp = (mlp_score(mlp, bits_full[te_full]) > 0).astype(int)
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
    head = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(embeddings[tr_keep], y[tr_keep])
    head_w = head.coef_[0].astype(np.float32); head_b = float(head.intercept_[0])
    pred_gin = ((embeddings[te_full] @ head_w + head_b) > 0).astype(int)

    correct = ((pred_hdc == y[te_full]) & (pred_lr == y[te_full]) &
               (pred_mlp == y[te_full]) & (pred_gin == y[te_full]) & valid_mask[te_full])
    cand = np.where(correct)[0]
    rng = np.random.default_rng(seed)
    if len(cand) > sample_size:
        cand = rng.choice(cand, size=sample_size, replace=False)

    # transfer[variant][src][tgt] = list of bools ; variant in {"full","top1"}
    transfer = {v: {s: {t: [] for t in METHODS} for s in METHODS} for v in ("full", "top1")}
    src_sizes = {s: [] for s in METHODS}

    def apply_and_check(src_removed, orig_pred_at, mol, data_obj, bits):
        out = {}
        H_new = apply_bits_removal_hdc(bits, src_removed, encoder)
        out["hdc"] = int(int(clf_hdc.score(H_new) > 0) != orig_pred_at["hdc"])
        b_new = apply_bits_removal_flat(bits, src_removed)
        out["lr"] = int(int((b_new @ w_lr + b_lr) > 0) != orig_pred_at["lr"])
        out["mlp"] = int(int(mlp_score(mlp, b_new) > 0) != orig_pred_at["mlp"])
        masked = apply_bits_removal_gin(mol, data_obj, src_removed, bit_info_cache[0])
        s_gin_new, _ = gin_encode(gin, masked, head_w, head_b)
        out["gin"] = int(int(s_gin_new > 0) != orig_pred_at["gin"])
        return out

    bit_info_cache = [None]
    for i_local in cand:
        full_i = te_full[i_local]
        mol = mols_k[full_i]; data_obj = data_objs[full_i]; bits = bits_full[full_i]
        bits_one, bit_info = fingerprint_with_info(mol, n_bits=N_BITS, radius=2)
        bit_info_cache[0] = bit_info
        active_bits = [b for b in np.flatnonzero(bits_one) if atoms_for_bit(mol, b, bit_info)]

        S = {}
        S["hdc"] = greedy_unbind(raws_full[full_i], actives_full[full_i], encoder, clf_hdc)[0]
        S["lr"] = exact_logreg_greedy(w_lr, b_lr, bits)[0]
        S["mlp"] = mlp_exact_bitflip(mlp, bits)[0]
        S["gin"] = greedy_exact_gin(gin, data_obj, mol, bit_info, active_bits, head_w, head_b)[0]
        for s in METHODS:
            if S[s] is not None:
                src_sizes[s].append(len(S[s]))

        orig_pred_at = {"hdc": pred_hdc[i_local], "lr": pred_lr[i_local],
                        "mlp": pred_mlp[i_local], "gin": pred_gin[i_local]}
        for src in METHODS:
            if S[src] is None:
                continue
            full_set = S[src]
            top1_set = S[src][:1]
            out_full = apply_and_check(full_set, orig_pred_at, mol, data_obj, bits)
            out_top1 = apply_and_check(top1_set, orig_pred_at, mol, data_obj, bits)
            for t in METHODS:
                transfer["full"][src][t].append(out_full[t])
                transfer["top1"][src][t].append(out_top1[t])

    aucs = dict(
        hdc=roc_auc_score(y[te_full], clf_hdc.score(H_full[te_full])),
        lr=roc_auc_score(y[te_full], bits_full[te_full] @ w_lr + b_lr),
        mlp=roc_auc_score(y[te_full], mlp_score(mlp, bits_full[te_full])),
        gin=roc_auc_score(y[te_full], embeddings[te_full] @ head_w + head_b),
    )
    mean_sizes = {s: (float(np.mean(v)) if v else float("nan")) for s, v in src_sizes.items()}
    return dict(transfer=transfer, n=len(cand), aucs=aucs, mean_sizes=mean_sizes)


def rate(lst):
    return float(np.mean(lst)) if lst else float("nan")


def main():
    print(f"CONTROL: matched-size transfer (seed={SEED}, n={SAMPLE_SIZE}/dataset)\n")
    all_res = {}
    for name in DATASETS:
        print(f"=== {name} ===")
        res = evaluate(name)
        all_res[name] = res
        print(f"  AUCs: " + " ".join(f"{m}={res['aucs'][m]:.3f}" for m in METHODS))
        print(f"  mean |S|: " + " ".join(f"{m}={res['mean_sizes'][m]:.2f}" for m in METHODS))
        for variant in ("full", "top1"):
            print(f"  --- transfer [{variant}] P(tgt flips | src applied) ---")
            print(f"  {'src/tgt':>8} " + " ".join(f"{t:>6}" for t in METHODS))
            for src in METHODS:
                row = " ".join(f"{rate(res['transfer'][variant][src][t]):>6.2f}" for t in METHODS)
                print(f"  {src:>8} {row}")
        # the headline asymmetry contrasts, both variants
        print("  --- GIN sink asymmetry (flat<->GIN) ---")
        for flat in ("hdc", "lr", "mlp"):
            for variant in ("full", "top1"):
                fg = rate(res["transfer"][variant][flat]["gin"])
                gf = rate(res["transfer"][variant]["gin"][flat])
                print(f"    [{variant}] {flat}->gin={fg:.2f}  gin->{flat}={gf:.2f}  (asym={fg-gf:+.2f})")
        print()

    out = os.path.join(RESULTS_DIR, "control_matched_transfer.pkl")
    with open(out, "wb") as f:
        pickle.dump(dict(results=all_res, datasets=DATASETS, seed=SEED,
                         sample_size=SAMPLE_SIZE), f)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
