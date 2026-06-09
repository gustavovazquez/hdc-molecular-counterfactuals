"""
GIN baseline for the linear-approximation gap on a deeper non-linear classifier.

Pipeline:
  1. Load MolCLR's pretrained GIN encoder (5 message-passing layers, mean-pool,
     512-dim molecule embedding).
  2. Train a logistic head on the embeddings of the scaffold-split training
     fold for binary classification.
  3. For each correctly-classified test molecule, run two counterfactual
     algorithms:

       EXACT atom-mask greedy
           For each ECFP bit j active in the molecule, identify the atoms in
           j's radius-2 environment via RDKit Morgan bitInfo. Replace those
           atoms' type+chirality features with the mask token (atom type 118,
           the MolCLR vocabulary's reserved mask), re-encode the molecule
           through the GIN, re-score. Pick the bit that most moves the score
           toward flipping. Repeat until prediction flips.

       GRADIENT × INPUT greedy
           At each step, compute the gradient of the score with respect to
           the node embeddings (post atom-type/chirality lookup). For each
           atom, attribution = gradient * embedding (sum over the embedding
           dimension). For each candidate ECFP bit, attribution = sum of
           atom attributions for atoms in the bit's environment. Pick the
           bit with largest flip-direction attribution, mask its atoms,
           check the exact score, stop on flip.

The "gap" |S|_gradient - |S|_exact on the GIN is the third point in the
phase diagram of §3.4 (MLP) -> §3.4 (HDC) -> this script (GIN).

NB: This is a CHEMISTRY-AWARE atom-masking removal. The exact removal
re-encodes through the GIN, which sees the masked atoms as having unknown
type. This is the closest analog to "remove this substructure from the
molecule" that makes sense for a graph-based classifier. Alternatives (edge
masking, full subgraph deletion) are noted in §4.5 of the paper but not
explored here.
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402

# Reuse the MolCLR plumbing built in extract_molclr_views.py
from molnet_utils.extract_molclr_views import (  # noqa: E402
    mol_to_data, load_molclr, ATOM_LIST, CHIRALITY_LIST, BOND_LIST, BONDDIR_LIST,
)

from Counterfactual_HDC.encoder import SubstructureEncoder

import torch
from torch_geometric.data import Batch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


DATASETS = ["bbbp", "bace", "clintox"]
SEEDS_TO_RUN = [0, 1, 2, 3, 4]
SAMPLE_SIZE = 200         # bumped from 30 for IBERAMIA stats
N_BITS = 1024
RADIUS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MASK_ATOM_IDX = 118       # MolCLR reserved mask token (num_atom_type=119, last idx)
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------------------------------- #
# Substructure -> atom-environment map via RDKit Morgan bitInfo
# --------------------------------------------------------------------------- #
def fingerprint_with_info(mol, n_bits=N_BITS, radius=RADIUS):
    bit_info: dict[int, list] = {}
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits,
                                                bitInfo=bit_info)
    bits = np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")
    return bits, bit_info


def atoms_for_bit(mol, bit_idx, bit_info) -> list[int]:
    """Return the atom indices in the radius-(<=2) environment of bit_idx."""
    if bit_idx not in bit_info:
        return []
    atoms = set()
    for (center, r) in bit_info[bit_idx]:
        if r == 0:
            atoms.add(center)
        else:
            env = Chem.FindAtomEnvironmentOfRadiusN(mol, r, center)
            amap = {}
            Chem.PathToSubmol(mol, env, atomMap=amap)
            atoms.update(amap.keys())
    return sorted(atoms)


# --------------------------------------------------------------------------- #
# GIN scoring + masking
# --------------------------------------------------------------------------- #
def encode_data(model, data_obj, head_w, head_b):
    """Single-molecule forward: return (score, hidden, atom_embeddings).
    head_w and head_b may be numpy arrays or torch tensors; we convert to
    the device for the dot product."""
    model.eval()
    data_obj = data_obj.to(DEVICE)
    with torch.no_grad():
        if not hasattr(data_obj, "batch") or data_obj.batch is None:
            data_obj.batch = torch.zeros(data_obj.x.size(0), dtype=torch.long,
                                         device=DEVICE)
        h, _ = model(data_obj)
    h = h.squeeze(0)
    if isinstance(head_w, np.ndarray):
        w_t = torch.from_numpy(head_w).to(DEVICE).float()
    else:
        w_t = head_w.to(DEVICE).float()
    score = float((h @ w_t).cpu()) + float(head_b)
    return score, h


def make_masked_data(mol_to_data_obj, atom_indices: list[int]):
    """Return a copy of the PyG Data with the given atom indices masked
    (atom type -> MASK_ATOM_IDX, keep chirality)."""
    new_x = mol_to_data_obj.x.clone()
    if atom_indices:
        # MolCLR's atom features are [atomic-number-idx, chirality-idx]
        # mask only the atomic number; keep chirality so the graph stays valid
        idx = torch.tensor(atom_indices, dtype=torch.long)
        new_x[idx, 0] = MASK_ATOM_IDX
    new_data = mol_to_data_obj.clone()
    new_data.x = new_x
    return new_data


# --------------------------------------------------------------------------- #
# Counterfactual algorithms
# --------------------------------------------------------------------------- #
def greedy_exact_gin(model, data_obj, mol, bit_info, active_bits, head_w, head_b,
                     max_steps: int | None = None):
    """Greedy substructure removal with EXACT re-encoding after each mask."""
    s0, _ = encode_data(model, data_obj, head_w, head_b)
    pred0 = int(s0 > 0)
    sign_dir = -1.0 if pred0 == 1 else +1.0
    remaining = list(active_bits)
    removed: list[int] = []
    cur_data = data_obj.clone()
    cur_masked: set[int] = set()
    budget = max_steps if max_steps is not None else len(active_bits)

    while len(removed) < budget and remaining:
        # try each remaining bit; pick best
        best_j = None; best_delta = -np.inf; best_score = None
        best_atoms_to_add = None
        for j in remaining:
            atoms = atoms_for_bit(mol, j, bit_info)
            atoms_to_mask = list(cur_masked | set(atoms))
            trial = make_masked_data(data_obj, atoms_to_mask)
            s, _ = encode_data(model, trial, head_w, head_b)
            delta = sign_dir * (s - s0)
            if delta > best_delta:
                best_delta = delta; best_j = j; best_score = s
                best_atoms_to_add = set(atoms)
        if best_j is None:
            break
        cur_masked |= best_atoms_to_add
        removed.append(int(best_j))
        remaining.remove(best_j)
        s0 = best_score
        if int(s0 > 0) != pred0:
            return removed, float(s0)
    return None, None


def greedy_gradient_gin(model, data_obj, mol, bit_info, active_bits, head_w, head_b,
                        max_steps: int | None = None):
    """Greedy substructure removal where the ranking at each step comes from
    a gradient * input attribution on the node embeddings."""
    s0, _ = encode_data(model, data_obj, head_w, head_b)
    pred0 = int(s0 > 0)
    sign_dir = -1.0 if pred0 == 1 else +1.0
    remaining = list(active_bits)
    removed: list[int] = []
    cur_masked: set[int] = set()
    budget = max_steps if max_steps is not None else len(active_bits)

    while len(removed) < budget and remaining:
        # build the current masked data and compute gradient w.r.t.
        # the post-embedding atom representations
        cur_data = make_masked_data(data_obj, list(cur_masked)).to(DEVICE)
        if not hasattr(cur_data, "batch") or cur_data.batch is None:
            cur_data.batch = torch.zeros(cur_data.x.size(0), dtype=torch.long,
                                         device=DEVICE)
        # Run through the embedding layers manually to get differentiable atom features
        model.eval()
        emb1 = model.x_embedding1(cur_data.x[:, 0])
        emb2 = model.x_embedding2(cur_data.x[:, 1])
        node_h = (emb1 + emb2).detach().clone().requires_grad_(True)

        # Manually run the GINet layers on node_h (replicate forward)
        import torch.nn.functional as F
        h = node_h
        for layer in range(model.num_layer):
            h = model.gnns[layer](h, cur_data.edge_index, cur_data.edge_attr)
            h = model.batch_norms[layer](h)
            if layer == model.num_layer - 1:
                h = F.dropout(h, model.drop_ratio, training=False)
            else:
                h = F.dropout(F.relu(h), model.drop_ratio, training=False)
        h_pool = model.pool(h, cur_data.batch)
        h_feat = model.feat_lin(h_pool).squeeze(0)
        score = h_feat @ torch.from_numpy(head_w).float().to(DEVICE) + float(head_b)
        score.backward()
        # per-atom attribution = sum_d  (grad[d] * embedding[d])
        atom_attr = (node_h * node_h.grad).sum(dim=1).detach().cpu().numpy()
        # we want flip-direction attribution: removing atoms with high
        # sign_dir * attr will move the score in the flipping direction
        # attribution for "removing atom i" is approximately -(node_h[i] * grad[i]).sum()
        # so flip_score_contribution_per_atom = sign_dir * (-atom_attr) = -sign_dir * atom_attr
        # for ranking bits: sum the atom contributions over the bit's atoms
        bit_scores = {}
        for j in remaining:
            atoms_new = atoms_for_bit(mol, j, bit_info)
            atoms_only_new = [a for a in atoms_new if a not in cur_masked]
            if not atoms_only_new:
                bit_scores[j] = -np.inf
            else:
                bit_scores[j] = float(-sign_dir * np.sum(atom_attr[atoms_only_new]))
        # pick j with largest predicted flip-direction lift
        best_j = max(bit_scores.keys(), key=lambda j: bit_scores[j])
        if bit_scores[best_j] == -np.inf:
            break
        # mask and re-evaluate exact score
        atoms = atoms_for_bit(mol, best_j, bit_info)
        cur_masked |= set(atoms)
        removed.append(int(best_j))
        remaining.remove(best_j)
        trial = make_masked_data(data_obj, list(cur_masked))
        s_new, _ = encode_data(model, trial, head_w, head_b)
        if int(s_new > 0) != pred0:
            return removed, float(s_new)
        s0 = s_new
    return None, None


# --------------------------------------------------------------------------- #
# Per-dataset evaluation
# --------------------------------------------------------------------------- #
def evaluate_dataset(name, model, seed=0, sample_size=SAMPLE_SIZE, verbose=True):
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]; mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]
    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)

    # Build PyG graphs once (skip molecules with unsupported atoms / bonds /
    # no edges, padding with zero embeddings to keep alignment)
    data_objs = []
    valid_mask = np.zeros(len(mols_k), dtype=bool)
    for i, m in enumerate(mols_k):
        d = mol_to_data(m)
        if d is None or d.edge_index.shape[1] == 0:
            data_objs.append(None)
        else:
            data_objs.append(d)
            valid_mask[i] = True

    # encode every valid molecule once to train the head
    embeddings = np.zeros((len(mols_k), 512), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(len(mols_k)):
            if not valid_mask[i]:
                continue
            d = data_objs[i].to(DEVICE)
            d.batch = torch.zeros(d.x.size(0), dtype=torch.long, device=DEVICE)
            h, _ = model(d)
            embeddings[i] = h.squeeze(0).cpu().numpy()

    # train linear head on tr_full ∩ valid
    tr_mask_local = np.zeros(len(mols_k), dtype=bool)
    tr_mask_local[tr_full] = True
    tr_keep = np.where(tr_mask_local & valid_mask)[0]
    te_mask_local = np.zeros(len(mols_k), dtype=bool)
    te_mask_local[te_full] = True
    te_keep = np.where(te_mask_local & valid_mask)[0]
    if verbose:
        print(f"  {name}: |train|={len(tr_keep)} |test|={len(te_keep)} "
              f"(valid {valid_mask.sum()}/{len(mols_k)})")

    # logistic regression head (sklearn) to convert embeddings -> score
    head = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    head.fit(embeddings[tr_keep], y[tr_keep])
    # extract w, b for our manual score function: score = w·h + b
    head_w = head.coef_[0].astype(np.float32)
    head_b = float(head.intercept_[0])

    # evaluate test AUC (use w/b for consistency with the counterfactual scoring)
    test_scores = embeddings[te_keep] @ head_w + head_b
    test_auc = roc_auc_score(y[te_keep], test_scores)
    test_pred = (test_scores > 0).astype(int)
    test_acc = float((test_pred == y[te_keep]).mean())
    if verbose:
        print(f"  GIN+logreg: test AUC={test_auc:.3f}  acc={test_acc:.3f}")

    # sample correctly-classified test mols
    correct_local_idx = te_keep[test_pred == y[te_keep]]
    rng = np.random.default_rng(seed)
    if len(correct_local_idx) > sample_size:
        correct_local_idx = rng.choice(correct_local_idx, size=sample_size, replace=False)

    res = {k: dict(success=[], sizes=[], times=[]) for k in ["exact", "gradient"]}
    for i in correct_local_idx:
        mol = mols_k[i]
        d = data_objs[i]
        # build ECFP bits + bitInfo once
        bits, bit_info = fingerprint_with_info(mol, n_bits=N_BITS, radius=RADIUS)
        active_bits = list(np.flatnonzero(bits))
        # only keep bits whose env has at least one atom
        active_bits = [b for b in active_bits if atoms_for_bit(mol, b, bit_info)]
        if not active_bits:
            continue
        # exact greedy
        t0 = time.perf_counter()
        rmv, _ = greedy_exact_gin(model, d, mol, bit_info, active_bits, head_w, head_b)
        res["exact"]["times"].append(time.perf_counter() - t0)
        res["exact"]["success"].append(rmv is not None)
        res["exact"]["sizes"].append(len(rmv) if rmv is not None else np.nan)
        # gradient greedy
        t0 = time.perf_counter()
        rmv, _ = greedy_gradient_gin(model, d, mol, bit_info, active_bits, head_w, head_b)
        res["gradient"]["times"].append(time.perf_counter() - t0)
        res["gradient"]["success"].append(rmv is not None)
        res["gradient"]["sizes"].append(len(rmv) if rmv is not None else np.nan)
    return dict(test_auc=test_auc, n_eval=len(correct_local_idx), results=res)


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
    agg["gin_auc_mean"] = float(np.mean([r["test_auc"] for r in runs]))
    agg["gin_auc_std"] = float(np.std([r["test_auc"] for r in runs], ddof=1)) \
                          if len(runs) > 1 else 0.0
    return agg


def main():
    import pickle
    print(f"GIN baseline (counterfactual gradient/exact gap on a graph neural net).")
    print(f"Device={DEVICE}, sample={SAMPLE_SIZE}, seeds={SEEDS_TO_RUN}\n")
    model = load_molclr().to(DEVICE)
    model.eval()
    all_summary = {}
    all_raw = {}
    for name in DATASETS:
        print(f"=== {name} ===")
        runs = []
        for s in SEEDS_TO_RUN:
            print(f"  seed={s}")
            runs.append(evaluate_dataset(name, model, seed=s))
        agg = aggregate(runs)
        all_summary[name] = agg
        all_raw[name] = runs
        e = agg["exact"]; g = agg["gradient"]
        gap = g["size_mean"] - e["size_mean"]
        print(f"\n  GIN+logreg test AUC: {agg['gin_auc_mean']:.3f} ± {agg['gin_auc_std']:.3f}")
        print(f"  exact    : success={e['success_mean']:.3f}±{e['success_std']:.3f}  "
              f"|S|={e['size_mean']:.2f}±{e['size_std']:.2f}  "
              f"time={e['time_mean']*1000:.0f} ms")
        print(f"  gradient : success={g['success_mean']:.3f}±{g['success_std']:.3f}  "
              f"|S|={g['size_mean']:.2f}±{g['size_std']:.2f}  "
              f"time={g['time_mean']*1000:.0f} ms")
        print(f"  GAP (gradient - exact) = {gap:+.2f} substructures\n")

    print("\n======== GIN COUNTERFACTUAL COMPARISON ========")
    hdr = (f"{'dataset':>8} {'GIN AUC':>8} | {'exact |S|':>11} {'grad |S|':>11} "
           f"{'gap':>6} | {'time (s)':>8}")
    print(hdr); print("-" * len(hdr))
    for name, m in all_summary.items():
        e = m["exact"]; g = m["gradient"]
        gap = g["size_mean"] - e["size_mean"]
        print(f"{name:>8} {m['gin_auc_mean']:>8.3f} | "
              f"{e['size_mean']:>4.2f}±{e['size_std']:.2f}   "
              f"{g['size_mean']:>4.2f}±{g['size_std']:.2f}   "
              f"{gap:>+6.2f} | e={e['time_mean']:.1f}/g={g['time_mean']:.1f}")

    out_path = os.path.join(RESULTS_DIR, "gin_baseline.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dict(summary=all_summary, raw=all_raw,
                          datasets=DATASETS, seeds=SEEDS_TO_RUN,
                          sample_size=SAMPLE_SIZE), f)
    print(f"\nsaved raw results to {out_path}")


if __name__ == "__main__":
    main()
