"""
Robustness check: does the bind-vs-bundle flip survive SCAFFOLD split?

The random-split sweep (sweep_molnet.py) showed the winner flips 3-3 across
MoleculeNet. Random split is the weakest evaluation regime; MoleculeNet
conventions favor Bemis-Murcko scaffold split (group molecules by scaffold,
disjoint between train/test). Scaffold split is harder and tests whether
the operator preference survives a methodologically stricter setting.

  - If scaffold-split winners FLIP the same way    -> robust motivation for adaptive op.
  - If they collapse to a single winner             -> random-split flip was a split artifact.
  - If they flip differently                       -> the operator preference is real
                                                       but the predictor is split-dependent.

Reuses cached views from `data/{name}_sweep.npz`. Re-loads SMILES via the
deterministic `load(name)` so we can compute scaffolds. Verifies Y matches
the cached Y to guarantee row alignment.

Run:  python robustness_scaffold.py
Deps: rdkit (MurckoScaffold), plus sweep_molnet deps.
"""
from __future__ import annotations
import os
import sys
import numpy as np
from collections import defaultdict
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from premise_check_view_redundancy import (  # noqa: E402
    project_bipolar, fuse_bind, fuse_bundle, linear_cka)
from sweep_molnet import DATASETS, D_HV, load, get_views  # noqa: E402

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


# Random-split winners from project memory (sweep_molnet.py result, D=10k, mean over 5 seeds).
RANDOM_SPLIT = {
    "bbbp":    ("BIND",   0.867, 0.856),
    "bace":    ("BIND",   0.840, 0.823),
    "clintox": ("BUNDLE", 0.801, 0.834),
    "hiv":     ("BIND",   0.740, 0.728),
    "tox21":   ("BUNDLE", 0.758, 0.761),
    "sider":   ("BUNDLE", 0.637, 0.638),
}


def murcko(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(m)
    except Exception:
        return ""
    return Chem.MolToSmiles(sc) if sc is not None else ""


def scaffold_split(smiles_list, train_frac=0.6):
    """MoleculeNet convention: pack largest scaffold groups into train first."""
    groups = defaultdict(list)
    for i, s in enumerate(smiles_list):
        groups[murcko(s)].append(i)
    # deterministic order: largest first, ties by lexicographic scaffold
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n = len(smiles_list)
    n_tr = int(train_frac * n)
    tr, te = [], []
    for _, idx in ordered:
        if len(tr) + len(idx) <= n_tr:
            tr.extend(idx)
        else:
            te.extend(idx)
    return np.array(tr, dtype=int), np.array(te, dtype=int), len(groups)


def proto_auc_idx(H, y, tr, te):
    if (y[tr] == 1).sum() == 0 or (y[tr] == 0).sum() == 0:
        return float("nan")
    if (y[te] == 1).sum() == 0 or (y[te] == 0).sum() == 0:
        return float("nan")
    Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)
    pp = Hn[tr][y[tr] == 1].sum(0)
    pn = Hn[tr][y[tr] == 0].sum(0)
    pp /= np.linalg.norm(pp) + 1e-12
    pn /= np.linalg.norm(pn) + 1e-12
    return roc_auc_score(y[te], Hn[te] @ pp - Hn[te] @ pn)


def mean_auc_scaffold(H, Y, tr_full, te_full):
    """One scaffold split for the whole dataset; restrict per task to non-NaN rows."""
    aucs = []
    for j in range(Y.shape[1]):
        col = Y[:, j]
        mask = ~np.isnan(col)
        if mask.sum() < 30:
            continue
        yj = col[mask].astype(int)
        if yj.sum() < 15 or (len(yj) - yj.sum()) < 15:
            continue
        idx_map = np.cumsum(mask) - 1
        tr_j = idx_map[[i for i in tr_full if mask[i]]]
        te_j = idx_map[[i for i in te_full if mask[i]]]
        a = proto_auc_idx(H[mask], yj, tr_j, te_j)
        if not np.isnan(a):
            aucs.append(a)
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def main():
    print("Scaffold-split robustness sweep (D_HV={}, train_frac=0.6, "
          "Bemis-Murcko).\n".format(D_HV))
    rows = []
    for name in DATASETS:
        print(f"[{name}] loading cache + computing scaffolds ...", flush=True)
        decfp, molf, Y, _ = get_views(name)
        _, smiles, Y_reload, _ = load(name)
        # alignment guard: cached Y and re-loaded Y must agree on non-NaN entries
        m = ~np.isnan(Y) & ~np.isnan(Y_reload)
        if Y.shape != Y_reload.shape or not np.allclose(Y[m], Y_reload[m]):
            raise RuntimeError(
                f"{name}: cached Y disagrees with re-loaded Y; row order broke")
        tr, te, n_scaffolds = scaffold_split(smiles, train_frac=0.6)
        Ha = project_bipolar(decfp, D_HV, seed=1)
        Hb = project_bipolar(molf, D_HV, seed=2)
        a_dec, ntask = mean_auc_scaffold(Ha, Y, tr, te)
        a_mol, _ = mean_auc_scaffold(Hb, Y, tr, te)
        a_bind, _ = mean_auc_scaffold(fuse_bind(Ha, Hb), Y, tr, te)
        a_bund, _ = mean_auc_scaffold(fuse_bundle(Ha, Hb), Y, tr, te)
        cka = linear_cka(decfp, molf)
        win = "BUNDLE" if a_bund > a_bind else "BIND"
        rows.append((name, len(smiles), n_scaffolds, ntask, cka,
                     a_dec, a_mol, a_bind, a_bund, win))
        print(f"  n={len(smiles)} scaffolds={n_scaffolds} tasks={ntask} "
              f"CKA={cka:.2f} | DECFP={a_dec:.3f} MoLF={a_mol:.3f} "
              f"BIND={a_bind:.3f} BUND={a_bund:.3f} d={a_bund - a_bind:+.3f} -> {win}",
              flush=True)

    # ---------- summary table ----------
    print("\n\n=========== SCAFFOLD SPLIT SUMMARY (ROC-AUC) ===========")
    hdr = (f"{'dataset':>8} {'n':>6} {'scf':>5} {'tsk':>3} {'CKA':>5} "
           f"{'DECFP':>6} {'MoLF':>6} {'BIND':>6} {'BUND':>6} {'d(B-b)':>7} {'win':>6}")
    print(hdr); print("-" * len(hdr))
    winners_scf = []
    for nm, n, ns, tk, cka, ad, am, ab, au, w in rows:
        winners_scf.append(w)
        print(f"{nm:>8} {n:>6} {ns:>5} {tk:>3} {cka:>5.2f} "
              f"{ad:>6.3f} {am:>6.3f} {ab:>6.3f} {au:>6.3f} {au-ab:>+7.3f} {w:>6}")

    # ---------- scaffold vs random comparison ----------
    print("\n\n========= SCAFFOLD vs RANDOM (winner agreement) =========")
    hdr2 = (f"{'dataset':>8} | {'scf BIND':>9} {'scf BUND':>9} {'scf win':>8} | "
            f"{'rnd BIND':>9} {'rnd BUND':>9} {'rnd win':>8} | match?")
    print(hdr2); print("-" * len(hdr2))
    agree = 0
    for nm, _, _, _, _, _, _, ab, au, w in rows:
        rnd_w, rb, ru = RANDOM_SPLIT[nm]
        same = (w == rnd_w)
        agree += same
        print(f"{nm:>8} | {ab:>9.3f} {au:>9.3f} {w:>8} | "
              f"{rb:>9.3f} {ru:>9.3f} {rnd_w:>8} | {'same' if same else 'FLIPPED'}")
    print(f"\nWinner agreement scaffold vs random: {agree}/{len(rows)}")

    # ---------- verdict ----------
    n_bind = sum(1 for w in winners_scf if w == "BIND")
    n_bund = sum(1 for w in winners_scf if w == "BUNDLE")
    print("\n=== VERDICT ===")
    print(f"Scaffold-split winners: BIND={n_bind}  BUNDLE={n_bund}")
    if n_bind > 0 and n_bund > 0:
        print("  Flip persists under scaffold split -> adaptive operator motivation "
              "is robust to split choice.")
    else:
        print(f"  All datasets favor {winners_scf[0]} under scaffold split.")
        print("  The random-split flip may be a split artifact; reconsider motivation.")
    if agree < len(rows):
        print(f"  NOTE: {len(rows)-agree} dataset(s) changed winner between splits;")
        print("  this is itself an interesting finding (operator preference is")
        print("  split-regime dependent on those datasets).")


if __name__ == "__main__":
    main()
