"""
Chemistry case study: pick interesting molecules from BBBP and ClinTox,
run greedy unbind, and map the removed ECFP substructure indices back to
atom environments using RDKit's Morgan bitInfo.

For each case study molecule, prints:
  - SMILES
  - prediction (probability/margin) before and after counterfactual
  - removed substructure indices and the atom environments they came from
  - a per-atom contribution score for visualization
"""
from __future__ import annotations
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "molnet_utils"))
from molnet_utils.sweep_molnet import load as load_dataset  # noqa: E402
from molnet_utils.robustness_scaffold import scaffold_split  # noqa: E402

from Counterfactual_HDC.encoder import SubstructureEncoder
from Counterfactual_HDC.classifier import ProtoClassifier
from Counterfactual_HDC.explainer import greedy_unbind, brute_force_min

from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


def fingerprint_with_info(mol, n_bits=1024, radius=2):
    """Return (bit_vector, bit_info) where bit_info[bit] = list of (atom_idx, radius)
    tuples mapping bits to atom environments."""
    bit_info: dict[int, list] = {}
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits,
                                                bitInfo=bit_info)
    bits = np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")
    return bits, bit_info


def atoms_for_bits(mol, bit_indices, n_bits=1024, radius=2):
    """For each bit, list the atom indices of its environment."""
    _, bit_info = fingerprint_with_info(mol, n_bits, radius)
    out = {}
    for b in bit_indices:
        if b not in bit_info:
            out[b] = []
            continue
        atoms = set()
        for (center, r) in bit_info[b]:
            if r == 0:
                atoms.add(center)
            else:
                env = Chem.FindAtomEnvironmentOfRadiusN(mol, r, center)
                amap = {}
                Chem.PathToSubmol(mol, env, atomMap=amap)
                atoms.update(amap.keys())
        out[b] = sorted(atoms)
    return out


def pick_demo_cases(name, encoder, clf, te_full, mols, y, raws, actives,
                    n_pos=2, n_neg=2):
    """Pick representative correctly-classified molecules from each class."""
    scores = clf.score(np.stack([encoder.bipolarize(raws[i]) for i in te_full]))
    pred = (scores > 0).astype(int)
    correct = pred == y[te_full]
    # rank by margin magnitude (most-confident correct predictions first)
    margins = np.abs(scores)
    chosen = []
    for cls, k in [(1, n_pos), (0, n_neg)]:
        eligible = np.where(correct & (pred == cls))[0]
        if len(eligible) == 0: continue
        ranked = sorted(eligible, key=lambda i: -margins[i])
        chosen.extend([(te_full[i], cls) for i in ranked[:k]])
    return chosen


def demo_dataset(name):
    print(f"\n========== CASE STUDIES: {name} ==========\n")
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]
    mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]

    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)
    encoder = SubstructureEncoder(n_bits=1024, D=10000, seed=0)
    Hs, raws, actives = encoder.encode_batch(mols_k)
    clf = ProtoClassifier().fit(Hs[tr_full], y[tr_full])

    cases = pick_demo_cases(name, encoder, clf, te_full, mols_k, y, raws, actives,
                            n_pos=2, n_neg=2)
    for idx, true_class in cases:
        mol = mols_k[idx]
        smi = smiles_k[idx]
        H0 = encoder.bipolarize(raws[idx])
        s0 = clf.score(H0)
        pred0 = "POS" if s0 > 0 else "NEG"
        active = actives[idx]

        removed, s1 = greedy_unbind(raws[idx], active, encoder, clf)
        if removed is None:
            print(f"  [{smi}]  no counterfactual found"); continue

        pred1 = "POS" if s1 > 0 else "NEG"
        b2a = atoms_for_bits(mol, removed, n_bits=1024, radius=2)
        atoms_all = sorted({a for atoms in b2a.values() for a in atoms})

        print(f"SMILES:  {smi}")
        print(f"  n_atoms={mol.GetNumAtoms()}  n_active_bits={len(active)}  "
              f"true_class={true_class}")
        print(f"  before: score={s0:+.4f}  pred={pred0}")
        print(f"  after : score={s1:+.4f}  pred={pred1}    "
              f"(removed {len(removed)} substructures, {len(atoms_all)} atoms)")
        print(f"  removed bits: {removed}")
        print(f"  highlighted atoms: {atoms_all}")
        # per-bit atom mapping (compact)
        for b in removed:
            atoms = b2a[b]
            sym = "".join(mol.GetAtomWithIdx(a).GetSymbol() for a in atoms)
            print(f"    bit {b:>4} -> atoms {atoms} [{sym}]")
        print()

    return mols_k, smiles_k, y, raws, actives, encoder, clf, te_full


def main():
    for name in ["bbbp", "clintox", "bace"]:
        demo_dataset(name)


if __name__ == "__main__":
    main()
