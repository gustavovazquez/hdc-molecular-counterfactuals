"""
Generate publication-quality case studies: pick test molecules with the
SMALLEST counterfactuals (most interpretable), visualize with highlighted
atoms, save PNGs and a markdown summary.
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
from Counterfactual_HDC.demo import atoms_for_bits

from rdkit import Chem
from rdkit.Chem import Draw, AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_mol_with_highlight(mol, highlight_atoms, title, path):
    drawer = rdMolDraw2D.MolDraw2DCairo(500, 400)
    opt = drawer.drawOptions()
    opt.legendFontSize = 14
    color = {a: (1.0, 0.5, 0.5) for a in highlight_atoms}
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol,
        highlightAtoms=list(highlight_atoms),
        highlightAtomColors=color,
        legend=title)
    drawer.FinishDrawing()
    with open(path, "wb") as f:
        f.write(drawer.GetDrawingText())


def find_best_cases(name, max_size=4, n_per_class=3, seed=0):
    """Find correctly-classified test molecules whose counterfactuals are
    small (size <= max_size) — these are the most interpretable cases."""
    mols, smiles, Y, _ = load_dataset(name)
    col = Y[:, 0]
    mask = ~np.isnan(col)
    y = col[mask].astype(int)
    mols_k = [m for m, ok in zip(mols, mask) if ok]
    smiles_k = [s for s, ok in zip(smiles, mask) if ok]

    tr_full, te_full, _ = scaffold_split(smiles_k, train_frac=0.6)
    encoder = SubstructureEncoder(n_bits=1024, D=10000, seed=seed)
    Hs, raws, actives = encoder.encode_batch(mols_k)
    clf = ProtoClassifier().fit(Hs[tr_full], y[tr_full])

    # find correctly classified test molecules
    Hs_te = np.stack([encoder.bipolarize(raws[i]) for i in te_full])
    scores = clf.score(Hs_te)
    preds = (scores > 0).astype(int)
    correct_mask = preds == y[te_full]

    out_cases = {0: [], 1: []}
    for k_in_te, full_i in enumerate(te_full):
        if not correct_mask[k_in_te]: continue
        cls = preds[k_in_te]
        if len(out_cases[cls]) >= n_per_class: continue
        active = actives[full_i]
        if len(active) > 50:  # skip huge molecules to keep visualization clean
            continue
        # try brute first (smallest), fall back to greedy
        removed, s_after = brute_force_min(raws[full_i], active, encoder, clf,
                                            k_max=max_size, top_singles=20)
        used = "brute"
        if removed is None or len(removed) > max_size:
            removed_g, s_g = greedy_unbind(raws[full_i], active, encoder, clf)
            if removed_g is None or len(removed_g) > max_size:
                continue
            removed, s_after, used = removed_g, s_g, "greedy"
        out_cases[cls].append(dict(
            ds_idx=full_i, smiles=smiles_k[full_i], mol=mols_k[full_i],
            y_true=int(y[full_i]), score_before=float(scores[k_in_te]),
            score_after=float(s_after), removed_bits=removed,
            algo=used, n_active=len(active),
        ))
        if len(out_cases[0]) >= n_per_class and len(out_cases[1]) >= n_per_class:
            break

    return out_cases


def write_dataset_figures(name, max_size=4, n_per_class=3):
    cases = find_best_cases(name, max_size=max_size, n_per_class=n_per_class)
    md_lines = [f"## {name.upper()} counterfactual case studies\n"]
    saved = 0
    for cls_label, items in cases.items():
        cls_name = "POSITIVE" if cls_label == 1 else "NEGATIVE"
        for k, c in enumerate(items):
            b2a = atoms_for_bits(c["mol"], c["removed_bits"], n_bits=1024, radius=2)
            atoms_all = sorted({a for atoms in b2a.values() for a in atoms})
            title = (f"{name} pred={cls_name} -> flip ({c['algo']}, "
                     f"|S|={len(c['removed_bits'])})")
            fname = f"{name}_case_{cls_name}_{k}.png"
            path = os.path.join(OUT_DIR, fname)
            try:
                draw_mol_with_highlight(c["mol"], atoms_all, title, path)
                saved += 1
            except Exception as e:
                print(f"  draw failed for {fname}: {e}")
                continue
            md_lines.append(f"### {name} — {cls_name} -> flip  (|S|={len(c['removed_bits'])}, algo={c['algo']})")
            md_lines.append(f"- SMILES: `{c['smiles']}`")
            md_lines.append(f"- score before -> after:  {c['score_before']:+.4f}  ->  {c['score_after']:+.4f}")
            md_lines.append(f"- active substructures in molecule: {c['n_active']}")
            md_lines.append(f"- removed substructure bits: `{c['removed_bits']}`")
            md_lines.append(f"- highlighted atoms ({len(atoms_all)}): `{atoms_all}`")
            md_lines.append(f"- per-bit atom mapping:")
            for b in c["removed_bits"]:
                atoms = b2a[b]
                sym = "".join(c["mol"].GetAtomWithIdx(a).GetSymbol() for a in atoms)
                md_lines.append(f"    - bit `{b}` -> atoms {atoms} `[{sym}]`")
            md_lines.append(f"\n![{fname}](figures/{fname})\n")
    return md_lines, saved


def main():
    all_md = ["# HDC Counterfactual Explanation — Case Studies\n",
              "Generated by `Counterfactual_HDC/figures.py`. Highlighted atoms in "
              "each image are those whose ECFP substructure environments were "
              "removed from the molecule's bundle HV to flip the HDC prototype "
              "classifier's prediction.\n"]
    for name in ["bbbp", "bace", "clintox"]:
        print(f"=== {name} ===")
        lines, saved = write_dataset_figures(name, max_size=4, n_per_class=3)
        all_md.extend(lines)
        print(f"  saved {saved} figures")
    out_md = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "CASE_STUDIES.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(all_md))
    print(f"\nwrote {out_md}")


if __name__ == "__main__":
    main()
