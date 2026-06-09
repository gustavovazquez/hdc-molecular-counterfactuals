"""
Multi-dataset bind-vs-bundle sweep (Explainer_Simple.md S9, decisive step).

BBBP falsified the simple "bundle beats bind" thesis. This sweep runs the
identical pipeline across MoleculeNet datasets to see whether the bind-vs-bundle
winner FLIPS across datasets. If it does, an adaptive operator is justified; if
bind ~always wins, the paper needs a new angle.

For each dataset: build DECFP (ECFP4-1024) + MoLFormer (ibm/MoLFormer-XL,
GPU if available) views, measure basis-invariant redundancy (CKA/RSA), and
report ROC-AUC (mean over stratified splits) for DECFP / MoLFormer / BIND /
BUNDLE. Multi-task datasets (tox21, sider) are averaged over qualifying tasks.

Requires: rdkit, torch, transformers==4.40.2, sklearn, pandas.
Run:  python sweep_molnet.py
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from premise_check_view_redundancy import (  # noqa: E402
    project_bipolar, fuse_bind, fuse_bundle, linear_cka, rsa_spearman)

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
D_HV = 10000

# name -> (file, smiles_col, task_cols or None=auto-detect, subsample)
DATASETS = {
    "bbbp":    ("BBBP.csv",       "smiles", ["p_np"],       None),
    "bace":    ("bace.csv",       "mol",    ["Class"],      None),
    "clintox": ("clintox.csv.gz", "smiles", ["CT_TOX"],     None),
    "hiv":     ("HIV.csv",        "smiles", ["HIV_active"], 8000),
    "tox21":   ("tox21.csv.gz",   "smiles", "AUTO",         None),
    "sider":   ("sider.csv.gz",   "smiles", "AUTO",         None),
}
NON_TASK = {"smiles", "mol", "mol_id", "CID", "num", "name", "activity",
            "FDA_APPROVED"}


def load(name):
    file, scol, tasks, sub = DATASETS[name]
    path = os.path.join(DATA, file)
    df = pd.read_csv(path, compression="gzip" if file.endswith(".gz") else None)
    if tasks == "AUTO":
        tasks = [c for c in df.columns if c not in NON_TASK and c != scol]
    df = df.dropna(subset=[scol])
    if sub and len(df) > sub:  # stratified subsample on first task
        t0 = tasks[0]
        df = df.dropna(subset=[t0])
        df, _ = train_test_split(df, train_size=sub, stratify=df[t0],
                                 random_state=0)
    smiles, mols, keep = [], [], []
    for i, s in zip(df.index, df[scol]):
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        mols.append(m); smiles.append(Chem.MolToSmiles(m)); keep.append(i)
    Y = df.loc[keep, tasks].to_numpy(dtype=float)  # NaN allowed (multitask)
    return mols, smiles, Y, tasks


def ecfp_view(mols, n_bits=1024, radius=2):
    out = np.zeros((len(mols), n_bits), dtype=np.float32)
    for i, m in enumerate(mols):
        fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)
        out[i] = np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")
    return out


_MOLF = {}
def molformer_view(smiles, batch=64):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not _MOLF:
        name = "ibm/MoLFormer-XL-both-10pct"
        _MOLF["tok"] = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _MOLF["model"] = AutoModel.from_pretrained(
            name, deterministic_eval=True, trust_remote_code=True).to(dev).eval()
        _MOLF["dev"] = dev
    tok, model, dev = _MOLF["tok"], _MOLF["model"], _MOLF["dev"]
    embs = []
    with torch.no_grad():
        for i in range(0, len(smiles), batch):
            enc = tok(smiles[i:i + batch], padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(dev)
            out = model(**enc)
            e = out.pooler_output if getattr(out, "pooler_output", None) is not None \
                else out.last_hidden_state.mean(1)
            embs.append(e.cpu().numpy().astype(np.float32))
    return np.concatenate(embs, 0)


def get_views(name):
    cache = os.path.join(DATA, f"{name}_sweep.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["decfp"], d["molf"], d["Y"], list(d["tasks"])
    mols, smiles, Y, tasks = load(name)
    decfp = ecfp_view(mols)
    molf = molformer_view(smiles)
    np.savez_compressed(cache, decfp=decfp, molf=molf, Y=Y, tasks=tasks)
    return decfp, molf, Y, tasks


def proto_auc(H, y, seed):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.4,
                              stratify=y, random_state=seed)
    Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)
    pp = Hn[tr][y[tr] == 1].sum(0); pn = Hn[tr][y[tr] == 0].sum(0)
    pp /= np.linalg.norm(pp) + 1e-12; pn /= np.linalg.norm(pn) + 1e-12
    return roc_auc_score(y[te], Hn[te] @ pp - Hn[te] @ pn)


def mean_auc(H, Y, seeds=range(5)):
    """Average AUC over qualifying tasks (>=15 pos & >=15 neg) and seeds."""
    aucs = []
    for j in range(Y.shape[1]):
        col = Y[:, j]
        mask = ~np.isnan(col)
        yj = col[mask].astype(int)
        if yj.sum() < 15 or (len(yj) - yj.sum()) < 15:
            continue
        Hj = H[mask]
        aucs.append(np.mean([proto_auc(Hj, yj, s) for s in seeds]))
    return float(np.mean(aucs)) if aucs else float("nan"), len(aucs)


def main():
    rows = []
    for name in DATASETS:
        print(f"\n[{name}] building views ...", flush=True)
        decfp, molf, Y, tasks = get_views(name)
        cka = linear_cka(decfp, molf); rsa = rsa_spearman(decfp, molf)
        Ha = project_bipolar(decfp, D_HV, seed=1)
        Hb = project_bipolar(molf, D_HV, seed=2)
        a_dec, ntask = mean_auc(Ha, Y)
        a_mol, _ = mean_auc(Hb, Y)
        a_bind, _ = mean_auc(fuse_bind(Ha, Hb), Y)
        a_bund, _ = mean_auc(fuse_bundle(Ha, Hb), Y)
        rows.append((name, decfp.shape[0], ntask, cka, rsa,
                     a_dec, a_mol, a_bind, a_bund))
        print(f"  n={decfp.shape[0]} tasks={ntask} CKA={cka:.2f} | "
              f"DECFP={a_dec:.3f} MoLF={a_mol:.3f} BIND={a_bind:.3f} "
              f"BUND={a_bund:.3f} delta(bund-bind)={a_bund-a_bind:+.3f}", flush=True)

    print("\n\n================ SWEEP SUMMARY (ROC-AUC) ================")
    hdr = (f"{'dataset':>8} {'n':>6} {'tsk':>3} {'CKA':>5} {'RSA':>5} "
           f"{'DECFP':>6} {'MoLF':>6} {'BIND':>6} {'BUND':>6} {'d(B-b)':>7} {'win':>6}")
    print(hdr); print("-" * len(hdr))
    flips = set()
    for (nm, n, t, cka, rsa, ad, am, ab, au) in rows:
        win = "BUNDLE" if au > ab else "BIND"
        flips.add(win)
        print(f"{nm:>8} {n:>6} {t:>3} {cka:>5.2f} {rsa:>5.2f} "
              f"{ad:>6.3f} {am:>6.3f} {ab:>6.3f} {au:>6.3f} {au-ab:>+7.3f} {win:>6}")
    print("\n=== VERDICT ===")
    if len(flips) > 1:
        print("  Winner FLIPS across datasets -> dataset-dependent operator choice")
        print("  is real; an adaptive bind<->bundle operator is JUSTIFIED.")
    else:
        print(f"  {flips.pop()} wins on ALL datasets -> no flip; the adaptive-operator")
        print("  motivation is weak. Reconsider the paper's angle.")


if __name__ == "__main__":
    main()
