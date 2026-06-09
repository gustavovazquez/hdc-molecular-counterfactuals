"""
Extract MolCLR (GIN) embeddings for all MoleculeNet datasets used in the sweep.

MolCLR's GINet returns (h, pred); we keep h (feat_dim=512) as the molecular
embedding -- the "HDB-MolCLR" view from HDBind. Uses the pretrained GIN weights
shipped with the MolCLR repo at MolCLR/ckpt/pretrained_gin/checkpoints/model.pth.

For each dataset, re-loads SMILES via sweep_molnet.load (deterministic order
matching the cached DECFP/MoLFormer views), builds PyG Data graphs the same
way MolCLR's dataset_test.py does, runs the GINet forward, and caches embeddings
to molnet_utils/data/{name}_molclr.npz.

Run:  python extract_molclr_views.py
Deps: torch, torch_geometric, rdkit. NOT torch_scatter (recent PyG has built-in
      scatter ops; we just don't import the symbol).
"""
from __future__ import annotations
import os
import sys
import numpy as np
import torch
from torch_geometric.data import Data, Batch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_molnet import DATASETS, DATA, load  # noqa: E402

MOLCLR_DIR = os.path.abspath(os.path.join(
    os.path.dirname(__file__), os.pardir, "MolCLR"))
sys.path.insert(0, MOLCLR_DIR)
sys.path.insert(0, os.path.join(MOLCLR_DIR, "models"))

# import the GINet module without triggering dataset_test (which imports torch_scatter)
from models.ginet_finetune import GINet  # noqa: E402

from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


ATOM_LIST = list(range(1, 119))
CHIRALITY_LIST = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]
BOND_LIST = [BT.SINGLE, BT.DOUBLE, BT.TRIPLE, BT.AROMATIC]
BONDDIR_LIST = [
    Chem.rdchem.BondDir.NONE,
    Chem.rdchem.BondDir.ENDUPRIGHT,
    Chem.rdchem.BondDir.ENDDOWNRIGHT,
]


def mol_to_data(mol):
    mol = Chem.AddHs(mol)
    type_idx, chir_idx = [], []
    for atom in mol.GetAtoms():
        an = atom.GetAtomicNum()
        if an not in ATOM_LIST:
            return None  # unsupported atom (e.g. dummy 0) -> skip molecule
        type_idx.append(ATOM_LIST.index(an))
        chir_idx.append(CHIRALITY_LIST.index(atom.GetChiralTag()))
    x1 = torch.tensor(type_idx, dtype=torch.long).view(-1, 1)
    x2 = torch.tensor(chir_idx, dtype=torch.long).view(-1, 1)
    x = torch.cat([x1, x2], dim=-1)
    row, col, edge_feat = [], [], []
    for bond in mol.GetBonds():
        bt = bond.GetBondType(); bd = bond.GetBondDir()
        if bt not in BOND_LIST or bd not in BONDDIR_LIST:
            return None  # unsupported bond type (e.g. DATIVE) -> skip molecule
        s, e = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        row += [s, e]; col += [e, s]
        edge_feat.append([BOND_LIST.index(bt), BONDDIR_LIST.index(bd)])
        edge_feat.append([BOND_LIST.index(bt), BONDDIR_LIST.index(bd)])
    edge_index = torch.tensor([row, col], dtype=torch.long)
    if len(edge_feat) == 0:
        edge_attr = torch.zeros((0, 2), dtype=torch.long)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_attr = torch.tensor(np.array(edge_feat), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def load_molclr():
    ckpt_path = os.path.join(MOLCLR_DIR, "ckpt", "pretrained_gin",
                             "checkpoints", "model.pth")
    model = GINet(num_layer=5, emb_dim=300, feat_dim=512, drop_ratio=0,
                  pool="mean", pred_n_layer=2, pred_act="softplus")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_my_state_dict(state)
    model.eval()
    return model


def encode_dataset(model, mols, batch_size=32, device="cpu"):
    embs = []
    n = len(mols)
    n_skipped = 0
    for i in range(0, n, batch_size):
        chunk = [mol_to_data(m) for m in mols[i:i+batch_size]]
        # skip molecules with unsupported atoms or no edges (pad zeros to keep alignment)
        valid = [(j, d) for j, d in enumerate(chunk)
                 if d is not None and d.edge_index.shape[1] > 0]
        n_skipped += len(chunk) - len(valid)
        if not valid:
            embs.append(np.zeros((len(chunk), 512), dtype=np.float32))
            continue
        idx_valid, datas = zip(*valid)
        batch = Batch.from_data_list(list(datas)).to(device)
        with torch.no_grad():
            h, _ = model(batch)
        h = h.cpu().numpy().astype(np.float32)  # (n_valid, 512)
        chunk_out = np.zeros((len(chunk), 512), dtype=np.float32)
        for k, j in enumerate(idx_valid):
            chunk_out[j] = h[k]
        embs.append(chunk_out)
        if (i // batch_size) % 5 == 0:
            print(f"  [molclr] {min(i+batch_size, n)}/{n}", end="\r", flush=True)
    print()
    if n_skipped:
        print(f"  [molclr] {n_skipped}/{n} molecules zero-embedded (unsupported atoms / no bonds)")
    return np.concatenate(embs, 0)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"MolCLR view extraction (GINet, pretrained_gin). Device: {device}")
    model = load_molclr().to(device)
    for name in DATASETS:
        cache = os.path.join(DATA, f"{name}_molclr.npz")
        if os.path.exists(cache):
            print(f"[{name}] cached, skip"); continue
        print(f"[{name}] loading SMILES ...", flush=True)
        mols, _, _, _ = load(name)
        print(f"[{name}] encoding {len(mols)} molecules ...", flush=True)
        emb = encode_dataset(model, mols, batch_size=64, device=device)
        np.savez_compressed(cache, molclr=emb)
        print(f"[{name}] saved -> {cache}  shape={emb.shape}")


if __name__ == "__main__":
    main()
