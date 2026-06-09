"""
HDC substructure-bundle encoder for counterfactual explanations.

Standard HDC molecular encoding is "random projection of bit vector to D dims",
which produces a bipolar HV but LOSES the per-substructure decomposition. This
encoder keeps the decomposition by using an item memory of substructure HVs and
bundling them into the molecule HV, with the raw (unquantized) bundle preserved.

Encoding pipeline:
    H_sub[k]      ~ Rademacher  in {-1,+1}^D   (one HV per ECFP substructure k)
    raw_M[d]      = sum_k  H_sub[k, d] * bit_k(M)
    H_M[d]        = sign(raw_M[d])

The CRUCIAL property for counterfactuals: the contribution of substructure j to
the molecule HV is exactly H_sub[j], which means

    raw_M without j   =   raw_M  -  H_sub[j]    (when bit_j(M) = 1)

so removing a substructure from a molecule's HV is a SUBTRACTION on the raw sum,
followed by sign-quantization. This is the algebraic "unbind" operation that
neural-net interpretability methods do not have access to.
"""
from __future__ import annotations
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


class SubstructureEncoder:
    """ECFP substructure-bundle encoder with raw-sum storage."""

    def __init__(self, n_bits: int = 1024, D: int = 10000,
                 radius: int = 2, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.H_sub = np.sign(rng.standard_normal((n_bits, D))).astype(np.float32)
        self.H_sub[self.H_sub == 0] = 1.0
        self.n_bits = n_bits
        self.D = D
        self.radius = radius
        self.seed = seed

    def fp_bits(self, mol) -> np.ndarray:
        """Return the ECFP bit vector for a molecule, shape (n_bits,) of 0/1."""
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.n_bits)
        return np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")

    def encode(self, mol):
        """Encode a single molecule.
        Returns (H, raw, active_idx) where
          H          : (D,) bipolar molecule HV
          raw        : (D,) raw unquantized bundle sum
          active_idx : (n_active,) indices of ECFP substructures present
        """
        bits = self.fp_bits(mol)
        active_idx = np.flatnonzero(bits).astype(np.int64)
        if len(active_idx) == 0:
            raw = np.zeros(self.D, dtype=np.float32)
        else:
            raw = self.H_sub[active_idx].sum(0)
        H = np.sign(raw).astype(np.float32)
        H[H == 0] = 1.0
        return H, raw, active_idx

    def encode_batch(self, mols):
        """Encode many molecules; returns stacked H, raw arrays and a list of active_idx."""
        Hs = np.zeros((len(mols), self.D), dtype=np.float32)
        raws = np.zeros((len(mols), self.D), dtype=np.float32)
        actives = []
        for i, m in enumerate(mols):
            H, r, a = self.encode(m)
            Hs[i] = H; raws[i] = r; actives.append(a)
        return Hs, raws, actives

    def remove(self, raw: np.ndarray, idx_to_remove: np.ndarray) -> np.ndarray:
        """Return raw bundle with the given substructure indices subtracted."""
        if len(idx_to_remove) == 0:
            return raw
        return raw - self.H_sub[idx_to_remove].sum(0)

    def bipolarize(self, raw: np.ndarray) -> np.ndarray:
        H = np.sign(raw).astype(np.float32)
        H[H == 0] = 1.0
        return H
