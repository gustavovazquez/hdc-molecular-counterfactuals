"""
Premise check for "Beyond Binding" (Explainer_Simple.md S9).

The paper's whole motivation rests on one empirical premise:

    P1: the views HDBind binds (DECFP, MoLFormer, MolCLR) are REDUNDANT,
        and binding redundant views degrades the similarity kernel, so a
        bundle/adaptive operator should beat fixed bind (HDB-Combo).

This script measures view redundancy and demonstrates its effect on the
bind vs bundle similarity kernel.

WHY THESE METRICS (and not coordinate-wise correlation):
    The three views live in DIFFERENT random bases (different random
    projections / bit assignments). Coordinate d of the MoLFormer HV and
    coordinate d of the MolCLR HV are unrelated, so a coordinate-wise
    comparison is meaningless. The only basis-invariant way to compare two
    holographic representations is through the SIMILARITY STRUCTURE each
    induces over molecules:
        - linear CKA   (Centered Kernel Alignment) -- invariant to rotation
                        and isotropic scaling; the right tool under holography.
        - RSA (Spearman on pairwise-similarity matrices) -- rank-robust.

MECHANISM (corrected): binding does NOT literally collapse to the all-ones
vector unless the two HVs are the SAME vector (same basis). In general,
    <a x b, a' x b'> / D  ~=  rho(a,a') * rho(b,b')      (when a,b independent)
so the bind kernel is the PRODUCT of per-view kernels. When views are
redundant (rho_a ~= rho_b) this becomes rho^2: similarities inflate toward 1,
dynamic range / class margin compresses, and sign information is lost. The
all-ones collapse is only the same-basis limiting case (shown below).

Run:  python premise_check_view_redundancy.py
Deps: numpy, scipy
"""

from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr


# --------------------------------------------------------------------------- #
# Basis-invariant redundancy metrics
# --------------------------------------------------------------------------- #
def _center_gram(K: np.ndarray) -> np.ndarray:
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two (n x d) representations. In [0, 1].
    Invariant to orthogonal transforms and isotropic scaling => basis-safe."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    # HSIC via Gram matrices, but use the efficient feature-space form.
    xty = X.T @ Y
    xtx = X.T @ X
    yty = Y.T @ Y
    num = np.sum(xty * xty)
    den = np.sqrt(np.sum(xtx * xtx) * np.sum(yty * yty))
    return float(num / den) if den > 0 else 0.0


def rsa_spearman(X: np.ndarray, Y: np.ndarray, max_n: int = 800, seed: int = 0) -> float:
    """RSA: Spearman corr between the off-diagonal cosine-similarity matrices."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if n > max_n:
        idx = rng.choice(n, max_n, replace=False)
        X, Y = X[idx], Y[idx]
    Sx = _cos_sim_matrix(X)
    Sy = _cos_sim_matrix(Y)
    iu = np.triu_indices(Sx.shape[0], k=1)
    rho, _ = spearmanr(Sx[iu], Sy[iu])
    return float(rho)


def _cos_sim_matrix(X: np.ndarray) -> np.ndarray:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return Xn @ Xn.T


# --------------------------------------------------------------------------- #
# HDC pieces
# --------------------------------------------------------------------------- #
def project_bipolar(E: np.ndarray, D: int, seed: int) -> np.ndarray:
    """Random-project embedding E (n x k) to D dims and sign-quantize -> {-1,+1}.
    Mimics HDBind's HDB-* random-projection encoders."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((E.shape[1], D))
    Z = E @ W
    H = np.sign(Z)
    H[H == 0] = 1
    return H.astype(np.float32)


def fuse_bind(*Hs: np.ndarray) -> np.ndarray:
    out = Hs[0].copy()
    for H in Hs[1:]:
        out = out * H
    return out


def fuse_bundle(*Hs: np.ndarray, weights=None) -> np.ndarray:
    weights = weights or [1.0] * len(Hs)
    acc = sum(w * H for w, H in zip(weights, Hs))
    out = np.sign(acc)
    out[out == 0] = 1
    return out.astype(np.float32)


def proto_accuracy(H: np.ndarray, y: np.ndarray, train_frac: float = 0.6,
                   seed: int = 0) -> float:
    """HDC-style nearest-class-prototype accuracy (bundle prototypes, cosine)."""
    rng = np.random.default_rng(seed)
    n = H.shape[0]
    perm = rng.permutation(n)
    ntr = int(train_frac * n)
    tr, te = perm[:ntr], perm[ntr:]
    classes = np.unique(y)
    protos = np.stack([H[tr][y[tr] == c].sum(0) for c in classes])
    protos = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-12)
    Hte = H[te] / (np.linalg.norm(H[te], axis=1, keepdims=True) + 1e-12)
    pred = classes[np.argmax(Hte @ protos.T, axis=1)]
    return float((pred == y[te]).mean())


# --------------------------------------------------------------------------- #
# Synthetic two-view generator with controllable redundancy
# --------------------------------------------------------------------------- #
def make_two_views(n=1000, k=32, redundancy=0.5, class_sep=1.2,
                   noise=1.0, seed=0):
    """Two views sharing a class-carrying COMMON latent plus independent
    PRIVATE noise. `redundancy` r in [0,1] = shared fraction.
        r -> 1 : views nearly identical (max redundancy)
        r -> 0 : views share only the class signal in common, else independent
    Class signal lives in the common latent, so at low r bind can DENOISE
    (signal in both, noise independent) -> the crossover is reproducible."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    direction = rng.standard_normal(k)
    direction /= np.linalg.norm(direction)
    common = rng.standard_normal((n, k)) + class_sep * (y[:, None] - 0.5) * 2 * direction
    priv_a = noise * rng.standard_normal((n, k))
    priv_b = noise * rng.standard_normal((n, k))
    r = np.sqrt(redundancy)
    s = np.sqrt(1 - redundancy)
    Ea = r * common + s * priv_a
    Eb = r * common + s * priv_b
    return Ea, Eb, y


# --------------------------------------------------------------------------- #
# Signal-TYPE generator: additive (favors bundle) vs interaction (favors bind)
# --------------------------------------------------------------------------- #
def make_mixed_views(n=1000, D=10000, frac_interaction=0.5, add_strength=0.6,
                     seed=0):
    """Build two bipolar views whose class signal is split between:
      - an ADDITIVE block: both views linearly carry the class direction
        (bundle aggregates it; bind loses it to sign-squaring), and
      - an INTERACTION block: class is recoverable only from the PRODUCT
        Ha*Hb (bind recovers it exactly; single views & bundle see noise).
    `frac_interaction` f in [0,1] sweeps from purely additive (f=0) to purely
    interaction (f=1). Predicts a crossover: bundle wins at low f, bind at high f.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    cls = (2 * y - 1).astype(np.float32)                 # +/-1
    d_int = int(frac_interaction * D)
    d_add = D - d_int

    # additive block: both views correlate with cls * g_add (independent noise)
    g_add = np.sign(rng.standard_normal(d_add)).astype(np.float32)
    a_add = np.sign(add_strength * cls[:, None] * g_add + rng.standard_normal((n, d_add)))
    b_add = np.sign(add_strength * cls[:, None] * g_add + rng.standard_normal((n, d_add)))

    # interaction block: Ha=base, Hb=base*(cls*K) => Ha*Hb = cls*K (class pattern)
    K_int = np.sign(rng.standard_normal(d_int)).astype(np.float32)
    base = np.sign(rng.standard_normal((n, d_int))).astype(np.float32)
    a_int = base
    b_int = base * (cls[:, None] * K_int)

    Ha = np.concatenate([a_add, a_int], axis=1).astype(np.float32)
    Hb = np.concatenate([b_add, b_int], axis=1).astype(np.float32)
    Ha[Ha == 0] = 1
    Hb[Hb == 0] = 1
    return Ha, Hb, y


def run_demo_crossover(D=10000, n=1000, seed=0):
    print(f"\n=== SIGNAL TYPE: additive (bundle) <-> interaction (bind) "
          f"| D={D}, n={n} ===")
    header = (f"{'f_inter':>8} {'acc_A':>7} {'acc_B':>7} "
              f"{'acc_BIND':>9} {'acc_BUND':>9} {'winner':>8}")
    print(header)
    print("-" * len(header))
    for f in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        Ha, Hb, y = make_mixed_views(n=n, D=D, frac_interaction=f, seed=seed)
        acc_a = proto_accuracy(Ha, y, seed=seed)
        acc_b = proto_accuracy(Hb, y, seed=seed)
        acc_bind = proto_accuracy(fuse_bind(Ha, Hb), y, seed=seed)
        acc_bund = proto_accuracy(fuse_bundle(Ha, Hb), y, seed=seed)
        winner = "BIND" if acc_bind > acc_bund else "BUNDLE"
        print(f"{f:>8.2f} {acc_a:>7.3f} {acc_b:>7.3f} "
              f"{acc_bind:>9.3f} {acc_bund:>9.3f} {winner:>8}")


# --------------------------------------------------------------------------- #
# Demo / verdict
# --------------------------------------------------------------------------- #
def run_demo(D=10000, n=1000, same_basis=False, seed=0):
    case = "SAME basis (limiting / all-ones case)" if same_basis else \
           "DIFFERENT bases (realistic: DECFP vs MoLFormer-style)"
    print(f"\n=== {case} | D={D}, n={n} ===")
    header = (f"{'r(redund)':>10} {'CKA':>7} {'RSA':>7} "
              f"{'acc_A':>7} {'acc_B':>7} {'acc_BIND':>9} {'acc_BUND':>9} "
              f"{'simBIND':>8} {'simBUND':>8} {'meanHV':>7}")
    print(header)
    print("-" * len(header))
    for r in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
        Ea, Eb, y = make_two_views(n=n, redundancy=r, seed=seed)
        cka = linear_cka(Ea, Eb)
        rsa = rsa_spearman(Ea, Eb, seed=seed)
        Ha = project_bipolar(Ea, D, seed=seed + 1)
        Hb = project_bipolar(Eb, D, seed=seed + 1 if same_basis else seed + 2)
        Hbind = fuse_bind(Ha, Hb)
        Hbund = fuse_bundle(Ha, Hb)
        acc_a = proto_accuracy(Ha, y, seed=seed)
        acc_b = proto_accuracy(Hb, y, seed=seed)
        acc_bind = proto_accuracy(Hbind, y, seed=seed)
        acc_bund = proto_accuracy(Hbund, y, seed=seed)
        # mean pairwise similarity (kernel inflation indicator)
        sim_bind = _offdiag_mean_sim(Hbind, seed)
        sim_bund = _offdiag_mean_sim(Hbund, seed)
        mean_hv = float(Hbind.mean())  # -> 1.0 signals all-ones collapse
        print(f"{r:>10.2f} {cka:>7.3f} {rsa:>7.3f} "
              f"{acc_a:>7.3f} {acc_b:>7.3f} {acc_bind:>9.3f} {acc_bund:>9.3f} "
              f"{sim_bind:>8.3f} {sim_bund:>8.3f} {mean_hv:>7.3f}")


def _offdiag_mean_sim(H, seed, max_n=400):
    rng = np.random.default_rng(seed)
    if H.shape[0] > max_n:
        H = H[rng.choice(H.shape[0], max_n, replace=False)]
    S = _cos_sim_matrix(H)
    iu = np.triu_indices(S.shape[0], k=1)
    return float(S[iu].mean())


# --------------------------------------------------------------------------- #
# Real-data hook (fill in once LLNL/hdbind outputs are available)
# --------------------------------------------------------------------------- #
def analyze_real_views(views: dict[str, np.ndarray], y: np.ndarray | None = None):
    """`views`: {name -> array (n_molecules x dim)} for DECFP / HDB-MoLFormer /
    HDB-MolCLR on ONE dataset+split. Pre-HV embeddings OR the bipolar HVs both
    work for CKA/RSA. Prints the redundancy matrix; if y given, also reports
    bind vs bundle prototype accuracy for each view pair."""
    names = list(views)
    print("\n=== REAL VIEWS: pairwise redundancy (CKA / RSA) ===")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            cka = linear_cka(views[a], views[b])
            rsa = rsa_spearman(views[a], views[b])
            line = f"  {a:>16} vs {b:<16}  CKA={cka:.3f}  RSA={rsa:.3f}"
            if y is not None:
                D = 10000
                Ha = project_bipolar(views[a], D, 1)
                Hb = project_bipolar(views[b], D, 2)
                ab = proto_accuracy(fuse_bind(Ha, Hb), y)
                bu = proto_accuracy(fuse_bundle(Ha, Hb), y)
                line += f"  acc[bind]={ab:.3f} acc[bundle]={bu:.3f}"
            print(line)


def verdict():
    print("\n=== HOW TO READ THIS ===")
    print("P1 is SUPPORTED if, as redundancy (CKA/RSA) rises:")
    print("  - acc_BIND degrades toward / below the single-view accuracies,")
    print("  - acc_BUND stays robust,  and  simBIND inflates (kernel squaring).")
    print("A CROSSOVER (bind wins at low r, bundle wins at high r) is the")
    print("empirical signature the crossover theorem (proposal S5) predicts.")
    print("In the SAME-basis run, meanHV -> 1.0 at r=1 = literal all-ones collapse")
    print("(the limiting case; real DECFP-vs-MoLFormer is the DIFFERENT-basis run).")
    print("\nNext: replace synthetic data with real hdbind view arrays via")
    print("analyze_real_views(...) to confirm the premise on MoleculeNet/LIT-PCBA.")


if __name__ == "__main__":
    run_demo(same_basis=False)
    run_demo(same_basis=True)
    run_demo_crossover()
    verdict()
