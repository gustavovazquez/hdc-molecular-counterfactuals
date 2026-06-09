"""
Statistical significance tests over the 200-mol x 5-seed results.

Loads the per-molecule raw arrays saved by each experiment script (results/*.pkl)
and computes paired tests:

  1. SIZE comparisons (baselines.pkl): on molecules where BOTH methods succeed,
     is method A's |S| significantly different from method B's?
       - Wilcoxon signed-rank (primary; |S| is a non-normal count)
       - paired t-test (secondary, for reference)
     Pairs tested: greedy vs linear_sal, greedy vs random, greedy vs hybrid.

  2. GRADIENT/EXACT GAP (mlp_baseline.pkl, gin_baseline.pkl): on molecules where
     both exact and gradient succeed, is gradient |S| > exact |S|?
       - Wilcoxon signed-rank, one-sided (gradient >= exact)
       - report mean gap + 95% bootstrap CI

  3. SUCCESS-RATE comparisons (logreg vs hdc): two-proportion z-test on the
     fraction of molecules with a counterfactual. (HDC=100% vs LR<100%.)

  4. TRANSFER asymmetry (transfer.pkl): for each ordered pair (A,B), report
     transfer rate with a Wilson 95% CI; flag asymmetric pairs where the CIs
     of A->B and B->A do not overlap.

All molecule-level arrays are pooled across the 5 seeds. Within a (dataset,
seed, run) the molecule order is shared across methods, so index i is the same
molecule => the comparison is genuinely paired.

Run:  python -m Counterfactual_HDC.paired_tests
"""
from __future__ import annotations
import os
import sys
import pickle
import numpy as np

try:
    from scipy import stats
except Exception as e:
    print("scipy required:", e); sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DATASETS = ["bbbp", "bace", "clintox"]


def load(name):
    path = os.path.join(RES, f"{name}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (center - half, center + half)


def _algo_dict(run, algo):
    """baselines stores run[algo]; mlp/gin nest under run['results'][algo]."""
    if algo in run:
        return run[algo]
    return run["results"][algo]


def paired_arrays(runs, algo_a, algo_b):
    """Pool per-molecule (size_a, size_b) across runs for molecules where BOTH
    methods succeeded. Returns two numpy arrays of equal length."""
    A, B = [], []
    for run in runs:
        ra = _algo_dict(run, algo_a); rb = _algo_dict(run, algo_b)
        for sa, oka, sb, okb in zip(ra["sizes"], ra["success"],
                                    rb["sizes"], rb["success"]):
            if oka and okb:
                A.append(sa); B.append(sb)
    return np.array(A, dtype=float), np.array(B, dtype=float)


def report_size_comparisons():
    print("\n" + "=" * 70)
    print("1. SIZE COMPARISONS (baselines.pkl) — Wilcoxon signed-rank, paired")
    print("=" * 70)
    d = load("baselines")
    if d is None:
        print("  baselines.pkl not found (experiment still running?)"); return
    pairs = [("greedy", "linear_sal"), ("greedy", "random"), ("greedy", "hybrid")]
    for ds in DATASETS:
        runs = d["raw"].get(ds)
        if runs is None: continue
        print(f"\n  [{ds}]")
        for a, b in pairs:
            A, B = paired_arrays(runs, a, b)
            if len(A) < 5:
                print(f"    {a} vs {b}: too few paired ({len(A)})"); continue
            diff = A - B
            try:
                w_stat, w_p = stats.wilcoxon(A, B)
            except ValueError:
                w_p = float("nan")
            t_stat, t_p = stats.ttest_rel(A, B)
            star = "***" if w_p < 1e-3 else "**" if w_p < 1e-2 else "*" if w_p < 0.05 else "ns"
            print(f"    {a:>10} (|S|={A.mean():.2f}) vs {b:<10} (|S|={B.mean():.2f}) "
                  f"d={diff.mean():+.2f}  Wilcoxon p={w_p:.1e} [{star}]  "
                  f"(n={len(A)})")


def report_gap(name, label):
    print("\n" + "=" * 70)
    print(f"2. GRADIENT/EXACT GAP ({name}.pkl) — {label}")
    print("=" * 70)
    d = load(name)
    if d is None:
        print(f"  {name}.pkl not found (experiment still running?)"); return
    for ds in DATASETS:
        runs = d["raw"].get(ds)
        if runs is None: continue
        ex, gr = paired_arrays(runs, "exact", "gradient")
        if len(ex) < 5:
            print(f"  [{ds}] too few paired ({len(ex)})"); continue
        gap = gr - ex
        # one-sided Wilcoxon: gradient >= exact
        try:
            w_stat, w_p = stats.wilcoxon(gr, ex, alternative="greater")
        except ValueError:
            w_p = float("nan")
        # bootstrap CI for mean gap
        rng = np.random.default_rng(0)
        boots = [rng.choice(gap, len(gap), replace=True).mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        star = "***" if w_p < 1e-3 else "**" if w_p < 1e-2 else "*" if w_p < 0.05 else "ns"
        print(f"  [{ds}] exact |S|={ex.mean():.2f}  gradient |S|={gr.mean():.2f}  "
              f"gap={gap.mean():+.2f} [95% CI {lo:+.2f},{hi:+.2f}]  "
              f"Wilcoxon(grad>exact) p={w_p:.1e} [{star}]  (n={len(ex)})")


def report_success_rates():
    print("\n" + "=" * 70)
    print("3. SUCCESS-RATE: HDC (100%?) vs LogReg — two-proportion comparison")
    print("=" * 70)
    db = load("baselines"); dl = load("logreg_baseline")
    if db is None or dl is None:
        print("  need baselines.pkl + logreg_baseline.pkl"); return
    for ds in DATASETS:
        rb = db["raw"].get(ds); rl = dl["raw"].get(ds)
        if rb is None or rl is None: continue
        # HDC success from baselines greedy
        hdc_succ = [ok for run in rb for ok in run["greedy"]["success"]]
        lr_succ = [ok for run in rl for ok in run["results"]["success"]]
        kh, nh = sum(hdc_succ), len(hdc_succ)
        kl, nl = sum(lr_succ), len(lr_succ)
        ph, pl = kh / nh, kl / nl
        ci_h = wilson_ci(kh, nh); ci_l = wilson_ci(kl, nl)
        # two-proportion z-test
        p_pool = (kh + kl) / (nh + nl)
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / nh + 1 / nl))
        z = (ph - pl) / se if se > 0 else float("inf")
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        star = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"
        print(f"  [{ds}] HDC succ={ph:.3f} [{ci_h[0]:.3f},{ci_h[1]:.3f}]  "
              f"LR succ={pl:.3f} [{ci_l[0]:.3f},{ci_l[1]:.3f}]  "
              f"z={z:.1f} p={p:.1e} [{star}]")


def report_transfer():
    print("\n" + "=" * 70)
    print("4. TRANSFER ASYMMETRY (transfer.pkl) — Wilson 95% CIs, flag non-overlap")
    print("=" * 70)
    d = load("transfer")
    if d is None:
        print("  transfer.pkl not found (experiment still running?)"); return
    methods = ["hdc", "lr", "mlp", "gin"]
    for ds in DATASETS:
        runs = d["raw"].get(ds)
        if runs is None: continue
        print(f"\n  [{ds}] pooling per-mol transfer outcomes across seeds")
        # pool binary outcomes per (src,tgt) across seeds
        pooled = {s: {t: [] for t in methods} for s in methods}
        for run in runs:
            tr = run.get("transfer")
            if tr is None: continue
            for s in methods:
                for t in methods:
                    pooled[s][t].extend(tr[s][t])
        # report off-diagonal pairs + asymmetry
        for i, a in enumerate(methods):
            for b in methods[i+1:]:
                ab = pooled[a][b]; ba = pooled[b][a]
                if not ab or not ba: continue
                kab, nab = sum(ab), len(ab); kba, nba = sum(ba), len(ba)
                rab, rba = kab / nab, kba / nba
                ci_ab = wilson_ci(kab, nab); ci_ba = wilson_ci(kba, nba)
                nonoverlap = (ci_ab[0] > ci_ba[1]) or (ci_ba[0] > ci_ab[1])
                flag = "  <== ASYMMETRIC" if nonoverlap else ""
                print(f"    {a}->{b}={rab:.2f} [{ci_ab[0]:.2f},{ci_ab[1]:.2f}] (n={nab})   "
                      f"{b}->{a}={rba:.2f} [{ci_ba[0]:.2f},{ci_ba[1]:.2f}] (n={nba}){flag}")


def main():
    print("PAIRED SIGNIFICANCE TESTS over 200-mol x 5-seed results")
    print(f"results dir: {RES}")
    avail = [f for f in os.listdir(RES)] if os.path.isdir(RES) else []
    print(f"available pickles: {sorted(avail)}")
    report_size_comparisons()
    report_gap("mlp_baseline", "MLP (expect small gap)")
    report_gap("gin_baseline", "GIN (expect large gap)")
    report_success_rates()
    report_transfer()
    print("\nDone. (* p<.05, ** p<.01, *** p<.001, ns = not significant)")


if __name__ == "__main__":
    main()
