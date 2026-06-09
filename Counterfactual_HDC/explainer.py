"""
Counterfactual explainer: find minimal substructure set whose removal flips the
HDC classifier's prediction.

Three algorithms:
  - greedy_unbind   : HDC-native, repeatedly remove the substructure whose
                      unbind most reduces (or increases for negative class)
                      the prediction margin.
  - brute_force_min : exhaustive search up to size k_max (NP-hard but feasible
                      for k_max in {1, 2, 3} given ~50 active substructures).
  - random_baseline : remove random substructures until prediction flips.

All three return (removed_indices, final_score) or (None, None) if no flip
was achieved within the budget.
"""
from __future__ import annotations
import itertools
import numpy as np
from .encoder import SubstructureEncoder
from .classifier import ProtoClassifier


def _flipped(orig_pred: int, score: float) -> bool:
    new_pred = int(score > 0)
    return new_pred != orig_pred


def greedy_unbind(raw_M: np.ndarray, active_idx: np.ndarray,
                  encoder: SubstructureEncoder, clf: ProtoClassifier,
                  max_steps: int | None = None):
    """Greedy minimal-S via HDC unbind on the raw bundle.

    At each step, evaluate the marginal effect of unbinding each remaining
    substructure (raw - H_sub[j]) and pick the one whose removal moves the
    score furthest in the flipping direction. Stop when prediction flips.

    Time complexity: O(|active|^2 * D) worst case; in practice ~|active|*flip_size.
    """
    if len(active_idx) == 0:
        return None, None
    orig_score = clf.score_from_raw(raw_M)
    orig_pred = int(orig_score > 0)
    # direction we want the score to move:
    #   if orig_pred == 1, want score to DECREASE (toward 0 or below)
    #   if orig_pred == 0, want score to INCREASE
    sign_dir = -1.0 if orig_pred == 1 else +1.0

    raw = raw_M.copy()
    remaining = list(active_idx)
    removed: list[int] = []
    steps = 0
    budget = max_steps if max_steps is not None else len(active_idx)
    while steps < budget and remaining:
        best_j = None
        best_delta = -np.inf  # we want to maximize sign_dir * (new_score - orig_score)
        best_new_score = None
        for j in remaining:
            new_raw = raw - encoder.H_sub[j]
            s = clf.score_from_raw(new_raw)
            delta = sign_dir * (s - clf.score_from_raw(raw))
            if delta > best_delta:
                best_delta = delta
                best_j = j
                best_new_score = s
        if best_j is None:
            break
        raw = raw - encoder.H_sub[best_j]
        removed.append(int(best_j))
        remaining.remove(best_j)
        steps += 1
        if _flipped(orig_pred, best_new_score):
            return removed, float(best_new_score)
    return None, None


def brute_force_min(raw_M: np.ndarray, active_idx: np.ndarray,
                    encoder: SubstructureEncoder, clf: ProtoClassifier,
                    k_max: int = 3, top_singles: int | None = None):
    """Exhaustive search over subsets of active substructures up to size k_max.

    Returns the SMALLEST subset whose removal flips the prediction. Ties broken
    by lowest |final score| (i.e. furthest into the flipped class).

    To keep runtime reasonable, restrict the candidate pool to the top-N
    substructures by single-removal effect (top_singles parameter). If None,
    uses all active substructures (genuine exhaustive search).
    """
    if len(active_idx) == 0:
        return None, None
    orig_score = clf.score_from_raw(raw_M)
    orig_pred = int(orig_score > 0)
    sign_dir = -1.0 if orig_pred == 1 else +1.0

    # rank singles
    singles_delta = []
    for j in active_idx:
        new_raw = raw_M - encoder.H_sub[j]
        s = clf.score_from_raw(new_raw)
        singles_delta.append((float(sign_dir * (s - orig_score)), int(j), s))
    singles_delta.sort(reverse=True)

    if top_singles is not None:
        pool = [t[1] for t in singles_delta[:top_singles]]
    else:
        pool = [t[1] for t in singles_delta]

    best_set = None
    best_size = np.inf
    best_score = None
    for k in range(1, min(k_max, len(pool)) + 1):
        # already-flipped at smaller k? then stop
        if best_set is not None and best_size <= k:
            break
        for S in itertools.combinations(pool, k):
            new_raw = encoder.remove(raw_M, np.array(S, dtype=np.int64))
            s = clf.score_from_raw(new_raw)
            if _flipped(orig_pred, s):
                # prefer smaller k; within k, prefer further-into-flipped (larger |s| in flip direction)
                if k < best_size or (k == best_size and sign_dir * s > sign_dir * (best_score or orig_score)):
                    best_set = list(S); best_size = k; best_score = s
    if best_set is None:
        return None, None
    return [int(j) for j in best_set], float(best_score)


def random_baseline(raw_M: np.ndarray, active_idx: np.ndarray,
                    encoder: SubstructureEncoder, clf: ProtoClassifier,
                    max_steps: int | None = None, seed: int = 0):
    """Remove random active substructures one at a time until prediction flips."""
    if len(active_idx) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    orig_score = clf.score_from_raw(raw_M)
    orig_pred = int(orig_score > 0)
    order = rng.permutation(active_idx)
    raw = raw_M.copy()
    removed = []
    budget = max_steps if max_steps is not None else len(order)
    for j in order[:budget]:
        raw = raw - encoder.H_sub[j]
        removed.append(int(j))
        s = clf.score_from_raw(raw)
        if _flipped(orig_pred, s):
            return removed, float(s)
    return None, None


def linear_saliency_greedy(raw_M: np.ndarray, active_idx: np.ndarray,
                           encoder: SubstructureEncoder, clf: ProtoClassifier,
                           max_steps: int | None = None):
    """Greedy counterfactual using LINEAR-APPROXIMATION saliency to rank removals.

    This is the natural interpretability baseline on the SAME HDC classifier:
    at each step, rank candidate removals by a LINEAR (gradient × input) score
    change, then pick the top-ranked candidate and actually remove it. Stop
    when the EXACT prediction flips.

    Compare to `greedy_unbind`, which RE-EVALUATES the exact score for each
    candidate at every step (and is therefore more accurate but more expensive).

    The score function on the *raw* (continuous) bundle is
        f(raw) = (raw · p+) / ||raw||  -  (raw · p-) / ||raw||
    and its gradient w.r.t. raw is
        ∇f(raw) = (p+ - p-) / ||raw||  -  (raw · (p+ - p-) / ||raw||^3) raw.
    The linear approximation to the change in f from removing substructure j is
        Δf(j) ≈ ∇f(raw) · (- H_sub[j])
    and we want to MAXIMIZE the flip-direction component.
    """
    if len(active_idx) == 0:
        return None, None
    orig_score = clf.score_from_raw(raw_M)
    orig_pred = int(orig_score > 0)
    sign_dir = -1.0 if orig_pred == 1 else +1.0

    raw = raw_M.copy()
    remaining = list(active_idx)
    removed: list[int] = []
    budget = max_steps if max_steps is not None else len(active_idx)
    delta_p = clf.pp - clf.pn   # (D,)

    while len(removed) < budget and remaining:
        norm = float(np.linalg.norm(raw)) + 1e-12
        # gradient of the continuous-cosine score at the current raw
        grad = delta_p / norm - (float(raw @ delta_p) / (norm ** 3)) * raw
        idx = np.asarray(remaining, dtype=np.int64)
        # predicted score change for removing j = grad · (-H_sub[j]) ; flip direction = sign_dir * that
        pred_flip_delta = -sign_dir * (encoder.H_sub[idx] @ grad)
        best_local = int(np.argmax(pred_flip_delta))
        best_j = int(idx[best_local])

        raw = raw - encoder.H_sub[best_j]
        removed.append(best_j)
        remaining.remove(best_j)
        new_score = clf.score_from_raw(raw)
        if _flipped(orig_pred, new_score):
            return removed, float(new_score)
    return None, None


def hybrid_brute_then_greedy(raw_M: np.ndarray, active_idx: np.ndarray,
                             encoder: SubstructureEncoder, clf: ProtoClassifier,
                             k_max: int = 3, top_singles: int = 15):
    """Try brute_force_min first; fall back to greedy_unbind if brute fails.

    Reports two extra fields:
        ('brute', removed, score) if brute succeeded
        ('greedy', removed, score) otherwise
    """
    rmv, sc = brute_force_min(raw_M, active_idx, encoder, clf,
                              k_max=k_max, top_singles=top_singles)
    if rmv is not None:
        return ("brute", rmv, sc)
    rmv, sc = greedy_unbind(raw_M, active_idx, encoder, clf)
    if rmv is not None:
        return ("greedy", rmv, sc)
    return (None, None, None)
