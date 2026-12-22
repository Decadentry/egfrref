"""Survey helpers: Rao-Wu rescaling bootstrap over PSUs within strata, cluster folds, weighted proportions."""

from __future__ import annotations

import numpy as np


def rao_wu_weights(strata: np.ndarray, psu: np.ndarray, w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One Rao-Wu (1988) rescaling bootstrap replicate of the weights (m_h = n_h - 1 PSUs drawn per stratum).

    Strata with a single PSU keep their weights. Returns replicate weights (zero for undrawn PSUs).
    """
    strata = np.asarray(strata)
    psu = np.asarray(psu)
    w = np.asarray(w, dtype=float)
    out = w.copy()
    for h in np.unique(strata):
        idx = np.where(strata == h)[0]
        units = np.unique(psu[idx])
        n_h = units.size
        if n_h < 2:
            continue
        draws = rng.choice(units, size=n_h - 1, replace=True)
        counts = {u: int(np.sum(draws == u)) for u in units}
        mult = np.array([counts[p] for p in psu[idx]]) * n_h / (n_h - 1)
        out[idx] = w[idx] * mult
    return out


def cluster_folds(cluster_ids: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Assign each observation to one of k folds so that whole clusters (e.g. cycle x stratum x PSU) stay together."""
    ids = np.asarray(cluster_ids)
    uniq = np.unique(ids)
    perm = rng.permutation(uniq)
    fold_of = {u: i % k for i, u in enumerate(perm)}
    return np.array([fold_of[u] for u in ids])


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(x)
    return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok]))
