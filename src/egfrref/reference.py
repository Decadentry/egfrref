"""Age-specific reference curves: LMS (Box-Cox Cole-Green) model and weighted quantile regression.

The LMS model (Cole & Green, Stat Med 1992) assumes that, at each age x, y > 0 follows a Box-Cox normal
distribution: z = ((y/mu)^nu - 1) / (nu * sigma) ~ N(0, 1). mu(x) (median) and sigma(x) (approximate
coefficient of variation) are smooth functions of age (restricted cubic splines with log links); nu (skewness)
is a constant or a linear function of age. Parameters are estimated by survey-weighted pseudo-maximum
likelihood. This is the BCCG family of GAMLSS with parametric (regression-spline) smoothers instead of
penalised splines. Research and education use only; not a medical device.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, sparse, stats


def rcs_knots(x: np.ndarray, n_knots: int, w: np.ndarray | None = None) -> np.ndarray:
    """Knots at Harrell's recommended quantiles of x (weighted if w given)."""
    probs = {3: [0.10, 0.50, 0.90], 4: [0.05, 0.35, 0.65, 0.95], 5: [0.05, 0.275, 0.50, 0.725, 0.95],
             6: [0.05, 0.23, 0.41, 0.59, 0.77, 0.95], 7: [0.025, 0.1833, 0.3417, 0.50, 0.6583, 0.8167, 0.975]}
    if n_knots not in probs:
        raise ValueError("n_knots must be 3-7")
    return np.array([weighted_quantile(x, p, w) for p in probs[n_knots]])


def spline_basis(x: np.ndarray, knots: np.ndarray | None) -> np.ndarray:
    """Restricted (natural) cubic spline design matrix with intercept: [1, x, s_1..s_{k-2}].

    knots=None gives a linear basis [1, x]. x is centred/scaled internally by the knot range for stability.
    """
    x = np.asarray(x, dtype=float)
    if knots is None or len(knots) == 0:
        return np.column_stack([np.ones_like(x), (x - 50.0) / 30.0])
    t = np.asarray(knots, dtype=float)
    k = len(t)
    scale = (t[-1] - t[0]) ** 2
    cols = [np.ones_like(x), (x - 50.0) / 30.0]
    def pos3(v: np.ndarray) -> np.ndarray:
        return np.clip(v, 0, None) ** 3
    for j in range(k - 2):
        term = (pos3(x - t[j]) - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
        cols.append(term / scale)
    return np.column_stack(cols)


def weighted_quantile(x: np.ndarray, p: float, w: np.ndarray | None = None) -> float:
    """Weighted quantile (inverse of the weighted empirical CDF, midpoint convention)."""
    x = np.asarray(x, dtype=float)
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    if x.size == 0:
        raise ValueError("empty input")
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float)
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws) - 0.5 * ws
    cw /= ws.sum()
    return float(np.interp(p, cw, xs))


@dataclass
class LMSModel:
    """A fitted LMS reference model (one sex)."""

    knots_mu: list[float]
    knots_sigma: list[float]
    nu_linear: bool
    beta_mu: list[float]
    beta_sigma: list[float]
    beta_nu: list[float]
    n: int = 0
    loglik: float = float("nan")
    meta: dict = field(default_factory=dict)

    def params(self, age: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mu, sigma, nu) at the given ages."""
        a = np.atleast_1d(np.asarray(age, dtype=float))
        mu = np.exp(spline_basis(a, np.array(self.knots_mu) if self.knots_mu else None) @ np.array(self.beta_mu))
        sigma = np.exp(spline_basis(a, np.array(self.knots_sigma) if self.knots_sigma else None)
                       @ np.array(self.beta_sigma))
        nu = (spline_basis(a, None) @ np.array(self.beta_nu)) if self.nu_linear else np.full_like(a, self.beta_nu[0])
        return mu, sigma, nu

    def centile(self, age: np.ndarray, p: float) -> np.ndarray:
        """Value of the p-th quantile (0 < p < 1) at each age."""
        if not 0 < p < 1:
            raise ValueError("p must be in (0, 1)")
        mu, sigma, nu = self.params(age)
        z = stats.norm.ppf(p)
        return _inv(z, mu, sigma, nu)

    def zscore(self, y: np.ndarray, age: np.ndarray) -> np.ndarray:
        """Box-Cox z-score of y at the given ages."""
        y = np.atleast_1d(np.asarray(y, dtype=float))
        if np.any(y <= 0):
            raise ValueError("values must be positive")
        mu, sigma, nu = self.params(age)
        return _z(y, mu, sigma, nu)

    def percentile(self, y: np.ndarray, age: np.ndarray) -> np.ndarray:
        """Reference percentile (0-100) of y at the given ages."""
        return 100 * stats.norm.cdf(self.zscore(y, age))

    def to_dict(self) -> dict:
        return {"knots_mu": self.knots_mu, "knots_sigma": self.knots_sigma, "nu_linear": self.nu_linear,
                "beta_mu": self.beta_mu, "beta_sigma": self.beta_sigma, "beta_nu": self.beta_nu,
                "n": self.n, "loglik": self.loglik, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> LMSModel:
        return cls(**{k: d[k] for k in ("knots_mu", "knots_sigma", "nu_linear", "beta_mu", "beta_sigma", "beta_nu")},
                   n=d.get("n", 0), loglik=d.get("loglik", float("nan")), meta=d.get("meta", {}))


def _z(y, mu, sigma, nu):
    small = np.abs(nu) < 1e-8
    nu_safe = np.where(small, 1.0, nu)
    return np.where(small, np.log(y / mu) / sigma, ((y / mu) ** nu_safe - 1) / (nu_safe * sigma))


def _inv(z, mu, sigma, nu):
    small = np.abs(nu) < 1e-8
    nu_safe = np.where(small, 1.0, nu)
    base = np.clip(1 + nu_safe * sigma * z, 1e-12, None)
    return np.where(small, mu * np.exp(sigma * z), mu * base ** (1 / nu_safe))


def fit_lms(age: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, n_knots_mu: int = 5,
            n_knots_sigma: int = 3, nu_linear: bool = False, knots_mu: np.ndarray | None = None,
            fixed_nu: float | None = None) -> LMSModel:
    """Fit an LMS model by (survey-)weighted pseudo-maximum likelihood.

    Weights are rescaled to sum to n, so the log-likelihood is on the sample scale. n_knots_sigma=0 gives a
    log-linear sigma; n_knots_mu must be 3-7 unless knots_mu is supplied. fixed_nu fixes the Box-Cox power
    (fixed_nu=1 gives a normal distribution with SD mu*sigma, i.e. the GAMLSS NO family with these smoothers).
    """
    if fixed_nu is not None and nu_linear:
        raise ValueError("fixed_nu and nu_linear cannot be combined")
    a = np.asarray(age, dtype=float)
    yy = np.asarray(y, dtype=float)
    if a.shape != yy.shape or a.ndim != 1:
        raise ValueError("age and y must be 1-D arrays of equal length")
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(yy)) or np.any(yy <= 0):
        raise ValueError("age and y must be finite and y positive")
    n = a.size
    if n < 30:
        raise ValueError("need at least 30 observations")
    ww = np.ones(n) if w is None else np.asarray(w, dtype=float)
    if ww.shape != a.shape or np.any(ww < 0) or ww.sum() <= 0:
        raise ValueError("weights must be non-negative, same length, positive total")
    ww = ww * n / ww.sum()
    km = np.asarray(knots_mu) if knots_mu is not None else rcs_knots(a, n_knots_mu, ww)
    ks = rcs_knots(a, n_knots_sigma, ww) if n_knots_sigma else None
    Bm = spline_basis(a, km)
    Bs = spline_basis(a, ks)
    Bn = spline_basis(a, None) if nu_linear else np.ones((n, 1))
    ly = np.log(yy)
    # start: weighted least squares on log y
    sw = np.sqrt(ww)
    bm0 = np.linalg.lstsq(Bm * sw[:, None], ly * sw, rcond=None)[0]
    resid = ly - Bm @ bm0
    bs0 = np.zeros(Bs.shape[1])
    bs0[0] = np.log(np.sqrt(np.average(resid**2, weights=ww)))
    bn0 = np.zeros(Bn.shape[1])
    bn0[0] = 1.0
    km_, ks_ = Bm.shape[1], Bs.shape[1]

    def nll(theta: np.ndarray) -> tuple[float, np.ndarray]:
        if fixed_nu is None:
            return _nll(theta, Bm, Bs, Bn, ly, ww)
        f, g = _nll(np.concatenate([theta, [fixed_nu]]), Bm, Bs, Bn, ly, ww)
        return f, g[:-1]

    theta0 = np.concatenate([bm0, bs0]) if fixed_nu is not None else np.concatenate([bm0, bs0, bn0])
    res = optimize.minimize(nll, theta0, jac=True, method="L-BFGS-B",
                            options={"maxiter": 20000, "gtol": 1e-8, "ftol": 1e-14})
    if not np.isfinite(res.fun):
        raise RuntimeError("LMS fit failed")
    th = np.concatenate([res.x, [fixed_nu]]) if fixed_nu is not None else res.x
    return LMSModel(knots_mu=[float(v) for v in km], knots_sigma=[float(v) for v in ks] if ks is not None else [],
                    nu_linear=nu_linear, beta_mu=th[:km_].tolist(), beta_sigma=th[km_:km_ + ks_].tolist(),
                    beta_nu=th[km_ + ks_:].tolist(), n=int(n), loglik=float(-res.fun),
                    meta={"converged": bool(res.success), "message": str(res.message),
                          "n_params": int(res.x.size), "fixed_nu": fixed_nu})


def _nll(theta, Bm, Bs, Bn, ly, ww):
    """Weighted negative BCCG log-likelihood and its gradient."""
    km_, ks_ = Bm.shape[1], Bs.shape[1]
    bm, bs, bn = theta[:km_], theta[km_:km_ + ks_], theta[km_ + ks_:]
    lmu = Bm @ bm
    lsig = Bs @ bs
    sig = np.exp(lsig)
    nu = Bn @ bn
    nus = np.where(np.abs(nu) < 1e-6, np.where(nu < 0, -1e-6, 1e-6), nu)
    r = ly - lmu
    e = np.exp(nus * r)
    z = (e - 1) / (nus * sig)
    nll_i = 0.5 * z**2 - (nus - 1) * ly + nus * lmu + lsig + 0.5 * np.log(2 * np.pi)
    f = float(np.sum(ww * nll_i))
    dz_dlmu = -e / sig
    dz_dnu = (r * e * nus - (e - 1)) / (nus**2 * sig)
    g_lmu = ww * (z * dz_dlmu + nus)
    g_lsig = ww * (1 - z**2)
    g_nu = ww * (z * dz_dnu - ly + lmu)
    return f, np.concatenate([Bm.T @ g_lmu, Bs.T @ g_lsig, Bn.T @ g_nu])


def weighted_quantile_regression(x: np.ndarray, y: np.ndarray, tau: float, w: np.ndarray | None = None,
                                 knots: np.ndarray | None = None) -> np.ndarray:
    """Weighted linear quantile regression of y on a spline basis of x (exact LP, HiGHS).

    Returns the coefficient vector for spline_basis(x, knots).
    """
    if not 0 < tau < 1:
        raise ValueError("tau must be in (0, 1)")
    X = spline_basis(np.asarray(x, dtype=float), knots)
    yy = np.asarray(y, dtype=float)
    n, k = X.shape
    ww = np.ones(n) if w is None else np.asarray(w, dtype=float) * n / np.sum(w)
    c = np.concatenate([np.zeros(2 * k), tau * ww, (1 - tau) * ww])
    eye = sparse.identity(n, format="csr")
    A = sparse.hstack([sparse.csr_matrix(X), sparse.csr_matrix(-X), eye, -eye], format="csr")
    res = optimize.linprog(c, A_eq=A, b_eq=yy, bounds=[(0, None)] * (2 * k + 2 * n), method="highs")
    if res.status != 0:
        raise RuntimeError(f"quantile regression failed: {res.message}")
    return res.x[:k] - res.x[k:2 * k]


@dataclass
class QuantileCurves:
    """Distribution-free reference curves: weighted spline quantile regression on a grid of probabilities.

    Crossing quantiles are removed by sorting the predicted values at each age (monotone rearrangement,
    Chernozhukov et al., Econometrica 2010). Percentiles of new values are found by linear interpolation.
    """

    knots: list[float]
    taus: list[float]
    coefs: list[list[float]]
    meta: dict = field(default_factory=dict)

    def quantiles(self, age: np.ndarray) -> np.ndarray:
        """Matrix (n_ages x n_taus) of rearranged quantiles."""
        a = np.atleast_1d(np.asarray(age, dtype=float))
        q = spline_basis(a, np.array(self.knots)) @ np.array(self.coefs).T
        return np.sort(q, axis=1)

    def centile(self, age: np.ndarray, p: float) -> np.ndarray:
        taus = np.array(self.taus)
        if not taus[0] <= p <= taus[-1]:
            raise ValueError(f"p must be within the fitted grid [{taus[0]}, {taus[-1]}]")
        q = self.quantiles(age)
        return np.array([np.interp(p, taus, row) for row in q])

    def percentile(self, y: np.ndarray, age: np.ndarray) -> np.ndarray:
        """Reference percentile (0-100) of y, clipped to the fitted grid (e.g. '<1' is reported as 1)."""
        yy = np.atleast_1d(np.asarray(y, dtype=float))
        q = self.quantiles(age)
        taus = np.array(self.taus)
        return 100 * np.array([np.interp(v, row, taus) for v, row in zip(yy, q, strict=True)])

    def to_dict(self) -> dict:
        return {"knots": self.knots, "taus": self.taus, "coefs": self.coefs, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> QuantileCurves:
        return cls(knots=d["knots"], taus=d["taus"], coefs=d["coefs"], meta=d.get("meta", {}))


DEFAULT_TAUS = tuple([0.01, 0.025] + [round(0.05 * k, 2) for k in range(1, 20)] + [0.975, 0.99])


def fit_quantile_curves(age: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, n_knots: int = 4,
                        taus: tuple[float, ...] = DEFAULT_TAUS) -> QuantileCurves:
    """Fit weighted spline quantile regressions for each tau (knots at weighted age quantiles)."""
    a = np.asarray(age, dtype=float)
    kn = rcs_knots(a, n_knots, w)
    coefs = [weighted_quantile_regression(a, y, t, w, kn).tolist() for t in taus]
    return QuantileCurves(knots=[float(v) for v in kn], taus=[float(t) for t in taus], coefs=coefs,
                          meta={"n": int(a.size), "n_knots": n_knots})
