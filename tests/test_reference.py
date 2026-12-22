import numpy as np
import pytest

from egfrref import fit_lms, fit_quantile_curves, weighted_quantile
from egfrref.reference import LMSModel, QuantileCurves
from egfrref.survey import cluster_folds, rao_wu_weights


def sim(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(20, 80, n)
    mu = 100 - 0.6 * np.clip(a - 40, 0, None)
    return a, mu * np.exp(0.12 * rng.standard_normal(n)), mu


def test_weighted_quantile():
    assert weighted_quantile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert weighted_quantile([1, 2], 0.5, [3, 1]) < 1.5
    with pytest.raises(ValueError):
        weighted_quantile([], 0.5)


def test_lms_recovers_lognormal_centiles():
    a, y, _ = sim()
    m = fit_lms(a, y)
    assert m.centile(np.array([30.0]), 0.5)[0] == pytest.approx(100, rel=0.02)
    assert m.centile(np.array([70.0]), 0.025)[0] == pytest.approx(82 * np.exp(0.12 * -1.96), rel=0.04)
    assert abs(m.beta_nu[0]) < 0.6  # lognormal -> nu near 0
    assert m.percentile(np.array([100.0]), np.array([30.0]))[0] == pytest.approx(50, abs=3)


def test_normal_model_and_roundtrip():
    a, y, _ = sim(seed=1)
    m = fit_lms(a, y, fixed_nu=1.0)
    assert m.beta_nu == [1.0]
    m2 = LMSModel.from_dict(m.to_dict())
    assert np.allclose(m.centile(np.array([25.0, 75.0]), 0.05), m2.centile(np.array([25.0, 75.0]), 0.05))
    with pytest.raises(ValueError):
        fit_lms(a, y, fixed_nu=1.0, nu_linear=True)


def test_integer_weights_equal_duplication():
    a, y, _ = sim(800, seed=2)
    w = np.where(np.arange(800) % 2 == 0, 2.0, 1.0)
    m_w = fit_lms(a, y, w)
    a_d, y_d = np.concatenate([a, a[w == 2]]), np.concatenate([y, y[w == 2]])
    m_d = fit_lms(a_d, y_d, knots_mu=np.array(m_w.knots_mu), n_knots_sigma=3)
    assert m_w.centile(np.array([50.0]), 0.5)[0] == pytest.approx(m_d.centile(np.array([50.0]), 0.5)[0], rel=0.01)


def test_lms_input_errors():
    with pytest.raises(ValueError):
        fit_lms(np.arange(10.0), np.arange(1, 11.0))
    with pytest.raises(ValueError):
        fit_lms(np.arange(50.0), -np.ones(50))
    m = fit_lms(*sim(500)[:2])
    with pytest.raises(ValueError):
        m.centile(np.array([40.0]), 1.0)


def test_quantile_curves_coverage_and_monotone():
    a, y, _ = sim(2000, seed=3)
    qc = fit_quantile_curves(a, y, taus=(0.05, 0.5, 0.95))
    q = qc.quantiles(np.linspace(20, 80, 7))
    assert np.all(np.diff(q, axis=1) >= 0)
    assert np.mean(y < qc.centile(a, 0.05)) == pytest.approx(0.05, abs=0.015)
    p = qc.percentile(np.array([1e6]), np.array([40.0]))[0]
    assert p == pytest.approx(95.0)
    qc2 = QuantileCurves.from_dict(qc.to_dict())
    assert np.allclose(qc2.centile(np.array([33.0]), 0.5), qc.centile(np.array([33.0]), 0.5))
    with pytest.raises(ValueError):
        qc.centile(np.array([40.0]), 0.01)


def test_rao_wu_and_folds():
    rng = np.random.default_rng(0)
    strata = np.repeat([1, 1, 2, 2, 3], 10)
    psu = np.repeat([1, 2, 1, 2, 1], 10)
    w = np.ones(50)
    wb = rao_wu_weights(strata, psu, w, rng)
    assert np.all(wb >= 0)
    assert np.all(wb[strata == 3] == 1)  # single-PSU stratum unchanged
    assert set(np.round(wb[strata == 1], 6)) <= {0.0, 2.0, 4.0}
    folds = cluster_folds(np.repeat(np.arange(10), 3), 5, rng)
    for c in range(10):
        assert len(set(folds[c * 3:(c + 1) * 3])) == 1
