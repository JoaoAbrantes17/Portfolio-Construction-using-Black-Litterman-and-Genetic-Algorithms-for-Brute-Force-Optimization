import numpy as np
import pandas as pd
import pytest

from quantfolio.estimators import sample_cov
from quantfolio.estimators.black_litterman import (
    BlackLitterman,
    market_implied_prior,
    market_implied_risk_aversion,
)
from quantfolio.estimators.entropy_pooling import EntropyPooling
from quantfolio.estimators.factor_bl import FactorBlackLitterman
from quantfolio.estimators.factor_model import FactorModel

# --------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def bl_inputs(small_returns):
    sigma = sample_cov(small_returns) * 52
    n = sigma.shape[0]
    p = np.zeros((2, n))
    p[0, 0] = 1.0  # absolute view on SPY
    p[1, 1], p[1, 2] = 1.0, -1.0  # TLT outperforms HYG
    q = np.array([0.08, 0.02])
    w_mkt = np.array([0.4, 0.2, 0.2, 0.1, 0.1])
    return sigma, p, q, w_mkt


@pytest.fixture(scope="module")
def synthetic_factor_data(rng):
    t, k, n = 2000, 3, 6
    factors = pd.DataFrame(
        rng.normal(0.001, 0.02, size=(t, k)),
        columns=["MKT", "SMB", "HML"],
        index=pd.date_range("2015-01-02", periods=t, freq="B"),
    )
    b_true = rng.uniform(-1.0, 1.5, size=(n, k))
    alpha_true = rng.normal(0.0, 2e-4, size=n)
    idio = rng.normal(0.0, 0.005, size=(t, n))
    assets = [f"A{i}" for i in range(n)]
    rets = pd.DataFrame(
        alpha_true + factors.to_numpy() @ b_true.T + idio, columns=assets, index=factors.index
    )
    return rets, factors, b_true, alpha_true


# ----------------------------------------------------------------- FactorModel


def test_factor_model_fit_recovers_loadings(synthetic_factor_data):
    rets, factors, b_true, alpha_true = synthetic_factor_data
    fm = FactorModel.fit(rets, factors)
    np.testing.assert_allclose(fm.loadings.to_numpy(), b_true, atol=0.03)
    np.testing.assert_allclose(fm.alpha.to_numpy(), alpha_true, atol=5e-4)
    # implied sigma should be close to the realized sample covariance
    np.testing.assert_allclose(
        fm.sigma.to_numpy(), sample_cov(rets).to_numpy(), rtol=0.15, atol=1e-6
    )


def test_factor_model_from_components_vector_idio():
    b = pd.DataFrame([[1.0, 0.2], [0.8, -0.1], [1.2, 0.5]], index=list("XYZ"), columns=["F1", "F2"])
    sf = np.array([[0.04, 0.01], [0.01, 0.02]])
    idio = np.array([0.01, 0.02, 0.03])
    mu_f = np.array([0.05, 0.02])
    fm = FactorModel.from_components(b, sf, idio, factor_mean=mu_f)

    expected_sigma = b.to_numpy() @ sf @ b.to_numpy().T + np.diag(idio)
    np.testing.assert_allclose(fm.sigma.to_numpy(), expected_sigma, rtol=1e-12)
    np.testing.assert_allclose(fm.mu.to_numpy(), b.to_numpy() @ mu_f, rtol=1e-12)
    assert list(fm.sigma.index) == list("XYZ")


def test_factor_model_from_components_full_idio_matrix():
    b = pd.DataFrame(np.eye(2), index=["X", "Y"], columns=["F1", "F2"])
    d_full = np.array([[0.01, 0.002], [0.002, 0.02]])
    fm = FactorModel.from_components(b, np.eye(2) * 0.04, d_full)
    np.testing.assert_allclose(fm.sigma.to_numpy(), np.eye(2) * 0.04 + d_full, rtol=1e-12)


# -------------------------------------------------------------- BlackLitterman


def test_bl_parity_with_pypfopt(bl_inputs):
    from pypfopt.black_litterman import BlackLittermanModel

    sigma, p, q, w_mkt = bl_inputs
    tau, delta = 0.05, 2.5
    pi = market_implied_prior(sigma, w_mkt, delta)

    ours = BlackLitterman(sigma, p, q, tau=tau, delta=delta, w_equilibrium=w_mkt)
    theirs = BlackLittermanModel(
        sigma, pi=pi.to_numpy().reshape(-1, 1), P=p, Q=q.reshape(-1, 1), tau=tau
    )
    np.testing.assert_allclose(ours.posterior_mean.to_numpy(), theirs.bl_returns().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(ours.posterior_cov.to_numpy(), theirs.bl_cov().to_numpy(), rtol=1e-8)


def test_bl_idzorek_parity_with_pypfopt(bl_inputs):
    from pypfopt.black_litterman import BlackLittermanModel

    sigma, p, q, w_mkt = bl_inputs
    tau, delta = 0.05, 2.5
    conf = np.array([0.6, 0.3])
    pi = market_implied_prior(sigma, w_mkt, delta)

    ours = BlackLitterman(
        sigma, p, q, tau=tau, delta=delta, w_equilibrium=w_mkt,
        omega="idzorek", view_confidence=conf,
    )
    theirs = BlackLittermanModel(
        sigma, pi=pi.to_numpy().reshape(-1, 1), P=p, Q=q.reshape(-1, 1), tau=tau,
        omega="idzorek", view_confidences=conf, risk_aversion=delta,
    )
    np.testing.assert_allclose(ours.posterior_mean.to_numpy(), theirs.bl_returns().to_numpy(), rtol=1e-6)


def test_bl_certain_views_are_enforced(bl_inputs):
    sigma, p, q, _ = bl_inputs
    # (near-)zero view uncertainty => posterior must satisfy P mu = Q
    bl = BlackLitterman(sigma, p, q, tau=0.05, omega=np.eye(2) * 1e-12)
    np.testing.assert_allclose(p @ bl.mu_bl, q, atol=1e-6)


def test_bl_no_impact_without_views_delta_convention(bl_inputs):
    sigma, _, _, w_mkt = bl_inputs
    delta = market_implied_risk_aversion(pd.Series(np.random.default_rng(1).normal(0.002, 0.02, 500)))
    assert delta > 0
    # single vacuous view with huge uncertainty: posterior ~= prior
    p = np.zeros((1, sigma.shape[0]))
    p[0, 0] = 1.0
    bl = BlackLitterman(sigma, p, [0.0], tau=0.05, delta=2.5, w_equilibrium=w_mkt, omega=np.array([[1e9]]))
    np.testing.assert_allclose(bl.mu_bl, bl.pi, atol=1e-8)
    np.testing.assert_allclose(bl.sigma_bl, np.asarray(sigma) * 1.05, rtol=1e-6)


# ------------------------------------------------------------------- factor BL


def test_factor_bl_no_views_equals_prior(synthetic_factor_data):
    rets, factors, *_ = synthetic_factor_data
    fm = FactorModel.fit(rets, factors)
    p = np.zeros((1, 3))
    p[0, 0] = 1.0
    fbl = FactorBlackLitterman(fm, p, [fm.factor_mean.iloc[0]], tau=0.05)
    # view equal to the prior mean of MKT: posterior mean must equal prior mean
    np.testing.assert_allclose(
        fbl.posterior_factor_mean.to_numpy(), fm.factor_mean.to_numpy(), atol=1e-12
    )


def test_factor_bl_maps_views_to_assets(synthetic_factor_data):
    rets, factors, *_ = synthetic_factor_data
    fm = FactorModel.fit(rets, factors)
    # strong view: MKT premium doubles, held with near-certainty
    p = np.array([[1.0, 0.0, 0.0]])
    q = [fm.factor_mean.iloc[0] * 2]
    fbl = FactorBlackLitterman(fm, p, q, tau=0.05, omega=np.array([[1e-14]]))
    np.testing.assert_allclose(fbl.posterior_factor_mean.iloc[0], q[0], rtol=1e-6)
    # exact mapping identity: asset shift = B (mu_f_post - mu_f_prior)
    # (the MKT view also moves SMB/HML through factor correlations - that is BL working)
    shift = fbl.posterior_mean - fm.mu
    dmu_f = fbl.posterior_factor_mean.to_numpy() - fm.factor_mean.to_numpy()
    expected = fm.loadings.to_numpy() @ dmu_f
    np.testing.assert_allclose(shift.to_numpy(), expected, rtol=1e-10)


# -------------------------------------------------------------- EntropyPooling


def test_ep_no_views_returns_prior(small_returns):
    ep = EntropyPooling(small_returns)
    np.testing.assert_allclose(ep.solve(), ep.p0)


def test_ep_mean_view_hits_target_and_matches_analytic(small_returns):
    target = float(small_returns["SPY"].mean()) + 0.001
    ep = EntropyPooling(small_returns).view_mean("SPY", target)
    p = ep.solve(solver="primal")
    assert np.isclose(p @ small_returns["SPY"].to_numpy(), target, atol=1e-8)

    # analytic exponential-family solution for a single mean view
    from scipy.optimize import brentq

    x = small_returns["SPY"].to_numpy()

    def weights(lam):
        logw = np.log(ep.p0) + lam * x
        logw -= logw.max()  # stabilize exp
        w = np.exp(logw)
        return w / w.sum()

    lam_star = brentq(lambda lam: weights(lam) @ x - target, -5000, 5000)
    w = weights(lam_star)
    np.testing.assert_allclose(p, w, atol=5e-6)  # bounded by conic solver tolerance


def test_ep_dual_matches_primal(small_returns):
    ep = (
        EntropyPooling(small_returns)
        .view_mean("SPY", float(small_returns["SPY"].mean()) + 0.0005)
        .view_ranking("TLT", "HYG")
    )
    p_primal = ep.solve(solver="primal")
    p_dual = ep.solve(solver="dual")
    # agreement is bounded by the conic solver's own tolerance
    np.testing.assert_allclose(p_primal, p_dual, atol=2e-5)
    # both must satisfy the mean view
    x = small_returns["SPY"].to_numpy()
    target = float(small_returns["SPY"].mean()) + 0.0005
    assert np.isclose(p_dual @ x, target, atol=1e-7)


def test_ep_probability_view(small_returns):
    ep = EntropyPooling(small_returns).view_probability("SPY", -0.02, 0.20)
    p = ep.solve()
    indicator = (small_returns["SPY"] <= -0.02).to_numpy(dtype=float)
    assert np.isclose(p @ indicator, 0.20, atol=1e-7)


def test_ep_confidence_blend(small_returns):
    ep = EntropyPooling(small_returns).view_mean("SPY", float(small_returns["SPY"].mean()) + 0.002)
    p_full = ep.solve(confidence=1.0)
    p_zero = ep.solve(confidence=0.0)
    p_half = ep.solve(confidence=0.5)
    np.testing.assert_allclose(p_zero, ep.p0)
    np.testing.assert_allclose(p_half, 0.5 * ep.p0 + 0.5 * p_full, atol=1e-12)


def test_ep_posterior_moments_flow_into_estimators(small_returns):
    target = float(small_returns["SPY"].mean()) + 0.001
    ep = EntropyPooling(small_returns).view_mean("SPY", target)
    mu, sigma = ep.posterior_moments()
    assert np.isclose(mu["SPY"], target, atol=1e-8)
    assert np.all(np.linalg.eigvalsh(sigma.to_numpy()) > -1e-12)
