import numpy as np
import pandas as pd
import pytest

from quantfolio.estimators import (
    denoised_cov,
    ewma_cov,
    historical_mean,
    james_stein_mean,
    ledoit_wolf_cov,
    sample_cov,
)


def test_historical_mean_matches_pandas(small_returns):
    mu = historical_mean(small_returns)
    pd.testing.assert_series_equal(mu, small_returns.mean(), check_names=False)


def test_sample_cov_matches_pandas(small_returns):
    sigma = sample_cov(small_returns)
    pd.testing.assert_frame_equal(sigma, small_returns.cov(), check_names=False)


def test_sample_cov_probability_weighting(small_returns):
    t = len(small_returns)
    # concentrating all probability on the first half = sample cov of the first half
    p = np.zeros(t)
    p[: t // 2] = 1.0
    sigma_p = sample_cov(small_returns, p=p)
    sigma_half = sample_cov(small_returns.iloc[: t // 2])
    np.testing.assert_allclose(sigma_p.to_numpy(), sigma_half.to_numpy(), rtol=1e-12)


def test_input_never_mutated(small_returns):
    before = small_returns.copy()
    ledoit_wolf_cov(small_returns)
    sample_cov(small_returns)
    james_stein_mean(small_returns)
    pd.testing.assert_frame_equal(small_returns, before)


def test_ledoit_wolf_constant_variance_parity_sklearn(small_returns):
    from sklearn.covariance import LedoitWolf

    ours = ledoit_wolf_cov(small_returns, target="constant_variance").to_numpy()
    theirs = LedoitWolf().fit(small_returns.to_numpy()).covariance_
    np.testing.assert_allclose(ours, theirs, rtol=1e-8)


def test_ledoit_wolf_constant_correlation_parity_pypfopt(small_returns):
    from pypfopt.risk_models import CovarianceShrinkage

    ours = ledoit_wolf_cov(small_returns, target="constant_correlation").to_numpy()
    theirs = CovarianceShrinkage(small_returns, returns_data=True, frequency=1).ledoit_wolf(
        shrinkage_target="constant_correlation"
    )
    np.testing.assert_allclose(ours, np.asarray(theirs), rtol=1e-6)


@pytest.mark.parametrize("estimator", [sample_cov, ledoit_wolf_cov, ewma_cov, denoised_cov])
def test_covariances_are_symmetric_psd(small_returns, estimator):
    sigma = np.asarray(estimator(small_returns))
    np.testing.assert_allclose(sigma, sigma.T, atol=1e-12)
    evals = np.linalg.eigvalsh(sigma)
    assert evals.min() > -1e-12


def test_james_stein_shrinks_toward_grand_mean(small_returns):
    mu = historical_mean(small_returns)
    js = james_stein_mean(small_returns)
    grand = mu.mean()
    # every JS estimate lies between the sample mean and the grand mean
    assert ((js - grand).abs() <= (mu - grand).abs() + 1e-15).all()
    # and shrinkage is strictly active for this data
    assert not np.allclose(js.to_numpy(), mu.to_numpy())


def test_denoised_cov_preserves_variances(small_returns):
    sigma = sample_cov(small_returns).to_numpy()
    dn = denoised_cov(small_returns).to_numpy()
    np.testing.assert_allclose(np.diag(dn), np.diag(sigma), rtol=1e-10)
