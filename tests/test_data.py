import numpy as np
import pandas as pd

from quantfolio.data import excess_returns, periodic_risk_free, to_returns
from quantfolio.data.factors import _parse_french_csv


def test_periodic_risk_free_conversion_correct():
    # 5.2% annual -> weekly: (1.052)**(1/52) - 1
    idx = pd.date_range("2023-01-02", periods=10, freq="W")
    quotes = pd.Series(5.2, index=idx)
    weekly = periodic_risk_free(quotes, "W", shift=False)
    expected = (1.052) ** (1 / 52) - 1
    assert np.allclose(weekly.dropna(), expected)
    # the old notebook bug produced ~2.7x less than the true rate at 5% levels
    buggy = ((1 + 5.2) ** (1 / 52) - 1) / 100
    assert expected / buggy > 2.5


def test_periodic_risk_free_is_point_in_time():
    idx = pd.date_range("2023-01-02", periods=3, freq="W")
    quotes = pd.Series([1.0, 2.0, 3.0], index=idx)
    shifted = periodic_risk_free(quotes, "W", shift=True)
    # the rate applied over week 2 is the one quoted at the end of week 1
    assert np.isclose(shifted.iloc[1], (1.01) ** (1 / 52) - 1)
    assert np.isnan(shifted.iloc[0])


def test_to_returns_preserves_inception(prices):
    weekly = to_returns(prices, "W")
    # MTUM listed 2013: it must have NaN early weeks while SPY has values,
    # and the panel must NOT be truncated to the latest inception
    assert weekly["MTUM"].isna().sum() > 100
    assert weekly["SPY"].iloc[:50].notna().all()
    assert weekly.index[0].year == 2010


def test_to_returns_compounds_correctly(prices):
    weekly = to_returns(prices, "W")
    spy = prices["SPY"]
    # pick an interior full week and verify compounding against raw prices
    wk_end = weekly.index[10]
    wk_start = weekly.index[9]
    window = spy.loc[(spy.index > wk_start) & (spy.index <= wk_end)]
    manual = window.iloc[-1] / spy.loc[spy.index <= wk_start].iloc[-1] - 1
    assert np.isclose(weekly["SPY"].loc[wk_end], manual, atol=1e-12)


def test_excess_returns_aligns_and_drops_unknown_rf(prices, rf_percent):
    weekly = to_returns(prices, "W")
    rf = periodic_risk_free(rf_percent, "W")
    ex = excess_returns(weekly, rf)
    assert ex.index.isin(weekly.index).all()
    common = ex.index[5]
    assert np.isclose(
        ex.loc[common, "SPY"], weekly.loc[common, "SPY"] - rf.loc[common], atol=1e-15
    )


def test_ken_french_parser_handles_format():
    sample = (
        "This file was created by CMPT_ME_BEME_RETS using the 202412 CRSP database.\n"
        "Missing data are indicated by -99.99.\n"
        "\n"
        ",Mkt-RF,SMB,HML,RF\n"
        "20240102,0.50,-0.20,0.10,0.02\n"
        "20240103,-1.00,0.30,0.00,0.02\n"
        "\n"
        " Annual Factors: January-December \n"
        ",Mkt-RF,SMB,HML,RF\n"
        "2024,10.0,1.0,2.0,5.0\n"
    )
    df = _parse_french_csv(sample, daily_like=True)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(df) == 2  # annual table excluded
    assert np.isclose(df.iloc[0, 0], 0.0050)
    assert df.index[0] == pd.Timestamp("2024-01-02")
