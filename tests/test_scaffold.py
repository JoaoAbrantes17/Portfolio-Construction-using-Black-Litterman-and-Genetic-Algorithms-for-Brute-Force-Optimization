def test_fixtures_load(prices, rf_percent, weekly_returns, small_returns):
    assert prices.shape[1] == 16
    assert rf_percent.notna().sum() > 3000
    assert not weekly_returns.isna().any().any()
    assert small_returns.shape[1] == 5
