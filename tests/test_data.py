import pandas as pd

from backtester.data import load_prices


def test_load_prices_reads_cache_without_downloading(tmp_path):
    # Create a fake CSV in a temporary folder: if load_prices reads it,
    # we know the cache works and the test does not depend on the internet.
    fake = pd.DataFrame(
        {"Close": [100.0, 101.0, 102.5]},
        index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]),
    )
    fake.index.name = "Date"
    fake.to_csv(tmp_path / "XYZ_2020-01-01.csv")

    prices = load_prices("XYZ", start="2020-01-01", cache_dir=tmp_path)

    assert isinstance(prices, pd.Series)
    assert prices.name == "XYZ"
    assert prices.tolist() == [100.0, 101.0, 102.5]
    assert isinstance(prices.index, pd.DatetimeIndex)
