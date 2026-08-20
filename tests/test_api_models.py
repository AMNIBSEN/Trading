from t212bot.api.models import AccountInfo, Cash, Instrument, Order, Position
from t212bot.data.tickers import TickerMap, t212_to_yahoo


def test_position_maths():
    p = Position.from_api({"ticker": "AAPL_US_EQ", "quantity": 10,
                           "averagePrice": 100, "currentPrice": 110})
    assert p.market_value == 1100
    assert p.cost_basis == 1000
    assert p.return_pct == 0.10


def test_models_tolerate_missing_fields():
    assert Cash.from_api({}).free == 0.0
    assert Position.from_api({}).quantity == 0.0
    assert Order.from_api({}).id == ""
    assert AccountInfo.from_api({}).currency == ""
    assert Instrument.from_api({}).ticker == ""


def test_models_tolerate_junk_values():
    assert Cash.from_api({"free": "abc", "total": None}).total == 0.0


def test_zero_average_price_does_not_divide_by_zero():
    assert Position.from_api({"averagePrice": 0, "currentPrice": 10}).return_pct == 0.0


def test_timestamps_parsed():
    p = Position.from_api({"initialFillDate": "2024-01-15T10:30:00Z"})
    assert p.initial_fill_date is not None and p.initial_fill_date.year == 2024


def test_bad_timestamp_is_none():
    assert Position.from_api({"initialFillDate": "not-a-date"}).initial_fill_date is None


def test_ticker_conversion():
    assert t212_to_yahoo("AAPL_US_EQ") == "AAPL"
    assert t212_to_yahoo("SHEL_GB_EQ") == "SHEL.L"
    assert t212_to_yahoo("SAP_DE_EQ") == "SAP.DE"


def test_unknown_format_passes_through():
    assert t212_to_yahoo("WEIRD") == "WEIRD"


def test_ticker_map_filters_untradable():
    inst = {t: Instrument(ticker=t, name="", currency="", type="")
            for t in ["AAPL_US_EQ", "SAP_DE_EQ"]}
    assert TickerMap(inst).tradable(["AAPL", "SAP.DE", "NOPE"]) == {
        "AAPL": "AAPL_US_EQ", "SAP.DE": "SAP_DE_EQ"}


def test_offline_map_falls_back_to_us_equity():
    assert TickerMap().to_t212("AAPL") == "AAPL_US_EQ"
