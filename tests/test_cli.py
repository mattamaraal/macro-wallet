from macro_wallet.cli import build_sample_portfolio, prompt_starting_funds


def test_build_sample_portfolio_scales_to_starting_funds():
    portfolio = build_sample_portfolio(125_000.0)

    assert portfolio.total_value == 125_000.0
    assert portfolio.assets[0].balance == 25_000.0
    assert portfolio.assets[1].balance == 100_000.0


def test_prompt_starting_funds_accepts_default(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")

    assert prompt_starting_funds() == 100_000.0


def test_prompt_starting_funds_accepts_currency_format(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "$50,000")

    assert prompt_starting_funds() == 50_000.0
