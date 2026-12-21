import math

import numpy as np
import pytest
import ratepricer as rp

CALL, PUT = rp.OptionType.Call, rp.OptionType.Put


def make(type=CALL, **changes):
    base = dict(spot=100, strike=105, rate=0.04, vol=0.25, maturity=0.75, dividend=0.02)
    return rp.Option(**(base | changes), type=type)


@pytest.mark.parametrize("type", [CALL, PUT])
def test_greeks_match_finite_differences(type):
    g = rp.black_scholes_greeks(make(type))

    def slope(field, h):
        x = getattr(make(type), field)
        up = rp.black_scholes(make(type, **{field: x + h}))
        down = rp.black_scholes(make(type, **{field: x - h}))

        return (up - down) / (2 * h)

    assert g.delta == pytest.approx(slope("spot", 1e-3), rel=1e-6)
    assert g.vega == pytest.approx(slope("vol", 1e-5), rel=1e-6)
    assert g.rho == pytest.approx(slope("rate", 1e-5), rel=1e-6)
    assert g.theta == pytest.approx(-slope("maturity", 1e-5), rel=1e-6)
    h = 1e-2
    p = [rp.black_scholes(make(type, spot=100 + k * h)) for k in (-1, 0, 1)]
    assert g.gamma == pytest.approx((p[0] - 2 * p[1] + p[2]) / h**2, rel=1e-4)


@pytest.mark.parametrize("vol", [0.02, 0.2, 0.9, 3.0])
@pytest.mark.parametrize("strike", [80, 100, 125])
@pytest.mark.parametrize("type", [CALL, PUT])
def test_implied_volatility_round_trip(vol, strike, type):
    option = make(type, vol=vol, strike=strike)

    if rp.black_scholes_greeks(option).vega < 1e-4:
        pytest.skip("the price carries no information on the volatility")

    found = rp.implied_volatility(option, rp.black_scholes(option))
    assert found == pytest.approx(vol, abs=1e-7)


def test_implied_volatility_rejects_arbitrage_prices():
    with pytest.raises(ValueError):
        rp.implied_volatility(make(), 101.0)

    with pytest.raises(ValueError):
        rp.implied_volatility(make(PUT, strike=150), 1.0)


def test_binomial_converges_at_first_order():
    option = make(strike=100)

    errors = [
        abs(rp.binomial(option, n) - rp.black_scholes(option))
        for n in (100, 200, 400, 800)
    ]

    ratios = np.array(errors[:-1]) / errors[1:]
    np.testing.assert_allclose(ratios, 2.0, rtol=0.1)


def test_american_exercise():
    american = rp.Exercise.American
    put = make(PUT, dividend=0.0)
    call = make(CALL, dividend=0.0)
    assert rp.binomial(put, 1000, american) > rp.binomial(put, 1000) + 0.05
    # Without dividends an American call is never exercised early.
    assert rp.binomial(call, 1000, american) == pytest.approx(
        rp.binomial(call, 1000), abs=1e-10
    )
    deep = make(PUT, spot=20, dividend=0.0)
    assert rp.binomial(deep, 500, american) == pytest.approx(85.0)


def test_american_put_matches_longstaff_schwartz_table():
    # Finite-difference value published in Longstaff and Schwartz (2001), table 1.
    option = rp.Option(spot=36, strike=40, rate=0.06, vol=0.2, maturity=1, type=PUT)
    assert rp.binomial(option, 5000, rp.Exercise.American) == pytest.approx(
        4.478, abs=0.01
    )


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("control", [False, True])
def test_monte_carlo_standard_errors_are_honest(antithetic, control):
    """Over many seeds the z-scores must look standard normal."""

    option = make()
    exact = rp.black_scholes(option)
    runs = [rp.mc_european(option, 4000, s, antithetic, control) for s in range(300)]
    z = np.array([(r.price - exact) / r.std_error for r in runs])
    assert abs(z.mean()) < 0.25
    assert 0.85 < z.std() < 1.15


def test_variance_reduction_works():
    option = make()
    plain = rp.mc_european(option, 100_000, antithetic=False, control=False).std_error
    both = rp.mc_european(option, 100_000).std_error
    assert both < 0.6 * plain
    asian_plain = rp.mc_asian(option, 12, 50_000, control=False)
    asian_cv = rp.mc_asian(option, 12, 50_000)
    assert asian_cv.std_error < 0.05 * asian_plain.std_error
    assert abs(asian_cv.price - asian_plain.price) < 4 * asian_plain.std_error


def test_asian_with_one_fixing_is_european():
    option = make()
    assert rp.geometric_asian(option, 1) == pytest.approx(rp.black_scholes(option))
    assert rp.mc_asian(option, 1, 1000).price == pytest.approx(rp.black_scholes(option))


def test_monte_carlo_greeks():
    exact, mc = rp.black_scholes_greeks(make()), rp.mc_greeks(make(), 1_000_000)
    assert mc.delta == pytest.approx(exact.delta, abs=0.005)
    assert mc.gamma == pytest.approx(exact.gamma, rel=0.05)
    assert mc.vega == pytest.approx(exact.vega, rel=0.02)
    assert mc.rho == pytest.approx(exact.rho, rel=0.02)
    assert mc.theta == pytest.approx(exact.theta, rel=0.03)


def test_same_seed_same_price():
    assert (
        rp.mc_european(make(), 1000, 3).price == rp.mc_european(make(), 1000, 3).price
    )
    assert (
        rp.mc_european(make(), 1000, 3).price != rp.mc_european(make(), 1000, 4).price
    )


@pytest.mark.parametrize(
    "bad", [{"spot": 0}, {"vol": -0.1}, {"maturity": 0}, {"rate": math.nan}]
)
def test_invalid_inputs_are_rejected(bad):
    with pytest.raises(ValueError):
        make(**bad)
