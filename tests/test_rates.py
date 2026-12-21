import numpy as np
import pytest
import ratepricer as rp

T = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
MODELS = [rp.Vasicek(0.02, 0.5, 0.045, 0.012), rp.Cir(0.02, 0.5, 0.045, 0.09)]


@pytest.mark.parametrize("model", MODELS)
def test_short_end_equals_the_short_rate(model):
    assert model.zero_yield(1e-6) == pytest.approx(0.02, abs=1e-6)
    assert model.bond(1e-6) == pytest.approx(1.0, abs=1e-6)


def test_long_end_matches_the_asymptotic_yields():
    assert MODELS[0].zero_yield(5000) == pytest.approx(
        0.045 - 0.012**2 / (2 * 0.5**2), abs=1e-4
    )
    h = np.sqrt(0.5**2 + 2 * 0.09**2)
    assert MODELS[1].zero_yield(5000) == pytest.approx(
        2 * 0.5 * 0.045 / (h + 0.5), abs=1e-4
    )


@pytest.mark.parametrize("model", MODELS)
def test_bond_price_agrees_with_simulation(model):
    mc = model.mc_bond(5, steps=200, paths=40_000)
    assert abs(mc.price - model.bond(5)) < 4 * mc.std_error


def test_cir_transition_has_the_right_moments_and_stays_positive():
    r0, kappa, theta, sigma, dt = 0.02, 0.5, 0.045, 0.3, 0.5
    model = rp.Cir(r0, kappa, theta, sigma)
    assert not model.feller
    draws = np.array([model.simulate(dt, 1, seed)[1] for seed in range(40_000)])
    e = np.exp(-kappa * dt)
    mean = theta + (r0 - theta) * e

    var = (
        r0 * sigma**2 / kappa * (e - e**2)
        + theta * sigma**2 / (2 * kappa) * (1 - e) ** 2
    )

    assert draws.min() >= 0
    assert draws.mean() == pytest.approx(mean, rel=0.02)
    assert draws.var() == pytest.approx(var, rel=0.06)


def test_vasicek_bond_option():
    model = MODELS[0]
    call = model.bond_option(0.85, 1, 5)
    put = model.bond_option(0.85, 1, 5, rp.OptionType.Put)
    assert call - put == pytest.approx(model.bond(5) - 0.85 * model.bond(1))
    # Independent check: integrate the payoff under the expiry-forward measure.
    kappa, sigma, theta, r0 = 0.5, 0.012, 0.045, 0.02
    b = (1 - np.exp(-kappa)) / kappa
    mean = r0 * np.exp(-kappa) + theta * (1 - np.exp(-kappa)) - sigma**2 / 2 * b**2
    sd = sigma * np.sqrt((1 - np.exp(-2 * kappa)) / (2 * kappa))
    nodes, weights = np.polynomial.hermite_e.hermegauss(100)
    bonds = np.array(
        [rp.Vasicek(mean + sd * z, kappa, theta, sigma).bond(4) for z in nodes]
    )
    payoff = np.maximum(bonds - 0.5, 0)
    value = model.bond(1) * payoff @ weights / np.sqrt(2 * np.pi)
    assert model.bond_option(0.5, 1, 5) == pytest.approx(value, rel=1e-8)


@pytest.mark.parametrize("model", MODELS)
def test_calibration_recovers_a_curve_generated_by_the_model(model):
    fit = rp.fit_curve(type(model), T, model.zero_yield(T))
    assert fit.rmse_bp < 0.05
    assert fit.r0 == pytest.approx(0.02, abs=2e-4)


def test_bootstrap_reprices_par_bonds():
    par = np.array([0.02, 0.021, 0.023, 0.026, 0.028, 0.031, 0.033, 0.035, 0.038, 0.04])
    zeros = rp.bootstrap_par_curve(T, par)

    for maturity, coupon in zip(T[2:], par[2:], strict=True):
        dates = np.arange(1, round(2 * maturity) + 1) / 2
        discount = np.exp(-np.interp(dates, T, zeros) * dates)
        assert coupon / 2 * discount.sum() + discount[-1] == pytest.approx(1.0)


def test_bootstrap_of_a_flat_curve_is_flat():
    zeros = rp.bootstrap_par_curve([0.5, 1, 2, 5, 10], [0.04] * 5)
    np.testing.assert_allclose(zeros, 2 * np.log(1.02), atol=1e-12)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        rp.Vasicek(0.02, -1, 0.04, 0.01)

    with pytest.raises(ValueError):
        rp.Cir(-0.01, 0.5, 0.04, 0.1)

    with pytest.raises(ValueError):
        rp.bootstrap_par_curve([1, 2.3], [0.02, 0.03])
