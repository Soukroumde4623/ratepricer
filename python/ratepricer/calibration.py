"""Yield curve bootstrap and calibration of the short-rate models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares

from ._core import Cir, Vasicek


def bootstrap_par_curve(maturities, par_yields) -> np.ndarray:
    """Continuously compounded zero yields from par yields.

    Convention of US Treasury par yields: semi-annual coupons, bond-equivalent yields.
    Maturities up to 6 months have a single payment. Longer ones must be multiples of
    half a year. Zero yields are interpolated linearly between the quoted maturities.
    """

    t = np.asarray(maturities, dtype=float)
    y = np.asarray(par_yields, dtype=float)

    if t.ndim != 1 or t.shape != y.shape or np.any(np.diff(t) <= 0) or t[0] <= 0:
        raise ValueError(
            "maturities must be positive and increasing, one yield per maturity"
        )

    long = t[t > 0.5]

    if not np.allclose(long * 2, np.round(long * 2)):
        raise ValueError("maturities above 6 months must be multiples of 0.5")

    zeros: list[float] = []

    for i, (maturity, par) in enumerate(zip(t, y, strict=True)):
        if maturity <= 0.5:
            zeros.append(float(np.log1p(par * maturity) / maturity))
            continue

        # Find the zero rate that prices the par bond at exactly 1.
        coupon_dates = np.arange(1, round(2 * maturity) + 1) / 2

        def mispricing(z, i=i, dates=coupon_dates, par=par):
            curve = np.interp(dates, t[: i + 1], [*zeros, z])
            discount = np.exp(-curve * dates)

            return par / 2 * discount.sum() + discount[-1] - 1.0

        zeros.append(brentq(mispricing, -0.5, 1.0, xtol=1e-14))

    return np.array(zeros)


@dataclass(frozen=True)
class Fit:
    model: Vasicek | Cir
    r0: float
    kappa: float
    theta: float
    sigma: float
    rmse_bp: float
    at_bounds: tuple[
        str, ...
    ]  # parameters stuck at a search bound: the curve does not pin them


def fit_curve(
    model_class, maturities, zero_yields, starts: int = 20, seed: int = 0
) -> Fit:
    """Least-squares fit of Vasicek or CIR to one zero curve, from several starting points.

    One curve identifies sigma poorly: it only enters through convexity. Treat the fitted
    sigma as a curve parameter, not as a volatility estimate.
    """

    t = np.asarray(maturities, dtype=float)
    target = np.asarray(zero_yields, dtype=float)
    is_cir = model_class is Cir
    floor = 1e-6 if is_cir else -0.05
    lower = np.array([floor, 1e-3, floor, 1e-4])
    upper = np.array([0.30, 5.0, 0.30, 0.50 if is_cir else 0.05])

    def residuals(x):
        return (model_class(*x).zero_yield(t) - target) * 1e4

    # Several starting points, because the problem has local minima.
    rng = np.random.default_rng(seed)
    guesses = rng.uniform(lower, upper, size=(starts, 4))
    guesses[0] = [target[0], 0.5, target[-1], 0.05 if is_cir else 0.01]
    guesses = np.clip(guesses, lower + 1e-9, upper - 1e-9)

    best = min(
        (
            least_squares(
                residuals, g, bounds=(lower, upper), x_scale=[0.01, 0.5, 0.01, 0.01]
            )
            for g in guesses
        ),
        key=lambda fit: fit.cost,
    )

    rmse = float(np.sqrt(np.mean(best.fun**2)))

    # Flag the parameters that ended on a bound.
    slack = 1e-3 * (upper - lower)
    stuck = (best.x - lower < slack) | (upper - best.x < slack)
    names = np.array(["r0", "kappa", "theta", "sigma"])

    return Fit(
        model_class(*best.x),
        *(float(v) for v in best.x),
        rmse_bp=rmse,
        at_bounds=tuple(names[stuck].tolist()),
    )
