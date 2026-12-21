"""Fit Vasicek and CIR to US Treasury curves of very different shapes.

Data: daily Treasury par yields, downloaded on first use from a public GitHub mirror of
home.treasury.gov. Run: python examples/treasury_calibration.py
"""

import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ratepricer as rp

URL = "https://raw.githubusercontent.com/epogrebnyak/data-ust/master/ust.csv"
COLUMNS = {
    "BC_3MONTH": 0.25,
    "BC_6MONTH": 0.5,
    "BC_1YEAR": 1,
    "BC_2YEAR": 2,
    "BC_3YEAR": 3,
    "BC_5YEAR": 5,
    "BC_7YEAR": 7,
    "BC_10YEAR": 10,
    "BC_20YEAR": 20,
    "BC_30YEAR": 30,
}
DATES = {"2007-02-27": "Inverted", "2010-04-05": "Steep", "2022-03-11": "Flattening"}
ROOT = Path(__file__).resolve().parents[1]


def load() -> pd.DataFrame:
    path = ROOT / "data" / "ust.csv"

    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)

    return pd.read_csv(path, index_col="date", parse_dates=True)[list(COLUMNS)] / 100


def main() -> None:
    par = load()
    maturities = np.array(list(COLUMNS.values()), dtype=float)
    grid = np.linspace(0.05, 30, 200)

    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    rows = []

    for ax, (date, shape) in zip(axes, DATES.items(), strict=True):
        zeros = rp.bootstrap_par_curve(maturities, par.loc[date])

        ax.plot(
            maturities,
            zeros * 100,
            "o",
            color="#1f2937",
            ms=5,
            label="Bootstrapped zeros",
        )

        for cls, color, style in (
            (rp.Vasicek, "#2563eb", "-"),
            (rp.Cir, "#d97706", "--"),
        ):
            fit = rp.fit_curve(cls, maturities, zeros)

            ax.plot(
                grid,
                fit.model.zero_yield(grid) * 100,
                style,
                color=color,
                lw=1.6,
                label=cls.__name__.replace("Cir", "CIR"),
            )

            rows.append(
                [
                    date,
                    cls.__name__,
                    fit.r0,
                    fit.kappa,
                    fit.theta,
                    fit.sigma,
                    fit.rmse_bp,
                    ", ".join(fit.at_bounds),
                ]
            )

        ax.set_title(f"{shape}: {date}", loc="left", fontweight="bold")
        ax.set_xlabel("Maturity (years)")
        ax.grid(axis="y", color="#e5e7eb", lw=0.7)

    axes[0].set_ylabel("Zero yield (%)")
    axes[0].legend(frameon=False)

    out = ROOT / "examples" / "treasury_calibration.png"

    fig.savefig(out, dpi=130)

    columns = ["date", "model", "r0", "kappa", "theta", "sigma", "rmse_bp", "at_bounds"]
    table = pd.DataFrame(rows, columns=columns)

    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
