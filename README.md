# ratepricer

Option and short-rate pricing in C++17 with Python bindings: Black-Scholes, binomial trees,
Monte Carlo with variance reduction, and Vasicek and CIR calibrated to US Treasury curves.

![Treasury calibration](examples/treasury_calibration.png)

One-year at-the-money call, 1,000,000 Monte Carlo paths:

| Estimator | Standard error | Variance divided by |
|---|---|---|
| Plain | 0.01469 | 1 |
| Antithetic | 0.01038 | 2.0 |
| Control variate | 0.00560 | 6.9 |
| Both | 0.00275 | 28.6 |

- Short rates are simulated with their exact transition laws: no Euler bias, CIR stays positive.
- Tests compare each pricer with an independent reference (parity, closed forms, Longstaff-Schwartz).
- Limit: one factor cannot fit every curve shape; the calibration error is 10 to 12 bps.

```bash
pip install ".[dev,examples]"
pytest
python examples/convergence.py
python examples/treasury_calibration.py
```

A C++17 compiler is needed. Data: US Treasury par yields through a
[public GitHub mirror](https://github.com/epogrebnyak/data-ust).
